"""Write, seal and verify raw Zarr v3 stores.

Every array goes through one writer, which sets checksums and a fill value that cannot
be mistaken for data, and records the SHA-256 of the array's contents in its attributes.
That digest does not depend on chunks, codecs, dates or location, so a copy keeps it.
"""

import asyncio
import hashlib
import json
import math
import os
import tempfile
import zipfile
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from itertools import pairwise
from itertools import product
from pathlib import Path
from typing import Literal

import numpy as np
import zarr
from zarr.codecs import BloscCodec
from zarr.codecs import Crc32cCodec
from zarr.codecs import ZstdCodec
from zarr.codecs.numcodecs import PCodec
from zarr.core.sync import sync
from zarr.errors import ChunkNotFoundError
from zarr.storage import StoreLike
from zarr.storage import WrapperStore
from zarr.storage import ZipStore

CHUNK, SHARD = 4 << 20, 128 << 20  # uncompressed bytes
BLOCK = 32 << 20  # bytes of a series read at once
PICOSECONDS = {"fs": 1e-3, "ps": 1.0, "ns": 1e3, "us": 1e6, "ms": 1e9, "s": 1e12}
PICOSECONDS |= {"min": 60e12, "h": 3600e12, "d": 86400e12}
STRAY = 0.01  # of a step: how far a recorder's time stamp may be off
EMPTY = "holds no arrays"  # what `verify` says of a store or group that does
PCO_DTYPES = {"f2", "f4", "f8", "i2", "i4", "i8", "u2", "u4", "u8"}


def layout(shape: tuple[int, ...], dtype: np.dtype) -> dict:
    """Choose chunks and shards along the first axis; small arrays are one chunk."""
    row = max(1, int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize)
    chunk = max(1, CHUNK // row)
    if shape[0] <= chunk:
        return {"chunks": shape}
    shard = chunk * max(1, SHARD // (chunk * row))
    return {"chunks": (chunk, *shape[1:]), "shards": (shard, *shape[1:])}


def recipe(dtype: np.dtype, *, portable: bool = False) -> dict:
    """Return codecs with a checksum, and a fill value that exposes a lost chunk.

    `portable` keeps to codecs that Zarr libraries other than zarr-python read, for a
    larger store: byte shuffle and Zstd, as Blosc writes them.
    """
    fill = {"f": np.nan, "c": np.nan, "b": True}.get(dtype.kind, 0)
    codecs = {"compressors": ZstdCodec(level=3, checksum=True)}
    if f"{dtype.kind}{dtype.itemsize}" in PCO_DTYPES:
        codecs = {"serializer": PCodec(level=8), "compressors": Crc32cCodec()}
        if portable:
            shuffle = BloscCodec(cname="zstd", clevel=9, shuffle="shuffle", typesize=dtype.itemsize)
            codecs = {"compressors": (shuffle, Crc32cCodec())}
    return codecs | {"fill_value": fill, "config": {"write_empty_chunks": True}}


def dimension_names(name: str, ndim: int) -> tuple[str, ...]:
    """Name the axes of a time series: time, then channels, shared with its mask."""
    leaf = name.removesuffix("_ok")
    return ("time", *(f"{leaf}_{i}" for i in range(1, ndim)))


class Digest:
    """SHA-256 of an array's dtype, shape and little-endian C-order contents."""

    def __init__(self, dtype: np.dtype, shape: tuple[int, ...]) -> None:
        """Start from the dtype and shape."""
        self.dtype = np.dtype(dtype).newbyteorder("<")
        head = json.dumps([self.dtype.str, list(shape)])
        self.hash = hashlib.sha256(head.encode())

    def update(self, block: np.ndarray) -> None:
        """Add the next block along the first axis."""
        self.hash.update(np.ascontiguousarray(block, self.dtype))

    def hexdigest(self) -> str:
        """Return the digest of everything added so far."""
        return self.hash.hexdigest()


class ArrayWriter:
    """Append blocks along the first axis of one new array, then seal it."""

    def __init__(
        self,
        group: zarr.Group,
        name: str,
        shape: tuple[int, ...],
        dtype: np.typing.DTypeLike,
        attributes: Mapping | None = None,
        dimensions: Sequence[str] | None = None,
        *,
        portable: bool = False,
    ) -> None:
        """Create the array; it stays unsealed, and so unusable, until `close`.

        The first axis is time, unless `dimensions` names the axes otherwise. See
        `recipe` for `portable`.
        """
        dtype = np.dtype(dtype).newbyteorder("=")
        if dtype.kind not in "fciub" or not shape or 0 in shape:
            raise ValueError(f"{name}: cannot store {dtype} of shape {shape}")
        self.array = group.create_array(
            name,
            shape=shape,
            dtype=dtype,
            attributes=dict(attributes or {}),
            dimension_names=dimensions or dimension_names(name, len(shape)),
            **layout(shape, dtype),
            **recipe(dtype, portable=portable),
        )
        shard = (self.array.shards or self.array.chunks)[0]
        self.buffer = np.empty((min(shard, shape[0]), *shape[1:]), dtype)
        self.digest, self.written, self.held = Digest(dtype, shape), 0, 0

    def append(self, block: np.ndarray) -> None:
        """Add steps in order; whole shards are written as they fill up."""
        block = np.asarray(block)
        kind = block.dtype.newbyteorder("=")
        if kind != self.buffer.dtype or block.shape[1:] != self.buffer.shape[1:]:
            raise ValueError(
                f"{self.array.path}: got {block.dtype} {block.shape[1:]}, "
                f"expected {self.buffer.dtype} {self.buffer.shape[1:]}"
            )
        if self.written + self.held + len(block) > self.array.shape[0]:
            raise ValueError(f"{self.array.path}: more than {self.array.shape[0]} rows")
        while len(block):
            take = min(len(block), len(self.buffer) - self.held)
            self.buffer[self.held : self.held + take] = block[:take]
            self.held, block = self.held + take, block[take:]
            if self.held == len(self.buffer):
                self.flush()

    def flush(self) -> None:
        """Write what the buffer holds."""
        if self.held:
            block = self.buffer[: self.held]
            self.array[self.written : self.written + self.held] = block
            self.digest.update(block)
            self.written, self.held = self.written + self.held, 0

    def close(self) -> zarr.Array:
        """Write the remainder and record the digest; refuse a short array."""
        self.flush()
        if self.written != self.array.shape[0]:
            raise ValueError(f"{self.array.path}: {self.written} of {self.array.shape[0]} rows")
        return self.array.update_attributes({"sha256": self.digest.hexdigest()})


def write_array(
    group: zarr.Group,
    name: str,
    data: np.ndarray,
    *,
    dimensions: Sequence[str] | None = None,
    **attributes: object,
) -> zarr.Array:
    """Write and seal one array that fits in memory.

    What does not change in time must name its axes in `dimensions`.
    """
    data = np.asarray(data)
    writer = ArrayWriter(group, name, data.shape, data.dtype, attributes, dimensions)
    writer.append(data)
    return writer.close()


class SeriesWriter:
    """Append blocks of a time series, and write `NAME_ok` if any reading is missing.

    Gaps hold NaN, or 0 in integers. A reading that is not finite raises: only the
    source can say that a NaN is a gap. The mask has the shape of the first `ok` with a
    gap, which may leave out the last axes: a sensor that failed failed on all of them.
    """

    def __init__(
        self,
        group: zarr.Group,
        name: str,
        shape: tuple[int, ...],
        dtype: np.typing.DTypeLike,
        attributes: Mapping | None = None,
        dimensions: Sequence[str] | None = None,
    ) -> None:
        """Create the array; the mask follows only once a gap appears."""
        self.values = ArrayWriter(group, name, shape, dtype, attributes, dimensions)
        self.mask, self.steps = None, 0
        names = dimensions or dimension_names(name, len(shape))
        self.new_mask = lambda ndim: ArrayWriter(group, f"{name}_ok", shape[:ndim], bool, None, names[:ndim])

    def append(self, block: np.ndarray, ok: np.ndarray | None = None) -> None:
        """Add steps in order; `ok` tells which values are readings, `None` that all are."""
        wide = None if ok is None else ok.reshape(ok.shape + (1,) * (block.ndim - ok.ndim))
        bad = ~np.isfinite(block) if ok is None else wide & ~np.isfinite(block)
        if bad.any():
            raise ValueError(
                f"{self.values.array.path}: {int(bad.sum())} readings are not finite, first "
                f"at step {self.steps + int(np.argwhere(bad)[0, 0])}: diverged run, or gaps?"
            )
        if ok is not None and not ok.all():
            block = np.where(wide, block, block.dtype.type(np.nan if block.dtype.kind in "fc" else 0))
            if self.mask is None:
                self.mask = self.new_mask(ok.ndim)
                self.fill_mask(self.steps)
        self.values.append(block)
        self.steps += len(block)
        if self.mask is not None and ok is not None:
            self.mask.append(np.asarray(ok, bool))
        elif self.mask is not None:
            self.fill_mask(len(block))

    def fill_mask(self, steps: int) -> None:
        """Mark whole steps as read, a bounded number at a time."""
        width = self.mask.buffer.shape[1:]
        size = max(1, BLOCK // max(1, math.prod(width)))
        for lo in range(0, steps, size):
            self.mask.append(np.ones((min(size, steps - lo), *width), bool))

    def close(self) -> zarr.Array:
        """Seal the values, and the mask if there is one."""
        array = self.values.close()
        if self.mask is not None:
            self.mask.close()
        return array


def write_series(
    group: zarr.Group,
    name: str,
    read: Callable[[int, int], tuple[np.ndarray, np.ndarray | None]],
    rows: np.ndarray,
    attributes: Mapping | None = None,
    dimensions: Sequence[str] | None = None,
) -> None:
    """Write a time series block by block, and `NAME_ok` if any reading is missing.

    `read(lo, hi)` returns source rows, and which of their values are readings (`None`
    for all). `rows` gives the place of each source row in the series, in order. Steps
    that no row fills are gaps too. See `SeriesWriter` for what gaps hold.
    """
    first, _ = read(0, 1)
    dtype, shape = first.dtype.newbyteorder("="), (int(rows[-1]) + 1, *first.shape[1:])
    if not len(first) or 0 in shape:
        raise ValueError(f"{group.path}/{name}: no readings of shape {first.shape}")
    writer, whole = SeriesWriter(group, name, shape, dtype, attributes, dimensions), len(rows) == shape[0]
    size = max(1, BLOCK // (math.prod(shape[1:]) * dtype.itemsize))
    for lo in range(0, shape[0], size):
        hi = min(lo + size, shape[0])
        a, b = np.searchsorted(rows, (lo, hi))
        values, found = read(a, b)
        block, ok = values.astype(dtype), found
        if not whole:
            at = rows[a:b] - lo
            block = np.zeros((hi - lo, *shape[1:]), dtype)
            ok = np.zeros((hi - lo, *(shape[1:] if found is None else found.shape[1:])), bool)
            block[at], ok[at] = values, True if found is None else found
        writer.append(block, ok)
    writer.close()


def plain(attributes: Mapping) -> dict[str, object]:
    """Return attributes as JSON can hold them, as text where it cannot."""
    found = {}
    for key, value in attributes.items():
        value = value.tolist() if isinstance(value, np.generic | np.ndarray) else value
        value = value.decode(errors="replace") if isinstance(value, bytes) else value
        try:
            json.dumps(value, allow_nan=False)
        except TypeError, ValueError:
            value = str(value)
        found[str(key)] = value
    return found


def write_bytes(group: zarr.Group, name: str, data: bytes) -> zarr.Array:
    """Keep bytes as they are, as a sealed array. There must be some: Zarr stores no empty array."""
    if not data:
        raise ValueError(f"{name} is empty: there is nothing to keep")
    return write_array(
        group,
        name,
        np.frombuffer(data, np.uint8),
        dimensions=[f"{name}_byte"],
        content="file",
    )


def write_file(group: zarr.Group, path: str | Path) -> zarr.Array:
    """Keep a small file as it is, byte for byte, as a sealed array named after it."""
    return write_bytes(group, Path(path).name, Path(path).read_bytes())


def read_file(array: zarr.Array) -> bytes:
    """Return the bytes of a kept file, checked against its seal."""
    return b"".join(b.tobytes() for b in read_blocks(array, shard_cuts(array)))


@contextmanager
def new_replica(
    raw: StoreLike | zarr.Group,
    name: str,
    *,
    dt: float,
    dt_unit: str,
    continues: str | None = None,
    replace_unfinished: bool = False,
    **attributes: object,
) -> Generator[zarr.Group]:
    """Create a replica that readers accept only once the block ends without an error.

    The time step belongs to the replica, so nothing is inferred from, or written to,
    the rest of the store. The attribute `arrays` lists what the block wrote, for `verify`.
    If step 0 is not at time 0, pass its time as `t0`, in the same unit. `continues` names the
    replica of the store that this one goes on from: the attribute of that name notes it, and
    the run that both are parts of, for `families`. A replica left by
    a killed run blocks its name until it is replaced on purpose, because another process
    might still be writing it.
    """
    if not (np.isfinite(dt) and dt > 0 and dt_unit):
        raise ValueError(f"{name}: dt must be positive and have a unit, got {dt}")
    root = open_raw(raw, "a")
    if continues is not None:
        if name == continues or continues not in root or not root[continues].attrs.get("complete"):
            raise ValueError(f"{name} cannot continue {continues!r}: the store has no finished replica of that name")
        attributes["continues"] = {"replica": continues, "run": run_of(root[continues]) or continues}
    if name in root:
        if root[name].attrs.get("complete"):
            raise FileExistsError(f"{name} is already in the store")
        if not replace_unfinished:
            raise FileExistsError(f"{name} is unfinished: pass replace_unfinished")
        del root[name]
    elif not sync((place := root.store_path / name).is_empty()):
        if not replace_unfinished:
            raise FileExistsError(
                f"{name} has files but is no replica, as after a killed deletion or a lost zarr.json: "
                "look at it, then pass replace_unfinished to clear it"
            )
        sync(place.delete_dir())
    clock = {"dt": float(dt), "dt_unit": dt_unit, "complete": False}
    group = root.create_group(name, attributes=attributes | clock)
    try:
        yield group
        if unsealed := [a.path for a in arrays(group) if "sha256" not in a.attrs]:
            raise ValueError(f"not written with write_array or sealed: {unsealed}")
        check_dimensions(group)
    except BaseException:
        del root[name]
        raise
    held = [a.path.removeprefix(f"{group.path}/") for a in arrays(group)]
    group.update_attributes({"arrays": held, "complete": True})


def origins_of(replica: zarr.Group) -> list[str]:
    """Return the runs that a replica says it belongs to: as a part that continues another, and as a piece."""
    before, piece = replica.attrs.get("continues"), replica.attrs.get("cut_from", {})
    if isinstance(before, dict):
        before = before.get("run")
    return [run for run in (before, piece.get("run")) if isinstance(run, str)]


def run_of(replica: zarr.Group) -> str | None:
    """Return the run that a replica is a part or a piece of, or None if it is a run of its own."""
    return next(iter(origins_of(replica)), None)


def check_dimensions(replica: zarr.Group) -> None:
    """Refuse a group whose arrays give one dimension two lengths, as xarray would."""
    lengths = {}
    for array in arrays(replica):
        names = array.metadata.dimension_names or ()
        for name, length in zip(names, array.shape, strict=False):
            key = array.path.rpartition("/")[0], name
            if lengths.setdefault(key, length) != length:
                raise ValueError(
                    f"{array.path}: {name} has {length} steps, and {lengths[key]} "
                    "elsewhere in the group: use another group, or pass `dimensions`"
                )


def rounding_of(times: np.ndarray) -> float:
    """Return how far times may be off for being held in their dtype."""
    if times.dtype.kind != "f":
        return 0.0
    return 2 * float(np.spacing(np.abs(times).max()))


def steps_of(replica: zarr.Group, times: np.ndarray, unit: str, resolution: float) -> np.ndarray:
    """Return the step of a replica that each time falls on.

    Times are in `unit` and known to within `resolution`, however large they are. Those
    that are off the steps, repeated or out of order raise.
    """
    own = replica.attrs["dt_unit"]
    if unknown := {unit, own} - set(PICOSECONDS):
        raise ValueError(f"{replica.path}: {unknown} is not a unit of time, use one of {[*PICOSECONDS]}")
    dt, t0 = replica.attrs["dt"], replica.attrs.get("t0", 0.0)
    scale = PICOSECONDS[unit] / PICOSECONDS[own]
    times = np.asarray(times, np.float64) * scale
    if len(times) < 2 or not np.isfinite(times).all():
        raise ValueError(f"{replica.path}: a clock needs at least two times, all finite")
    since = times - t0
    rounding = 1e-12 * np.abs(since) + 2 * np.spacing(np.abs(times))
    allowed = resolution * scale + rounding
    if allowed.max() > dt / 4:
        raise ValueError(
            f"{replica.path}: times known to {allowed.max():g} {own} cannot be placed on steps of {dt:g} {own}"
        )
    steps = np.rint(since / dt)
    away = np.abs(since - steps * dt) > allowed
    if away.any() or steps[0] < 0:
        i = int(np.argmax(away))
        raise ValueError(f"{replica.path}: time {i}, {since[i]:.10g} {own} after t0, is not a step of {dt:g} {own}")
    gaps = np.diff(steps)
    if (gaps < 1).any():
        i = 1 + int(np.argmax(gaps < 1))
        raise ValueError(
            f"{replica.path}: time {i} is {gaps[i - 1] * dt:g} {own} after the last one: repeated or out of order"
        )
    return steps.astype("i8")


def place_on_clock(replica: zarr.Group, times: np.ndarray, unit: str, resolution: float) -> dict[str, int]:
    """Return the `every` and `offset` that put these times on a replica's steps.

    See `steps_of`. Missing and irregular times raise as well.
    """
    steps = steps_of(replica, times, unit, resolution)
    gaps = np.diff(steps)
    if (gaps != gaps[0]).any():
        i = 1 + int(np.argmax(gaps != gaps[0]))
        raise ValueError(
            f"{replica.path}: time {i} is {gaps[i - 1] * replica.attrs['dt']:g} "
            f"{replica.attrs['dt_unit']} after the last one: missing or irregular"
        )
    return {"every": int(gaps[0]), "offset": int(steps[0])}


def place_with_gaps(
    replica: zarr.Group, times: np.ndarray, unit: str, resolution: float
) -> tuple[dict[str, int], np.ndarray]:
    """Return `every` and `offset`, and the place of each row in a series with gaps.

    For recorders, which leave out the rows they lost, and whose stamps may be off by
    `STRAY`. At least half of the rows must be there: fewer means a wrong time stamp, or
    a log of events, which has no clock.
    """
    clock = replica.attrs
    stray = STRAY * clock["dt"] * PICOSECONDS[clock["dt_unit"]] / PICOSECONDS[unit]
    steps = steps_of(replica, times, unit, max(stray, resolution))
    every = int(np.gcd.reduce(np.diff(steps)))
    rows = (steps - steps[0]) // every
    if len(rows) < (rows[-1] + 1) / 2:
        raise ValueError(
            f"{replica.path}: {len(rows)} rows for {rows[-1] + 1} steps of "
            f"{every * replica.attrs['dt']:g} {replica.attrs['dt_unit']}"
        )
    return {"every": every, "offset": int(steps[0])}, rows


def arrays(node: zarr.Group | zarr.Array) -> list[zarr.Array]:
    """List every array at or below a node, by path."""
    if isinstance(node, zarr.Array):
        return [node]
    found = [m for m in members_of(node) if isinstance(m, zarr.Array)]
    return sorted(found, key=lambda a: a.path)


def read_blocks(array: zarr.Array, cuts: list[int]) -> Iterator[np.ndarray]:
    """Yield `array[lo:hi]` between cuts covering it, then check it against its seal.

    A missing chunk raises instead of reading as the fill value.
    """
    array, digest = strict(array), Digest(array.dtype, array.shape)
    for lo, hi in pairwise(cuts):
        block = np.asarray(array[lo:hi])
        digest.update(block)
        yield block
    if digest.hexdigest() != seal_of(array):
        raise ValueError(f"{array.path}: contents differ from what was sealed")


def strict(array: zarr.Array) -> zarr.Array:
    """Return the array set to raise on a missing chunk."""
    return array.with_config({"read_missing_chunks": False})


def seal_of(array: zarr.Array) -> str:
    """Return an array's recorded digest, or say how to get one."""
    if "sha256" not in array.attrs:
        raise ValueError(f"{array.path} is not sealed: use write_array, or seal it")
    return array.attrs["sha256"]


def shard_cuts(array: zarr.Array) -> list[int]:
    """Cut the first axis at shard boundaries."""
    step = (array.shards or array.chunks)[0]
    return [*range(0, array.shape[0], step), array.shape[0]]


def seal(node: zarr.Group | zarr.Array) -> None:
    """Record the digest of arrays written by other means; check those that have one.

    Zarr leaves out chunks that hold nothing but the fill value, unless told otherwise, and
    then they look the same as lost ones. Arrays with such chunks are refused.
    """
    for array in arrays(node):
        if "sha256" in array.attrs:
            for _ in read_blocks(array, shard_cuts(array)):
                pass
            continue
        digest = Digest(array.dtype, array.shape)
        doubt = f"{array.path}: a chunk is absent or holds the fill value only, so it may be lost: use write_array"
        for lo, hi in pairwise(shard_cuts(array)):
            try:
                block = np.asarray(strict(array)[lo:hi])
            except ChunkNotFoundError as error:
                raise ValueError(doubt) from error
            if array.shards is not None and any(holds_only(c, array.fill_value) for c in inner_chunks(block, array)):
                raise ValueError(doubt)
            digest.update(block)
        array.update_attributes({"sha256": digest.hexdigest()})


def inner_chunks(block: np.ndarray, array: zarr.Array) -> Iterator[np.ndarray]:
    """Yield the parts of a block that share a chunk within a shard."""
    grid = [range(0, size, chunk) for size, chunk in zip(block.shape, array.chunks, strict=True)]
    for corner in product(*grid):
        yield block[tuple(slice(lo, lo + chunk) for lo, chunk in zip(corner, array.chunks, strict=True))]


def holds_only(x: np.ndarray, value: object) -> bool:
    """Tell whether every element equals a value, NaN included."""
    return bool(np.isnan(x).all() if x.dtype.kind in "fc" and np.isnan(value) else (x == value).all())


async def folders_in(group: zarr.Group, known: set[str]) -> list[str]:
    """List the folders with files directly under a group, except known ones."""
    found = []
    async for name in group.store.list_dir(group.path):
        path = f"{group.path}/{name}".lstrip("/")
        if name in known or name == "zarr.json":
            continue
        if [key async for key in group.store.list_prefix(path) if key.startswith(f"{path}/")]:
            found.append(path)
    return found


async def stray_folders(groups: Sequence[zarr.Group], members: Sequence[zarr.Array | zarr.Group]) -> list[str]:
    """List the folders with files under any of the groups that are none of the members, some groups at a time."""
    children, turns = {group.path: set() for group in groups}, asyncio.Semaphore(64)
    for member in members:
        children[member.path.rpartition("/")[0]].add(member.basename)

    async def within(group: zarr.Group) -> list[str]:
        """Wait for a turn, which spares a bucket thousands of requests at once."""
        async with turns:
            return await folders_in(group, children[group.path])

    return [path for found in await asyncio.gather(*map(within, groups)) for path in found]


def members_of(group: zarr.Group) -> list[zarr.Array | zarr.Group]:
    """Return all arrays and groups in a group as they are now.

    Zarr goes by consolidated metadata where it finds some, and writes them into a replica,
    out of date, when an attribute is set through a handle that was opened by them.
    """
    found = {m.path: m for _, m in open_raw(group).members(max_depth=None, use_consolidated_for_children=False)}
    for path, old in sorted(found.items()):
        if isinstance(old, zarr.Group) and old.metadata.consolidated_metadata is not None and found.get(path) is old:
            found = {p: m for p, m in found.items() if not p.startswith(f"{path}/")}
            found |= {m.path: m for m in members_of(old)}
    return [*found.values()]


def mask_of(replica: zarr.Group, name: str, kind: str = "ok") -> zarr.Array | None:
    """Return the mask `NAME_KIND` of a variable, or None if there is none; raise if it is lost."""
    path = f"{name}_{kind}"
    if path in replica:
        return replica[path]
    if path in replica.attrs.get("arrays", []):
        raise ValueError(f"{replica.name}/{path} is lost: it marked the gaps of {name}")
    return None


def verify(node: StoreLike | zarr.Group | zarr.Array) -> dict[str, str]:
    """Reread every array and return the damaged ones, each with its error; nothing if all is well.

    Takes a store or a group in one by path, as `open_raw` does, or an open group or array,
    and raises for anything else. For packs, see `verify_pack`. Unfinished replicas are
    reported too, folders without metadata, and arrays that a replica held when it was
    finished and has no more. Of a part of a replica, only its own arrays are judged: whether
    all are there, the replica knows. One that is gone as a whole leaves nothing to report:
    compare their number. If there is no array and nothing else to report, that is reported,
    under the path of the group, "" for a store: a wrong name, opened for writing, makes an
    empty one.
    """
    bad, members = {}, []
    if not isinstance(node, zarr.Array):
        node = open_raw(node)
        members = members_of(node)
        if node.metadata.zarr_format == 3 and not sync((node.store_path / "zarr.json").exists()):
            bad[node.path] = "its zarr.json is lost"  # an open handle remembers it
        groups = [node, *(m for m in members if isinstance(m, zarr.Group))]
        bad |= dict.fromkeys(sync(stray_folders(groups, members)), "files without a zarr.json")
    found = sorted((m for m in [node, *members] if isinstance(m, zarr.Array)), key=lambda a: a.path)
    paths = {a.path for a in found}
    for group in [node, *members]:
        if isinstance(group, zarr.Group) and "complete" in group.attrs:
            if not group.attrs["complete"]:
                bad[group.path] = "unfinished"
            held = (f"{group.path}/{path}".lstrip("/") for path in group.attrs.get("arrays", []))
            bad |= {path: "missing" for path in held if path not in paths}
    for array in found:
        try:
            for _ in read_blocks(array, shard_cuts(array)):
                pass
        except Exception as error:  # ruff: ignore[catch-exception-or-base-exception] - each codec raises its own type
            bad[array.path] = f"{type(error).__name__}: {error}"
    if not found and not bad:
        bad[node.path] = EMPTY
    return bad


def archive(raw: str | Path, target: str | Path) -> Path:
    """Write a finished store as one .zip file, which reads like the store itself.

    For stores of many short replicas, which take about a dozen files each. Open it with
    `open_raw`. It cannot be added to; the chunks are compressed already and stay as they
    are. The file is read back and compared with the seals before it gets its name.
    """
    raw, target = Path(raw), Path(target)
    root = open_raw(raw)
    if target.suffix != ".zip":
        raise ValueError(f"{target} must end in .zip")
    if target.exists():
        raise FileExistsError(f"{target} exists")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".zip-") as folder:
        draft = Path(folder) / target.name
        with zipfile.ZipFile(draft, "w", zipfile.ZIP_STORED) as z:
            for path in sorted(p for p in raw.rglob("*", recurse_symlinks=True) if p.is_file()):
                z.write(path, path.relative_to(raw))
        copy = open_raw(draft)
        if bad := {path: what for path, what in verify(copy).items() if what != EMPTY}:
            raise ValueError(f"{raw}: damaged, not archived: {bad}")
        if lost := {a.path for a in arrays(root)} ^ {a.path for a in arrays(copy)}:
            raise ValueError(f"{raw}: not archived as it is: {lost}")
        os.link(draft, target)
    return target


def open_raw(raw: StoreLike | zarr.Group, mode: Literal["r", "a"] = "r") -> zarr.Group:
    """Open a store by path, URL, or the name of a .zip file written by `archive`, or a group afresh.

    What others wrote since is seen: consolidated metadata is passed over, and the listings
    that fsspec remembers of a bucket are dropped.
    """
    if isinstance(raw, zarr.Group):
        root = raw
        if raw.metadata.consolidated_metadata is not None:
            mode = "r" if raw.read_only else "r+"
            root = zarr.open_group(raw.store, path=raw.path, mode=mode, use_consolidated=False)
    else:
        if isinstance(raw, str | Path) and str(raw).endswith(".zip"):
            if mode != "r":
                raise ValueError(f"{raw}: an archive cannot be added to")
            raw = ZipStore(raw, mode="r")
        root = zarr.open_group(raw, mode=mode, use_consolidated=False)
    store = root.store
    while isinstance(store, WrapperStore):
        store = store._store
    layer = getattr(store, "fs", None)
    while hasattr(layer, "invalidate_cache"):  # a file system may stand on another
        layer.invalidate_cache()
        layer = getattr(layer, "fs", None) or getattr(layer, "sync_fs", None)
    return root
