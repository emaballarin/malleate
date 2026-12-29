"""Write, seal and verify raw Zarr v3 stores.

Every array goes through one writer, which sets checksums and a fill value that cannot
be mistaken for data, and records the SHA-256 of the array's contents in its attributes.
That digest does not depend on chunks, codecs, dates or location, so a copy keeps it.
"""

import argparse
import hashlib
import json
import math
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import Crc32cCodec
from zarr.codecs import ZstdCodec
from zarr.codecs.numcodecs import PCodec
from zarr.storage import StoreLike

CHUNK, SHARD = 4 << 20, 128 << 20  # uncompressed bytes
BLOCK = 32 << 20  # bytes of a series read at once
PICOSECONDS = {"fs": 1e-3, "ps": 1.0, "ns": 1e3, "us": 1e6, "ms": 1e9, "s": 1e12}
PICOSECONDS |= {"min": 60e12, "h": 3600e12, "d": 86400e12}
STRAY = 0.01  # of a step: how far a recorder's time stamp may be off
PCO_DTYPES = {"f2", "f4", "f8", "i2", "i4", "i8", "u2", "u4", "u8"}


def layout(shape: tuple[int, ...], dtype: np.dtype) -> dict:
    """Choose chunks and shards along the first axis; small arrays are one chunk."""
    row = max(1, int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize)
    chunk = max(1, CHUNK // row)
    if shape[0] <= chunk:
        return {"chunks": shape}
    shard = chunk * max(1, SHARD // (chunk * row))
    return {"chunks": (chunk, *shape[1:]), "shards": (shard, *shape[1:])}


def recipe(dtype: np.dtype) -> dict:
    """Return codecs with a checksum, and a fill value that exposes a lost chunk."""
    fill = {"f": np.nan, "c": np.nan, "b": True}.get(dtype.kind, 0)
    codecs = {"compressors": ZstdCodec(level=3, checksum=True)}
    if f"{dtype.kind}{dtype.itemsize}" in PCO_DTYPES:
        codecs = {"serializer": PCodec(level=8), "compressors": Crc32cCodec()}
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
    ) -> None:
        """Create the array; it stays unsealed, and so unusable, until `close`.

        The first axis is time, unless `dimensions` names the axes otherwise.
        """
        dtype = np.dtype(dtype)
        if dtype.kind not in "fciub" or not shape or 0 in shape:
            raise ValueError(f"{name}: cannot store {dtype} of shape {shape}")
        self.array = group.create_array(
            name,
            shape=shape,
            dtype=dtype,
            attributes=dict(attributes or {}),
            dimension_names=dimensions or dimension_names(name, len(shape)),
            **layout(shape, dtype),
            **recipe(dtype),
        )
        shard = (self.array.shards or self.array.chunks)[0]
        self.buffer = np.empty((min(shard, shape[0]), *shape[1:]), dtype)
        self.digest, self.written, self.held = Digest(dtype, shape), 0, 0

    def append(self, block: np.ndarray) -> None:
        """Add steps in order; whole shards are written as they fill up."""
        block = np.asarray(block)
        if block.dtype != self.buffer.dtype or block.shape[1:] != self.buffer.shape[1:]:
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
    that no row fills are gaps too. Gaps hold NaN, or 0 in integers. A reading that is
    not finite raises: only the source can say that a NaN is a gap.
    """
    first, _ = read(0, 1)
    dtype, shape = first.dtype.newbyteorder("="), (int(rows[-1]) + 1, *first.shape[1:])
    if not len(first) or 0 in shape:
        raise ValueError(f"{group.path}/{name}: no readings of shape {first.shape}")
    x = ArrayWriter(group, name, shape, dtype, attributes, dimensions)
    mask, whole = None, len(rows) == shape[0]
    size = max(1, BLOCK // (math.prod(shape[1:]) * dtype.itemsize))
    for lo in range(0, shape[0], size):
        hi = min(lo + size, shape[0])
        a, b = np.searchsorted(rows, (lo, hi))
        values, found = read(a, b)
        block, ok = values.astype(dtype), found
        if not whole:
            at = rows[a:b] - lo
            block = np.zeros((hi - lo, *shape[1:]), dtype)
            ok = np.zeros(block.shape, bool)
            block[at], ok[at] = values, True if found is None else found
        bad = ~np.isfinite(block) if ok is None else ok & ~np.isfinite(block)
        if bad.any():
            raise ValueError(
                f"{group.path}/{name}: {int(bad.sum())} readings are not finite, first "
                f"at step {lo + int(np.argwhere(bad)[0, 0])}: diverged run, or gaps?"
            )
        if ok is not None and not ok.all():
            block[~ok] = np.nan if dtype.kind in "fc" else 0
            if mask is None:
                mask = ArrayWriter(group, f"{name}_ok", shape, bool, None, dimensions)
                for start in range(0, lo, size):
                    mask.append(np.ones((min(size, lo - start), *shape[1:]), bool))
        x.append(block)
        if mask is not None:
            mask.append(np.ones(block.shape, bool) if ok is None else ok)
    x.close()
    if mask is not None:
        mask.close()


def plain(attributes: Mapping) -> dict[str, object]:
    """Return attributes as JSON can hold them, as text where it cannot."""
    found = {}
    for key, value in attributes.items():
        value = value.tolist() if isinstance(value, np.generic | np.ndarray) else value
        try:
            json.dumps(value, allow_nan=False)
        except TypeError, ValueError:
            value = str(value)
        found[str(key)] = value
    return found


def write_bytes(group: zarr.Group, name: str, data: bytes) -> zarr.Array:
    """Keep bytes as they are, as a sealed array."""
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
    replace_unfinished: bool = False,
    **attributes: object,
) -> Generator[zarr.Group]:
    """Create a replica that readers accept only once the block ends without an error.

    The time step belongs to the replica, so nothing is inferred from, or written to,
    the rest of the store. If step 0 is not at time 0, pass its time as `t0`, in the
    same unit. A replica left by a killed run blocks its name until it is replaced on
    purpose, because another process might still be writing it.
    """
    if not (np.isfinite(dt) and dt > 0 and dt_unit):
        raise ValueError(f"{name}: dt must be positive and have a unit, got {dt}")
    root = raw if isinstance(raw, zarr.Group) else zarr.open_group(raw, mode="a")
    if name in root:
        if root[name].attrs.get("complete"):
            raise FileExistsError(f"{name} is already in the store")
        if not replace_unfinished:
            raise FileExistsError(f"{name} is unfinished: pass replace_unfinished")
        del root[name]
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
    group.update_attributes({"complete": True})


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
    found = [m for _, m in node.members(max_depth=None) if isinstance(m, zarr.Array)]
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
    """Record the digest of arrays written by other means; check those that have one."""
    for array in arrays(node):
        if "sha256" in array.attrs:
            for _ in read_blocks(array, shard_cuts(array)):
                pass
            continue
        digest = Digest(array.dtype, array.shape)
        for lo, hi in pairwise(shard_cuts(array)):
            digest.update(np.asarray(strict(array)[lo:hi]))
        array.update_attributes({"sha256": digest.hexdigest()})


def verify(node: zarr.Group | zarr.Array) -> dict[str, str]:
    """Reread every array and return the damaged ones, each with its error."""
    bad = {}
    for array in arrays(node):
        try:
            for _ in read_blocks(array, shard_cuts(array)):
                pass
        except Exception as error:  # ruff: ignore[catch-exception-or-base-exception] - each codec raises its own type
            bad[array.path] = f"{type(error).__name__}: {error}"
    return bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check every array against its seal.")
    parser.add_argument("raw", help="path or URL of a raw store")
    root = zarr.open_group(parser.parse_args().raw, mode="r")
    damaged = verify(root)
    print("\n".join(f"{k}: {v}" for k, v in damaged.items()) or "all arrays match")
    raise SystemExit(bool(damaged))
