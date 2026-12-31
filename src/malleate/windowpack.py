"""Pack sealed Zarr replicas into memory-mapped files and index windows over them.

Raw layout is `<replica>/<group>/<variable>`, time first, written by `rawstore`. The
group attributes `every` and `offset` (in base steps, default 1 and 0) give the clock
its variables share. An optional boolean `<variable>_ok`, matching the variable's
leading dimensions, marks the readings that exist. Without it the variable counts as
complete, and packing fails on a value that is not finite.

A pack is a folder `<out>/<hash>/pack.json` that points at one safetensors file per
replica in `<out>/files/`. Files are named after their inputs, so packs share them.
"""

import hashlib
import json
import math
import mmap
import operator
import os
import tempfile
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import suppress
from functools import cached_property
from pathlib import Path
from typing import IO
from typing import NamedTuple

import numpy as np
import zarr
from zarr.storage import StoreLike

from .rawstore import mask_of
from .rawstore import new_replica
from .rawstore import open_raw
from .rawstore import read_blocks
from .rawstore import run_of
from .rawstore import seal_of
from .rawstore import write_array

PACK_FORMAT = 1  # raise it, once packs are in use, if the same inputs would give different files
EXACT = 2**53  # integers beyond it do not fit in FP64
KINDS = "<f4", "<f8", "|u1"
MOMENTS = ".count", ".mean", ".m2", ".n_ok", ".shortest_resultant"  # endings of what is stored beside a variable
BLOCK = 32 << 20  # bytes of raw data handled at once; it affects rounding of moments
DTYPES = {"F32": np.dtype("<f4"), "F64": np.dtype("<f8"), "I64": np.dtype("<i8"), "U8": np.dtype("|u1")}
CODES = {dtype: code for code, dtype in DTYPES.items()}


def map_tensors(path: Path) -> dict[str, np.ndarray]:
    """Map a safetensors file read-only, and return its tensors as views of the map.

    One map per file, which does not keep the file open: a dataset can have more
    replicas than a process may have open files.
    """
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ, trackfd=False)
    header.pop("__metadata__", None)
    return {
        name: np.ndarray(
            tuple(h["shape"]),
            DTYPES[h["dtype"]],
            data,
            offset=8 + size + h["data_offsets"][0],
        )
        for name, h in header.items()
    }


def request_rows(tensor: np.ndarray, rows: np.ndarray, parts: np.ndarray | None = None) -> None:
    """Ask the kernel to start reading these rows, all at once, without waiting.

    With `parts`, one index for each line of `rows`, only that part of a row along its first axis.
    """
    size, page = tensor.strides[0], mmap.PAGESIZE
    offset = tensor.ctypes.data - np.frombuffer(tensor.base, np.uint8).ctypes.data
    first = offset + rows * size
    if parts is not None:
        size = tensor.strides[1]
        first += parts[:, None] * size
    first = first.ravel()
    for lo, hi in zip((first // page * page).tolist(), (first + size).tolist()):
        tensor.base.madvise(mmap.MADV_WILLNEED, lo, hi - lo)


def write_header(f: IO[bytes], specs: dict[str, tuple[np.dtype, tuple[int, ...]]]) -> dict[str, int]:
    """Write a safetensors header and return where each tensor's bytes start."""
    header, end = {}, 0
    for name, (dtype, shape) in specs.items():
        begin, end = end, end + math.prod(shape) * dtype.itemsize
        header[name] = {
            "dtype": CODES[dtype],
            "shape": list(shape),
            "data_offsets": [begin, end],
        }
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    f.write(len(text).to_bytes(8, "little") + text)
    return {k: 8 + len(text) + h["data_offsets"][0] for k, h in header.items()}


def publish(path: Path, write: Callable[[IO[bytes]], None]) -> None:
    """Fill a private temporary file, then name it in one step unless the name is taken.

    The first finished file wins, so what is recorded about it stays true.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".partial")
    try:
        with open(fd, "w+b") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(name, 0o644)
        with suppress(FileExistsError):
            os.link(name, path)
    finally:
        os.unlink(name)


def file_digest(path: Path) -> str:
    """Return the SHA-256 of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan_variable(replica: zarr.Group, name: str, spec: dict) -> dict:
    """Find a variable's array, masks and clock, and refuse what the clock cannot do."""
    array, clock = replica[name], replica[name.rpartition("/")[0]].attrs
    if (axes := array.metadata.dimension_names) and axes[0] != "time":
        raise ValueError(f"{array.path} is not a time series: its axes are {axes}")
    if array.dtype.kind == "c":
        raise ValueError(f"{array.path} is complex: store its real and imaginary parts as two variables")
    e, o = clock.get("every", 1), clock.get("offset", 0)
    if not (isinstance(e, int) and isinstance(o, int) and e > 0):
        raise ValueError(f"{array.path}: every={e} and offset={o} must be whole numbers of steps")
    every, offset, average = spec["every"], spec["offset"], spec["average"]
    if every % e or (offset - o) % e or offset < o:
        raise ValueError(
            f"{array.path} is read every {e} steps from {o}: it has no readings every {every} from {offset}"
        )
    if average > 1 and average % e:
        raise ValueError(f"{array.path}: cannot average {average} of every {e} steps")
    masks = [mask_of(replica, name, kind) for kind in dict.fromkeys(("ok", spec["mask"]))]
    if masks[-1] is None and spec["mask"] != "ok":
        raise KeyError(f"mask {replica.name}/{name}_{spec['mask']} does not exist")
    masks = [m for m in masks if m is not None]
    if wrong := [m.path for m in masks if m.shape != array.shape[: m.ndim]]:
        raise ValueError(f"{wrong} do not match {array.path} of shape {array.shape}")
    window = max(1, average // e)
    rule = {k: array.attrs[k] for k in ("reduce", "range") if k in array.attrs}
    dtype = np.dtype(spec["dtype"][name])
    if dtype == np.uint8:
        if array.dtype not in (np.uint8, bool):
            raise ValueError(f"{array.path} is {array.dtype}, and only uint8 and booleans fit into bytes")
        if window > 1 and rule.get("reduce") != "last":
            raise ValueError(
                f"{array.path}: a mean does not fit into bytes: pack it as '<f4', or declare reduce='last'"
            )
    return {
        "array": array,
        "masks": masks,
        "clock": (e, o),
        "begin": (offset - o) // e,
        "size": every // e,
        "window": window,
        "rule": rule if window > 1 else {},
        "dtype": dtype,
    }


def file_key(plans: dict[str, dict], spec: dict) -> str:
    """Hash everything that decides a replica's file: contents, clock, rules, format."""
    inputs = {
        name: [seal_of(p["array"]), [seal_of(m) for m in p["masks"]]]
        + [p[k] for k in ("begin", "size", "window", "rule")]
        + [p["dtype"].str]
        for name, p in plans.items()
    }
    text = json.dumps([PACK_FORMAT, inputs, spec["min_block"]], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check(
    x: np.ndarray, parts: list[np.ndarray], array: zarr.Array, lo: int, limit: int, clock: tuple[int, int] = (1, 0)
) -> np.ndarray | None:
    """Join the masks of one block, and refuse readings that are not finite or exact.

    The block starts at row `lo` of the array. `clock`, its `every` and `offset`, turns rows
    into base steps for the message.
    """
    ok = None
    for part in parts:
        if part.dtype != bool or part.shape != x.shape[: part.ndim]:
            raise ValueError(f"{array.path}: a mask is not boolean or does not match")
        part = part.reshape(part.shape + (1,) * (x.ndim - part.ndim))
        ok = part if ok is None else ok & part
    bad = ~np.isfinite(x) if ok is None else ok & ~np.isfinite(x)
    if bad.any():
        first = clock[1] + clock[0] * (lo + int(np.argwhere(bad)[0, 0]))
        raise ValueError(
            f"{array.path}: {int(bad.sum())} readings that should exist are not "
            f"finite, first at step {first} (diverged run or missing mask)"
        )
    if x.dtype.kind in "iu" and (x.max() > limit or x.min() < -limit):
        raise ValueError(f"{array.path}: integers beyond {limit} would be rounded")
    return None if ok is None else np.broadcast_to(ok, x.shape)


def reduce_blocks(
    x: np.ndarray, ok: np.ndarray | None, rule: dict, min_block: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Average axis 1; return the results, and which blocks had enough readings for one.

    Also return the shortest resultant of a circular average: near 0, the angles in some
    block cancel and its mean direction is arbitrary.
    """
    how, shortest = rule.get("reduce"), 1.0
    w = np.ones(x.shape, bool) if ok is None else ok
    count = w.sum(1)
    enough = count >= max(1, math.ceil(min_block * x.shape[1] - 1e-9))

    def mean(v: np.ndarray) -> np.ndarray:
        """Average the present entries of each block."""
        return np.where(w, v, 0.0).sum(1) / np.maximum(count, 1)

    if how == "mean":
        y = mean(x.astype(np.float64))
    elif how == "circular":
        lo, hi = (np.asarray(v, np.float64) for v in rule["range"])
        scale = 2 * np.pi / (hi - lo)
        s, c = mean(np.sin((x - lo) * scale)), mean(np.cos((x - lo) * scale))
        y = lo + np.mod(np.arctan2(s, c) / scale, hi - lo)
        shortest = float(np.hypot(s, c).min(where=enough, initial=1.0))
    elif how == "last":
        y, enough = x[:, -1], enough & w[:, -1]
    else:
        raise ValueError(f"cannot average a variable whose `reduce` attribute is {how!r}")
    return y, enough, shortest


def cast(y: np.ndarray, ok: np.ndarray, dtype: np.dtype, rule: dict, path: str) -> np.ndarray:
    """Convert to the pack's dtype, refusing overflow and staying inside the range.

    What is missing becomes NaN, or 0 in bytes, where only a whole step may be missing: the
    count of its channels then tells.
    """
    whole = ok.all()
    with np.errstate(over="ignore"):
        out = (y if whole else np.where(ok, y, y.dtype.type(0))).astype(dtype)
    if dtype == np.uint8:
        rows = ok.reshape(len(ok), -1)
        if (rows.any(1) != rows.all(1)).any():
            raise ValueError(f"{path}: steps are partly missing, which bytes cannot tell: pack it as '<f4'")
        return out
    if not np.isfinite(out).all():  # readings are finite, so a mean or a cast went too far
        raise ValueError(f"{path}: values overflow {dtype}" + ", pack as '<f8'" * (dtype.itemsize < 8))
    if rule.get("reduce") == "circular":
        lo, hi = (np.asarray(v, dtype) for v in rule["range"])
        out = np.where(out >= hi, lo, out)
    if not whole:
        out[~ok] = np.nan
    return out


class Moments:
    """Count, mean and summed squared deviation per channel, merged block by block."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        """Start from no readings."""
        self.count = np.zeros(shape, "<i8")
        self.mean, self.m2 = np.zeros(shape, "<f8"), np.zeros(shape, "<f8")

    def add(self, count: np.ndarray, mean: np.ndarray, m2: np.ndarray) -> None:
        """Merge the moments of another set of readings."""
        total = self.count + count
        share, delta = count / np.maximum(total, 1), mean - self.mean
        self.m2 += m2 + delta**2 * self.count * share
        self.mean += delta * share
        self.count = total

    def add_block(self, y: np.ndarray, ok: np.ndarray) -> None:
        """Merge steps along axis 0, leaving out what is missing."""
        if ok.all():
            mean = y.mean(0, dtype="f8")
            self.add(np.full(mean.shape, len(y)), mean, np.square(y - mean).sum(0))
            return
        count = ok.sum(0)
        mean = np.where(ok, y, 0.0).sum(0, dtype="f8") / np.maximum(count, 1)
        self.add(count, mean, np.square(np.where(ok, y - mean, 0.0)).sum(0))


def write_replica(f: IO[bytes], plans: dict[str, dict], steps: int, spec: dict) -> None:
    """Write one replica's variables on the pack's clock, with their moments."""
    small, big = {}, {}
    # a file does not depend on the order asked for, and short values come last, or they would shift long ones
    for name, p in sorted(plans.items(), key=lambda item: (-item[1]["dtype"].itemsize, item[0])):
        shape = p["array"].shape[1:]
        big[name] = p["dtype"], (steps, *shape)
        small[f"{name}.count"] = DTYPES["I64"], shape
        small[f"{name}.mean"] = small[f"{name}.m2"] = DTYPES["F64"], shape
        if p["masks"]:
            small[f"{name}.n_ok"] = DTYPES["I64"], (steps,)
        if p["rule"].get("reduce") == "circular":
            small[f"{name}.shortest_resultant"] = DTYPES["F64"], (1,)
    if both := small.keys() & big.keys():
        raise ValueError(f"{both}: names ending in {', '.join(MOMENTS)} are taken, rename the variable")
    begins = write_header(f, small | big)
    for name, p in plans.items():
        array, size, window, dtype = (p[k] for k in ("array", "size", "window", "dtype"))
        moments, n_ok, shortest = Moments(array.shape[1:]), [], 1.0
        single = window == 1 or p["rule"].get("reduce") == "last"  # values pass through, without a mean
        limit = 2 ** (np.finfo(dtype if single and dtype != np.uint8 else "f8").nmant + 1)
        width = size * math.prod(array.shape[1:]) * max(4, array.dtype.itemsize)  # its moments take FP64
        chunk = max(1, BLOCK // width)
        starts = [p["begin"] + i * size for i in range(0, steps, chunk)]
        end = min(p["begin"] + steps * size, array.shape[0])
        cuts = sorted({0, *starts, end, array.shape[0]})
        f.seek(begins[name])
        readers = [read_blocks(a, cuts) for a in (array, *p["masks"])]
        for lo, (x, *parts) in zip(cuts, zip(*readers, strict=True)):
            if not p["begin"] <= lo < end:
                continue
            ok = check(x, parts, array, lo, limit, p["clock"])
            if window == 1:
                y, there = x[::size], np.ones(x[::size].shape, bool) if ok is None else ok[::size]
            else:
                n = 1 + (len(x) - window) // size
                rows = size * np.arange(n)[:, None] + np.arange(window)
                gaps = None if ok is None else ok[rows]
                y, there, r = reduce_blocks(x[rows], gaps, p["rule"], spec["min_block"])
                shortest = min(r, shortest)
            y = cast(y, there, dtype, p["rule"], array.path)
            f.write(np.ascontiguousarray(y))
            moments.add_block(y, there)
            n_ok.append(there.reshape(len(y), -1).sum(1))
        found = {"count": moments.count, "mean": moments.mean, "m2": moments.m2}
        if p["masks"]:
            found["n_ok"] = np.concatenate(n_ok)
        if f"{name}.shortest_resultant" in small:
            found["shortest_resultant"] = np.array([shortest])
        for key, value in found.items():
            f.seek(begins[f"{name}.{key}"])
            f.write(value.astype(small[f"{name}.{key}"][0]))


def pack_replica(replica: zarr.Group, files: Path, spec: dict) -> dict[str, object]:
    """Write a replica's file unless it exists, and return its entry for `pack.json`."""
    plans = {name: plan_variable(replica, name, spec) for name in spec["variables"]}
    spans = [(p["array"].shape[0] - p["begin"] - p["window"]) // p["size"] + 1 for p in plans.values()]
    steps = min(spans)
    if steps < 1 or max(spans) - steps > 1:
        raise ValueError(f"{replica.name}: variables span {spans} pack steps")
    path = files / f"{replica.basename}-{file_key(plans, spec)}.safetensors"
    facts = path.with_suffix(".json")
    if not path.exists():
        publish(path, lambda f: write_replica(f, plans, steps, spec))
    if not facts.exists():
        found = {"sha256": file_digest(path), "bytes": path.stat().st_size}
        found["shortest_resultant"] = {
            name.removesuffix(".shortest_resultant"): float(tensor[0])
            for name, tensor in map_tensors(path).items()
            if name.endswith(".shortest_resultant")
        }
        publish(facts, lambda f: f.write(json.dumps(found).encode()))
    clock = {k: replica.attrs[k] for k in ("dt", "dt_unit", "t0") if k in replica.attrs}
    if (run := run_of(replica)) is not None:  # what `families` goes by
        clock["run"] = run
    named = {name: p["array"].metadata.dimension_names or () for name, p in plans.items()}
    axes = {name: [*names[1:]] for name, names in named.items()}  # after time
    return {"file": path.name} | json.loads(facts.read_text()) | clock | {"axes": axes}


def build_pack(
    raw: StoreLike | zarr.Group,
    out: str | Path,
    variables: Sequence[str],
    *,
    replicas: Sequence[str] | None = None,
    every: int = 1,
    offset: int = 0,
    average: int = 1,
    mask: str = "ok",
    min_block: float = 0.5,
    dtype: str | np.dtype | Mapping[str, str | np.dtype] = "<f4",
) -> Path:
    """Build, or complete, a pack and return its folder.

    One step in `every` is kept, as the mean of the first `average` base steps from it.
    `mask` names an extra `<variable>_<mask>` to apply on top of `<variable>_ok`. A mean
    needs a fraction `min_block` of its readings, else it counts as missing. `dtype` is
    that of all variables, or of those it names, and FP32 for the rest: "|u1" keeps images
    and flags in bytes. Any number of processes may call this at once.
    """
    every, offset, average = map(operator.index, (every, offset, average))
    if not 1 <= average <= every:
        raise ValueError(f"average must be between 1 and every={every}, got {average}")
    if not variables or len(set(variables)) < len(variables):
        raise ValueError(f"name each variable once, and at least one: {list(variables)}")
    named = isinstance(dtype, Mapping)
    dtypes = {v: dtype.get(v, "<f4") if named else dtype for v in variables}
    dtypes = {v: d.str if isinstance(d, np.dtype) else d for v, d in dtypes.items()}
    if not 0 <= min_block <= 1 or not {*dtypes.values()} <= {*KINDS}:
        raise ValueError(f"min_block must be a fraction and dtype one of {KINDS}, got {min_block} and {dtype!r}")
    if named and (unknown := dtype.keys() - dtypes.keys()):
        raise ValueError(f"dtype names variables that are not packed: {sorted(unknown)}")
    root = open_raw(raw)
    names = sorted(root.group_keys() if replicas is None else set(replicas))
    if not names:
        raise ValueError("no replicas to pack")
    if unfinished := [r for r in names if not root[r].attrs.get("complete")]:
        raise ValueError(f"unfinished replicas, exclude or rewrite them: {unfinished}")
    spec = {
        "format": PACK_FORMAT,
        "variables": list(variables),
        "every": every,
        "offset": offset,
        "average": average,
        "mask": mask,
        "min_block": min_block,
        "dtype": dtypes,
    }
    out = Path(out)
    entries = {r: pack_replica(open_raw(root[r]), out / "files", spec) for r in names}
    text = json.dumps(spec | {"replicas": entries}, indent=2, sort_keys=True)
    pack = out / hashlib.sha256(text.encode()).hexdigest()[:16]
    if not (pack / "pack.json").exists():
        publish(pack / "pack.json", lambda f: f.write(text.encode()))
    return pack


def read_spec(pack: str | Path) -> dict:
    """Read `pack.json`, refusing other formats."""
    path = Path(pack) / "pack.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run build_pack")
    spec = json.loads(path.read_text())
    # the number started again at 1 on 30/12/2026, and packs then began to tell the dtype of each variable
    if spec.get("format") == PACK_FORMAT and not isinstance(spec.get("dtype"), dict):
        raise ValueError(f"{path} is of an earlier format: build it again")
    if spec.get("format") != PACK_FORMAT:
        raise ValueError(f"{path} has format {spec.get('format')}, not {PACK_FORMAT}")
    return spec


def replica_path(pack: str | Path, replica: str) -> Path:
    """Return the safetensors file that holds a replica."""
    entry = read_spec(pack)["replicas"][replica]
    return Path(pack).parent / "files" / entry["file"]


def verify_pack(pack: str | Path) -> list[str]:
    """Reread a pack, which also caches it, and return the replicas that are damaged."""
    entries = read_spec(pack)["replicas"]
    return [r for r, e in entries.items() if file_digest(replica_path(pack, r)) != e["sha256"]]


def places_of(
    over: str | None, replica: str, spec: dict, tensors: Mapping[str, np.ndarray]
) -> tuple[dict[str, int | None], int]:
    """Return which axis of each variable is called `over`, None where none is, and its length."""
    places = dict.fromkeys(spec["variables"])
    if over is None:
        return places, 1
    axes = spec["replicas"][replica].get("axes")
    if axes is None:
        raise ValueError(f"{replica}: the pack is of an earlier version, and does not name its axes: build it again")
    places |= {name: 1 + names.index(over) for name, names in axes.items() if over in names}
    lengths = {tensors[name].shape[axis] for name, axis in places.items() if axis is not None}
    if not lengths:
        raise ValueError(f"{replica}: no variable has an axis {over!r}, they have {axes}")
    if len(lengths) > 1:
        raise ValueError(f"{replica}: the axis {over!r} has the lengths {sorted(lengths)}")
    return places, lengths.pop()


def merge_moments(count: np.ndarray, mean: np.ndarray, m2: np.ndarray, axis: int) -> tuple[np.ndarray, ...]:
    """Merge the moments along an axis of the channels, as if they were of one channel."""
    total = count.sum(axis, keepdims=True)
    centre = (count * mean).sum(axis, keepdims=True) / np.maximum(total, 1)
    return total.squeeze(axis), centre.squeeze(axis), (m2 + count * (mean - centre) ** 2).sum(axis)


def statistics(
    pack: str | Path, replicas: Sequence[str], *, over: str | None = None
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return each variable's per-channel mean and standard deviation over replicas.

    Pass training replicas only. Nothing is reread: packing stored the moments. A channel
    that was never read has neither, and gets NaN. With `over`, as for `Windows`, those of
    all copies together, in the shape of one.
    """
    found, spec = {}, read_spec(pack)
    for name in spec["variables"]:
        total = None
        for replica in replicas:
            t = map_tensors(replica_path(pack, replica))
            moments = tuple(np.asarray(t[f"{name}.{k}"]) for k in ("count", "mean", "m2"))
            if (axis := places_of(over, replica, spec, t)[0][name]) is not None:
                moments = merge_moments(*moments, axis - 1)
            total = total or Moments(moments[0].shape)
            if moments[0].shape != total.count.shape:
                raise ValueError(f"{name}: {replica} differs in shape")
            total.add(*moments)
        if total is None:
            raise ValueError("no replicas to take statistics of")
        never = total.count == 0
        found[name] = (
            np.where(never, np.nan, total.mean),
            np.sqrt(np.where(never, np.nan, total.m2) / np.maximum(total.count, 1)),
        )
    return found


def pack_to_raw(pack: str | Path, raw: StoreLike | zarr.Group) -> None:
    """Write a pack back as a raw store: what the pack holds, not what it came from."""
    spec = read_spec(pack)
    origin = {"from_pack": Path(pack).name, "average": spec["average"]}
    for replica, entry in spec["replicas"].items():
        tensors = map_tensors(replica_path(pack, replica))
        clock = {k: entry[k] for k in ("dt", "dt_unit", "t0") if k in entry}
        family = {"cut_from": {"run": entry["run"]}} if "run" in entry else {}
        with new_replica(raw, replica, **clock, **origin, **family) as root:
            for name in spec["variables"]:
                parent, _, leaf = name.rpartition("/")
                group = root.require_group(parent)
                group.update_attributes({k: spec[k] for k in ("every", "offset")})
                axes = entry.get("axes", {}).get(name) or [None]
                names = None if None in axes else ("time", *axes)  # copies stay copies
                write_array(group, leaf, tensors[name], dimensions=names)
                if f"{name}.n_ok" in tensors:
                    ok = present(tensors, name, slice(None))
                    write_array(group, f"{leaf}_ok", ok, dimensions=names and names[: ok.ndim])


def present(tensors: dict[str, np.ndarray], name: str, steps: np.ndarray | slice) -> np.ndarray:
    """Tell which values of a variable were read, by their NaN, or for bytes by the count of each step."""
    if tensors[name].dtype != np.uint8:
        return np.isfinite(tensors[name][steps])
    return tensors[f"{name}.n_ok"][steps] > 0


def present_in_copies(tensors: dict[str, np.ndarray], name: str, axis: int) -> np.ndarray:
    """Count the values of a variable that were read, by step and copy. Only steps with some missing are looked at."""
    x, n_ok = tensors[name], tensors.get(f"{name}.n_ok")
    copies = x.shape[axis]
    each = math.prod(x.shape[1:]) // copies
    found = np.full((len(x), copies), each)
    if n_ok is None:
        return found
    found[n_ok == 0] = 0
    partly, size = np.flatnonzero((n_ok > 0) & (n_ok < each * copies)), max(1, BLOCK // x.strides[0])
    for lo in range(0, len(partly), size):
        rows = partly[lo : lo + size]
        found[rows] = np.isfinite(np.moveaxis(x[rows], axis, 1)).reshape(len(rows), copies, -1).sum(2)
    return found


def valid_starts(ok: np.ndarray, n: int, lag: int, stride: int = 1) -> np.ndarray:
    """Return the start steps of n-tuples spaced by lag whose every step is valid."""
    m = len(ok) - (n - 1) * lag
    if m <= 0:
        return np.empty(0, np.int64)
    v = ok[:m].copy()
    for i in range(1, n):
        v &= ok[i * lag : i * lag + m]
    s = np.flatnonzero(v)
    return s[s % stride == 0]


class Batch(NamedTuple):
    """Windows `x[variable]` of shape (batch, n, ...), and `ok[variable]`, which tells the readings in them.

    Missing readings and padding are 0 in `x` and False in `ok`. Where nothing can be missing,
    `ok` is a read-only view of one True. `replica` indexes the list given to `Windows`,
    `start` is in base steps, and `copy` is the place along the axis `over`, 0 without one.
    """

    x: dict[str, np.ndarray]
    ok: dict[str, np.ndarray]
    replica: np.ndarray
    start: np.ndarray
    copy: np.ndarray


def take(tensor: np.ndarray, steps: np.ndarray, axis: int | None, copy: np.ndarray) -> np.ndarray:
    """Return the windows at `steps`, (batch, n), each of one `copy` along `axis`, or of the whole tensor."""
    if axis is None:
        return tensor[steps]
    return tensor[steps, *[slice(None)] * (axis - 1), copy[:, None]]  # NumPy puts what is indexed first


class Windows:
    """Map integers to windows of `n` steps, `lag` base steps apart, within a replica.

    A window is kept if, at each of its steps, a fraction `min_present` of its replica's
    channels was read: 1 keeps complete windows only, 0 keeps every window. With `pad`,
    replicas of different shapes are padded to the largest; padding counts as missing.
    `over` names an axis of independent copies, such as molecules that share a box and do
    not feel one another. A window is then one copy, without that axis. All that is said of
    channels holds for its own, and variables without the axis are the same for all.
    Set `prefetch` if the pack does not fit in memory: it requests all rows of a batch
    from the disk together, and slows down batches that are already in memory.
    """

    def __init__(
        self,
        pack: str | Path,
        replicas: Sequence[str],
        n: int,
        lag: int,
        *,
        stride: int | None = None,
        min_present: float = 1.0,
        pad: bool = False,
        over: str | None = None,
        prefetch: bool = False,
    ) -> None:
        """Index the windows of the given replicas."""
        spec = read_spec(pack)
        self.every, self.offset = spec["every"], spec["offset"]
        self.variables, self.n = spec["variables"], n
        stride = self.every if stride is None else stride
        if not replicas:
            raise ValueError("no replicas to take windows from")
        if not 0 <= min_present <= 1:
            raise ValueError(f"min_present must be a fraction, got {min_present}")
        if n < 1 or min(lag, stride) < 1 or lag % self.every or stride % self.every:
            raise ValueError(f"lag and stride must be positive multiples of {self.every}")
        self.lag, self.stride = lag // self.every, stride // self.every
        self.paths = [replica_path(pack, r) for r in replicas]
        self.prefetch = prefetch

        entries = [spec["replicas"][r] for r in replicas]
        self.dt, self.dt_unit = entries[0]["dt"], entries[0]["dt_unit"]
        for r, e in zip(replicas, entries, strict=True):
            same = np.isclose(e["dt"], self.dt, rtol=1e-3, atol=0)
            if e["dt_unit"] != self.dt_unit or not same:
                raise ValueError(
                    f"{r} has a step of {e['dt']} {e['dt_unit']}, {replicas[0]} of {self.dt} {self.dt_unit}"
                )
        found = [places_of(over, r, spec, m) for r, m in zip(replicas, self.maps, strict=True)]
        self.places, copies = [places for places, _ in found], [count for _, count in found]
        self.each = [  # the shape of one step of one copy
            {v: tuple(np.delete(m[v].shape, [0, places[v] or 0]).tolist()) for v in self.variables}
            for m, places in zip(self.maps, self.places, strict=True)
        ]
        shapes = {tuple(each.values()) for each in self.each}
        ranks = {tuple(map(len, s)) for s in shapes}
        if len(ranks) > 1 or (len(shapes) > 1 and not pad):
            raise ValueError(f"replicas differ in shape, pad them or make one Windows each: {shapes}")
        self.shapes = [tuple(map(max, *s)) if len(s) > 1 else s[0] for s in zip(*shapes)]
        self.padded = len(shapes) > 1
        self.tables, sizes, masked = [], [], False
        for tensors, places, each, count in zip(self.maps, self.places, self.each, copies, strict=True):
            steps, table = len(tensors[self.variables[0]]), None
            has_mask = any(f"{v}.n_ok" in tensors for v in self.variables)
            masked |= has_mask
            if has_mask and min_present > 0:
                width = {v: math.prod(shape) for v, shape in each.items()}
                present = sum(
                    present_in_copies(tensors, v, places[v]).T if places[v] else tensors.get(f"{v}.n_ok", w)
                    for v, w in width.items()
                )
                usable = np.broadcast_to(present >= min_present * sum(width.values()) - 1e-9, (count, steps))
                table = None if usable.all() else [valid_starts(ok, n, self.lag, self.stride) for ok in usable]
            room = steps - (n - 1) * self.lag
            sizes += [max(0, -(-room // self.stride))] * count if table is None else map(len, table)
            self.tables.append(table if table is None else np.concatenate(table))
        self.edges = np.cumsum([0, *sizes])  # of each copy of each replica
        self.first = np.cumsum([0, *copies])  # the place of each replica's first copy among them
        self.partial = self.padded or (masked and min_present < 1)
        if not self.edges[-1]:
            raise ValueError("no window fits")

    @cached_property
    def maps(self) -> list[dict[str, np.ndarray]]:
        """Open the replicas' files, once per process."""
        maps = [map_tensors(p) for p in self.paths]
        if self.prefetch:  # read only what is requested, nothing ahead of it
            for tensors in maps:
                for v in self.variables:
                    tensors[v].base.madvise(mmap.MADV_RANDOM)
        return maps

    def __getstate__(self) -> dict:
        """Leave the maps out: pickling them would copy their data to each worker."""
        return {k: v for k, v in self.__dict__.items() if k != "maps"}

    def __len__(self) -> int:
        """Return the number of windows."""
        return int(self.edges[-1])

    def __getitem__(self, index: Sequence[int] | np.ndarray) -> Batch:
        """Gather the windows at a one-dimensional array of indices."""
        index = np.asarray(index)
        if index.dtype.kind not in "iu" and index.size:
            raise IndexError(f"expected integers, got {index.dtype}: np.flatnonzero turns a mask into them")
        index = index.astype(np.int64)
        if index.ndim != 1 or (index < 0).any() or (index >= len(self)).any():
            raise IndexError(f"expected 1-D indices in [0, {len(self)})")
        place = np.searchsorted(self.edges, index, side="right") - 1
        replica = np.searchsorted(self.first, place, side="right") - 1
        local, copy, start = index - self.edges[place], place - self.first[replica], np.empty_like(index)
        x = {
            v: np.empty((len(index), self.n, *shape), self.maps[0][v].dtype)
            for v, shape in zip(self.variables, self.shapes, strict=True)
        }
        if self.padded:
            for a in x.values():
                a.fill(np.nan if a.dtype.kind == "f" else 0)
        told = {v: np.zeros(a.shape, bool) for v, a in x.items() if self.partial and a.dtype == np.uint8}
        plan = []
        for r in np.unique(replica):
            rows, table = np.flatnonzero(replica == r), self.tables[r]
            s = local[rows] * self.stride if table is None else table[index[rows] - self.edges[self.first[r]]]
            start[rows] = s
            plan.append((r, rows, s[:, None] + self.lag * np.arange(self.n)))
        if self.prefetch:
            for r, rows, t in plan:
                for v in self.variables:
                    request_rows(self.maps[r][v], t, copy[rows] if self.places[r][v] == 1 else None)
        for r, rows, t in plan:
            for v in self.variables:
                where = rows, slice(None), *map(slice, self.each[r][v])
                x[v][where] = take(self.maps[r][v], t, self.places[r][v], copy[rows])
                if v in told:  # what is missing is 0 already
                    known = f"{v}.n_ok" in self.maps[r]
                    here = present(self.maps[r], v, t) if known else np.ones(t.shape, bool)
                    told[v][where] = here.reshape(t.shape + (1,) * len(self.each[r][v]))
        ok = {v: np.broadcast_to(True, a.shape) for v, a in x.items()}
        if self.partial:
            ok = {v: told[v] if v in told else np.isfinite(a) for v, a in x.items()}
            x = {v: a if v in told else np.where(ok[v], a, a.dtype.type(0)) for v, a in x.items()}
        return Batch(x, ok, replica, self.offset + self.every * start, copy)
