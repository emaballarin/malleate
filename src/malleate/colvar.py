"""Convert PLUMED COLVAR files to raw stores and back.

A COLVAR file is a text table. `#! FIELDS` names its columns and `#! SET` gives
constants, here the ends of periodic domains. Going to raw loses nothing but the layout
of the text. Coming from raw, numbers are written so that they read back exactly, and
readings that are missing become NAN.
"""

import gzip
import io
import math
import re
import warnings
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import IO

import numpy as np
import polars as pl
import zarr

from .rawstore import mask_of
from .rawstore import PICOSECONDS
from .rawstore import place_on_clock
from .rawstore import read_blocks
from .rawstore import write_array
from .rawstore import write_series
from .windowpack import check
from .windowpack import EXACT
from .windowpack import publish

BLOCK = 32 << 20  # bytes of values written at once


@dataclass(frozen=True)
class Colvar:
    """A COLVAR file: column names, FP64 values by row, and the header's constants.

    `gaps` tells where a NaN is written in capitals, as `raw_to_colvar` marks missing
    readings, and is None if none is. PLUMED writes its own results in small letters.
    """

    fields: tuple[str, ...]
    values: np.ndarray
    constants: dict[str, str]
    gaps: np.ndarray | None = None

    def __getitem__(self, field: str) -> np.ndarray:
        """Return one column."""
        return self.values[:, self.fields.index(field)]


def number(text: str) -> float:
    """Read a PLUMED number: a decimal, or a multiple of pi."""
    if match := re.fullmatch(r"([+-]?)([\d.]*)\*?(?:pi|PI)", text):
        return float(match[1] + (match[2] or "1")) * math.pi
    return float(text)


def directives(data: bytes) -> Iterator[tuple[int, list[str]]]:
    """Yield the start and the words of each line that opens with `#!`."""
    at = data.find(b"#!")
    while at >= 0:
        start = data.rfind(b"\n", 0, at) + 1
        end = data.find(b"\n", at)
        words = data[start:end].decode().split()
        if words[0] == "#!":
            yield start, words[1:]
        at = data.find(b"#!", end)


def read_segment(data: bytes) -> Colvar:
    """Read the lines from one `#! FIELDS` to the next."""
    fields, constants = (), {}
    for _, words in directives(data):
        if words[:1] == ["FIELDS"]:
            fields = tuple(words[1:])
        elif words[:1] == ["SET"] and len(words) == 3 and constants.setdefault(words[1], words[2]) != words[2]:
            raise ValueError(f"{words[1]} changes within the file")
    if fields[:1] != ("time",) or len(set(fields)) < len(fields):
        raise ValueError(f"expected `time` and distinct columns, got {fields}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "loadtxt: input contained no data")
        values = np.loadtxt(io.BytesIO(data), ndmin=2)
    if values.size and values.shape[1] != len(fields):
        raise ValueError(f"rows have {values.shape[1]} columns, not {len(fields)}")
    values = values.reshape(-1, len(fields))
    gaps = np.zeros(values.shape, bool)
    if np.isnan(values).any() and b"NAN" in data:  # read once more, with numbers in their place
        gaps = np.isnan(values) & ~np.isnan(np.loadtxt(io.BytesIO(data.replace(b"NAN", b"0")), ndmin=2))
    return Colvar(fields, values, constants, gaps)


def split_restarts(data: bytes, source: str | Path) -> bytes:
    """Drop the half line that a killed run left before the header of the run that went on.

    PLUMED appends to the file, so the header follows the last character written.
    """
    kept, start, at = [], 0, data.find(b"#! FIELDS")
    while at >= 0:
        line = data.rfind(b"\n", 0, at) + 1
        cut = data[line:at].strip()
        if cut and not cut.startswith(b"#"):
            warnings.warn(f"{source}: dropped a line that a killed run cut short", stacklevel=3)
            kept.append(data[start:line])
            start = at
        at = data.find(b"#! FIELDS", at + 1)
    return b"".join([*kept, data[start:]]) if kept else data


def read_colvar(source: str | Path) -> Colvar:
    """Read a COLVAR file, plain or gzipped, and join the pieces that restarts leave.

    A restarted run repeats the header, and the rows since its checkpoint. The later
    rows are kept, since they belong to the trajectory that went on. A line that was cut
    short, by the end of the file or by the header of a restart, is dropped.
    """
    data = Path(source).read_bytes()
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    whole = data.rfind(b"\n") + 1
    if data[whole:].strip():
        warnings.warn(f"{source}: dropped an unfinished last line", stacklevel=2)
    data = split_restarts(data[:whole], source)
    starts = [at for at, words in directives(data) if words[:1] == ["FIELDS"]]
    before = data[: starts[0]].splitlines() if starts else [b"no header"]
    if any(line.strip() and not line.strip().startswith(b"#") for line in before):
        raise ValueError(f"{source} does not start with `#! FIELDS`")
    pieces = [read_segment(data[a:b]) for a, b in pairwise([*starts, len(data)])]
    first, values, gaps = pieces[0], pieces[0].values, pieces[0].gaps
    for piece in pieces[1:]:
        if (piece.fields, piece.constants) != (first.fields, first.constants):
            raise ValueError(f"{source}: the header changes after a restart")
        if len(piece.values):
            earlier = values[:, 0] < piece.values[0, 0]
            values = np.concatenate([values[earlier], piece.values])
            gaps = np.concatenate([gaps[earlier], piece.gaps])
    return Colvar(first.fields, values, first.constants, gaps if gaps.any() else None)


def colvar_to_raw(
    source: str | Path,
    replica: zarr.Group,
    *,
    group: str = "colvar",
    variables: Mapping[str, str | Sequence[str]] | None = None,
    attributes: Mapping[str, Mapping[str, object]] | None = None,
    time_unit: str = "ps",
) -> zarr.Group:
    """Add a COLVAR file to an open replica, as FP64, on the replica's clock.

    Each column becomes a variable of shape (time,). `variables` chooses and names them:
    a list of columns becomes one variable of shape (time, columns). A periodic domain
    becomes `range`, with `reduce` set to `circular`. Units are not in the file: give
    them in `attributes`, by variable, and `time_unit` if the input changed it. `NAN` in
    capitals marks a gap; the `nan` of a diverged result stays as it is, unmasked.
    """
    table = read_colvar(source)
    # PLUMED prints times with 6 decimals
    clock = place_on_clock(replica, table["time"], time_unit, 5e-7)
    out = replica.create_group(group, attributes=clock)
    chosen = variables or {c: c for c in table.fields[1:]}
    for name, columns in chosen.items():
        fields = [columns] if isinstance(columns, str) else list(columns)
        ends = [
            [number(table.constants[f"{end}_{c}"]) for c in fields]
            for end in ("min", "max")
            if any(f"{end}_{c}" in table.constants for c in fields)
        ]
        notes = {"fields": fields}
        if ends:
            ends = [e[0] for e in ends] if isinstance(columns, str) else ends
            notes |= {"range": ends, "reduce": "circular"}
        x = np.stack([table[c] for c in fields], axis=1)
        x = x[:, 0] if isinstance(columns, str) else x
        notes |= dict((attributes or {}).get(name, {}))
        gaps = None if table.gaps is None else table.gaps[:, [table.fields.index(c) for c in fields]]
        if gaps is not None and gaps.any():
            ok = ~(gaps[:, 0] if isinstance(columns, str) else gaps)
            write_series(out, name, lambda lo, hi, x=x, ok=ok: (x[lo:hi], ok[lo:hi]), np.arange(len(x)), notes)
        else:
            write_array(out, name, x, **notes)
    return out


def column_names(name: str, array: zarr.Array) -> list[str]:
    """Name the columns of a variable: its `fields`, or its name and channel numbers."""
    names = array.attrs.get("fields")
    if names is None:
        leaf = name.rpartition("/")[2]
        channels = np.ndindex(array.shape[1:])
        names = [".".join([leaf, *map(str, channel)]) for channel in channels]
    if len(names) != math.prod(array.shape[1:]):
        raise ValueError(f"{name}: {len(names)} names for shape {array.shape}")
    return names


def raw_to_colvar(replica: zarr.Group, target: str | Path, variables: Sequence[str]) -> None:
    """Write variables that share a clock as one COLVAR file; refuse to overwrite."""
    if Path(target).exists():
        raise FileExistsError(f"{target} exists")
    parents = [replica[v.rpartition("/")[0]].attrs for v in variables]
    clocks = {(int(a.get("every", 1)), int(a.get("offset", 0))) for a in parents}
    lengths = {replica[v].shape[0] for v in variables}
    if len(clocks) != 1 or len(lengths) != 1:
        raise ValueError(f"{variables} do not share a clock: pack them on one first")
    ((every, offset),), (steps,) = clocks, lengths
    unit = PICOSECONDS[replica.attrs["dt_unit"]]
    dt, t0 = (replica.attrs.get(k, 0.0) * unit for k in ("dt", "t0"))

    header, names, readers = ["#! FIELDS time"], ["time"], []
    for v in variables:
        array, new = replica[v], column_names(v, replica[v])
        names += new
        if "range" in array.attrs:
            ends = [np.broadcast_to(np.asarray(e, "f8"), array.shape[1:]) for e in array.attrs["range"]]
            for c, lo, hi in zip(new, *(e.ravel().tolist() for e in ends), strict=True):
                for end, value in (("min", lo), ("max", hi)):
                    text = {math.pi: "pi", -math.pi: "-pi"}.get(value, repr(value))
                    header.append(f"#! SET {end}_{c} {text}")
        mask = mask_of(replica, v)
        readers.append((array, [] if mask is None else [mask]))
    header[0] = " ".join(["#! FIELDS", *names])
    if len(set(names)) < len(names) or any(re.search(r"[\s#]", n) for n in names):
        raise ValueError(f"column names must be distinct, without blanks or #: {names}")
    row = 8 * len(names)
    cuts = [*range(0, steps, max(1, BLOCK // row)), steps]

    def write(f: IO[bytes]) -> None:
        """Write the header, then the rows block by block."""
        f.write(("\n".join(header) + "\n").encode())
        streams = [[read_blocks(x, cuts) for x in (a, *m)] for a, m in readers]
        blocks = zip(*(zip(*s, strict=True) for s in streams), strict=True)
        for (lo, hi), block in zip(pairwise(cuts), blocks, strict=True):
            time = t0 + (offset + every * np.arange(lo, hi)) * dt
            columns = [np.round(time, 9)]
            for (array, _), (x, *parts) in zip(readers, block, strict=True):
                ok = check(x, parts, array, lo, EXACT if parts else 2**63)
                x = x.astype("u1") if x.dtype == bool else x  # PLUMED reads numbers only
                if ok is not None:
                    x = np.where(ok, x, x.dtype.type(np.nan) if x.dtype.kind == "f" else np.nan)
                columns += list(x.reshape(hi - lo, -1).T)
            frame = pl.DataFrame(dict(zip(names, columns, strict=True)))
            floats = pl.selectors.float()
            frame = frame.with_columns(floats.fill_nan(None))
            frame.write_csv(f, separator=" ", include_header=False, null_value="NAN")

    publish(Path(target), write)
