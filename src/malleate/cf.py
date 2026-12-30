"""Convert xarray datasets to raw stores, and view raw stores as datasets.

xarray reads netCDF and Zarr, and other readers can fill a `Dataset` in memory, so this
is also the way in for formats without a converter. The CF conventions give the meaning:
units, calendar dates, packed values and gaps. Open files with `decode_cf=False`: values
then keep the dtype they were recorded in, and are decoded here.

To raw, a gap becomes NaN with `NAME_ok` false, packed values are unpacked, and rows
that the recorder left out become gaps. Left out, and listed in `skipped`: text and
dates that change in time, the bounds of the time axis, and variables on other axes.
"""

from collections.abc import Callable
from collections.abc import Hashable

import numpy as np
import xarray as xr
import zarr

from .rawstore import ArrayWriter
from .rawstore import BLOCK
from .rawstore import mask_of
from .rawstore import open_raw
from .rawstore import PICOSECONDS
from .rawstore import place_with_gaps
from .rawstore import plain
from .rawstore import rounding_of
from .rawstore import write_series

UNITS = {
    "d": "days day d",
    "h": "hours hour hrs hr h",
    "min": "minutes minute mins min",
    "s": "seconds second secs sec s",
    "ms": "milliseconds millisecond msecs msec ms",
    "us": "microseconds microsecond us",
    "ns": "nanoseconds nanosecond ns",
    "ps": "ps",
    "fs": "fs",
}
WORDS = {word: unit for unit, words in UNITS.items() for word in words.split()}
PACKING = ("scale_factor", "add_offset", "_Unsigned")
MARKERS = ("_FillValue", "missing_value")
LIMITS = ("valid_range", "valid_min", "valid_max")
UNWRITTEN = {"f4": 9.969209968386869e36, "f8": 9.969209968386869e36, "i4": -(2**31) + 1, "i8": -(2**63) + 2}
UNWRITTEN |= {"u4": 2**32 - 1, "u8": 2**64 - 2}
CONSUMED = {"sha256", *MARKERS, *PACKING}
EPOCH = "1970-01-01T00:00:00Z"


def unpacked(x: xr.Variable) -> xr.Variable:
    """Let xarray unpack a variable, with a scale in FP64 where it is a whole number.

    5000 times 10 does not fit into 16 bits. `True` is as true as `true`.
    """
    x = x.copy(deep=False)
    if "_Unsigned" in x.attrs:
        x.attrs["_Unsigned"] = str(x.attrs["_Unsigned"]).lower()
    for key in ("scale_factor", "add_offset"):
        if np.asarray(x.attrs.get(key)).dtype.kind in "iu":
            x.attrs[key] = np.float64(np.asarray(x.attrs[key]).item())
    return xr.decode_cf(xr.Dataset({"x": x}), decode_times=False)["x"].variable


def times_of(dataset: xr.Dataset, time: str) -> tuple[np.ndarray, str, float, bool]:
    """Return the times, their unit, what they are rounded to, and if they are dates.

    Dates count in seconds since 1970 UTC, whatever the file counts from.
    """
    axis = dataset[time].variable
    if any(k in axis.attrs for k in PACKING):
        axis = unpacked(axis)
    rounding = rounding_of(axis.values)
    if axis.dtype.kind in "iuf":
        word, _, since = str(axis.attrs.get("units", "")).partition(" since ")
        if (unit := WORDS.get(word.strip().lower())) is None:
            raise ValueError(f"{time}: {word!r} is not a unit of fixed length")
        if not since:
            return axis.values.astype("f8"), unit, rounding, False
        rounding *= PICOSECONDS[unit] / PICOSECONDS["s"]
        axis = xr.decode_cf(xr.Dataset(coords={time: axis}))[time].variable
    if axis.dtype.kind != "M":
        raise ValueError(
            f"{time} is not on the standard calendar: count from its start instead, with a plain unit such as `days`"
        )
    seconds = (axis.values - np.datetime64(0, "s")) / np.timedelta64(1, "s")
    return seconds, "s", rounding, True


def start_of(dataset: xr.Dataset, time: str = "time") -> float:
    """Return the first time, for `t0`: dates in seconds since 1970 UTC."""
    return float(times_of(dataset, time)[0][0])


def held_as(marker: np.ndarray, dtype: np.dtype, *, signless: bool) -> np.ndarray:
    """Return markers of a gap as data of a dtype hold them, without those that it cannot hold.

    -99.9 in FP64 is no value of an FP32 array, but its rounding is. In data declared
    `_Unsigned`, a marker may have the other sign than the dtype that holds it.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        held = marker.astype(dtype)
    if dtype.kind in "fc":
        return held
    return held[(held == marker) | (signless and marker.dtype.kind in "iu" and marker.dtype.itemsize == dtype.itemsize)]


def readings(name: Hashable, x: xr.Variable, shown: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return the values of a variable by the CF rules, and which are not missing.

    What a mask that comes with it hides, where `shown` is false, need not be a valid value.
    """
    x, gaps = x.load().copy(deep=False), []
    for key in MARKERS:
        if key in x.attrs:
            marker = np.asarray(x.attrs[key]).reshape(-1)
            if marker.dtype.kind not in "iuf":
                raise ValueError(f"{name}: {key} is text, and would mark nothing")
            gaps += held_as(marker, x.dtype, signless="_Unsigned" in x.attrs).tolist()
    seen = unpacked(x)
    ok = seen.notnull().values & ~np.isin(x.values, np.array(gaps, x.dtype))  # which xarray unpacks first
    values = seen.values if any(k in x.attrs for k in PACKING) else x.values
    unwritten = UNWRITTEN.get(x.dtype.str[1:])
    seen = ok if shown is None else ok & shown
    if unwritten is not None and (seen & (x.values == x.dtype.type(unwritten))).any():
        raise ValueError(
            f"{name}: some values are {x.dtype.type(unwritten)}, which netCDF reads where nobody wrote. "
            "Set it as `_FillValue`, and they become gaps"
        )
    check_limits(name, x, values, seen)
    return values, ok


def check_limits(name: Hashable, x: xr.Variable, values: np.ndarray, ok: np.ndarray) -> None:
    """Refuse values beyond the valid limits of a variable.

    By CF, limits of packed data are in packed units, unless they are of the unpacked type.
    A dataset that xarray decoded keeps the packing in `encoding`. Rounding of the last
    place does not take a value beyond a limit.
    """
    packing, packed = {**x.encoding, **x.attrs}, values
    scale, shift = (float(np.asarray(packing.get(k, v)).item()) for k, v in (("scale_factor", 1), ("add_offset", 0)))
    sign = {"true": "u", "false": "i"}.get(str(packing.get("_Unsigned")).lower())
    if x.dtype.kind in "iu":
        packed = x.values.astype(f"{sign or x.dtype.kind}{x.dtype.itemsize}")
    elif (scale, shift) != (1, 0):
        packed = np.rint((values - shift) / scale)
    both = x.attrs.get("valid_range", (None, None))
    for key, limit, wrong in (("valid_min", both[0], np.less), ("valid_max", both[1], np.greater)):
        if (limit := x.attrs.get(key, limit)) is None:
            continue
        limit = np.asarray(limit).reshape(-1)[0]
        if limit.dtype.kind not in "iuf":
            raise ValueError(f"{name}: {key} is text, and would exclude nothing")
        within = values
        if limit.dtype.kind in "iu":
            within, bits = packed, 8 * np.dtype(x.encoding.get("dtype", x.dtype)).itemsize
            limit = int(limit)
            limit += 2**bits * ((sign == "u" and limit < 0) - (sign == "i" and limit >= 2 ** (bits - 1)))
        elif values.dtype.kind == "f":
            limit = np.nextafter(
                values.dtype.type(limit), values.dtype.type(np.inf if wrong is np.greater else -np.inf)
            )
        if out := int((ok & wrong(within, limit)).sum()):
            units = ", in packed units" if within is packed and packed is not values else ""
            raise ValueError(
                f"{name}: {out} values beyond {key} {limit}{units}. CF counts them as "
                "missing: set them so, or delete the attribute"
            )


def notes(x: xr.Variable) -> dict[str, object]:
    """Return the attributes to keep, with how packed values were stored, also if xarray unpacked them."""
    found = {**x.encoding, **x.attrs}
    packs = any(k in found for k in PACKING)
    moved = {k for k in (*PACKING, *LIMITS) if k in found} if packs else set()
    kept = {k: v for k, v in x.attrs.items() if k not in CONSUMED | moved}
    packed = {f"packed_{k.strip('_')}": found[k] for k in moved}
    dtype = x.dtype if any(k in x.attrs for k in PACKING) else np.dtype(x.encoding.get("dtype", x.dtype))
    return plain(kept | packed | ({"packed_dtype": dtype.str} if packed else {}))


def given_mask(
    name: Hashable, x: xr.Variable, mask: xr.Variable, time: str
) -> tuple[Callable[[dict], np.ndarray], Callable[[dict], np.ndarray] | None]:
    """Return how to read a mask that comes with its variable, spread over all axes and as it is.

    The second is None unless the mask tells all gaps. It then keeps its own axes, which
    may be fewer: those that `rawstore` allows.
    """
    if not set(mask.dims) <= set(x.dims):
        raise ValueError(f"{name}_ok has axes that {name} lacks: {mask.dims}, {x.dims}")
    mask = mask.transpose(time, ...)

    def wide(part: dict) -> np.ndarray:
        """Return rows of the mask, spread over all axes of its variable, by name."""
        return mask.isel(part).set_dims(x.isel(part).sizes).values

    if mask.dims != x.dims[: mask.ndim]:
        return wide, None
    size = max(1, BLOCK // max(1, x[{time: 0}].nbytes))
    for lo in range(0, x.sizes[time], size):
        part = {time: slice(lo, lo + size)}
        if not (readings(name, x.isel(part), wide(part))[1] | ~wide(part)).all():
            return wide, None
    return wide, lambda part: mask.isel(part).values


def xarray_to_raw(
    dataset: xr.Dataset,
    replica: zarr.Group,
    *,
    group: str = "signals",
    time: str = "time",
) -> zarr.Group:
    """Add every variable that depends on `time` to an open replica, on its clock.

    Select, rename and annotate in xarray first: a replica is what the dataset holds.
    Variables that do not change in time, such as heights, are kept if they share an
    axis with one that does. Text and single values become attributes.
    """
    if dataset.sizes.get(time, 0) == 0 or time not in dataset.variables:
        raise ValueError(f"no time axis: {time!r} must be a dimension with coordinates")
    for name, x in dataset.variables.items():
        if ragged := {"sample_dimension", "instance_dimension"} & set(x.attrs):
            raise ValueError(f"{name} has {ragged}: several series in one, split them")
    dataset = xr.decode_cf(dataset, mask_and_scale=False, decode_times=False, decode_coords=False)
    times, unit, rounding, dates = times_of(dataset, time)
    if dates and "t0" not in replica.attrs:
        raise ValueError(
            f"{replica.path}: {time} holds dates, so the replica needs `t0`. The first "
            f"is {times[0]:.17g} s since 1970: see `start_of`"
        )
    clock, rows = place_with_gaps(replica, times, unit, rounding)

    variables = {k: x for k, x in dataset.variables.items() if k != time}
    numeric = {k for k, x in variables.items() if x.dtype.kind in "fciub"}
    numeric -= {dataset[time].attrs.get(k) for k in ("bounds", "climatology")}
    numeric -= {k for k in numeric if time in variables[k].dims and " since " in str(variables[k].attrs.get("units"))}
    series = {k for k in numeric if time in variables[k].dims}
    masks = {f"{k}_ok" for k in series} & {k for k in series if dataset[k].dtype == bool}
    axes = {d for k in series for d in variables[k].dims}
    if not series:
        raise ValueError(f"nothing in the dataset depends on {time!r}")

    out = replica.create_group(group)
    constants, skipped = {}, []
    for name, x in variables.items():
        if name in masks:
            continue
        if name in series:
            x = x.transpose(time, ...)
            wide = narrow = None
            if f"{name}_ok" in masks:
                wide, narrow = given_mask(name, x, variables[f"{name}_ok"], time)

            def read(lo: int, hi: int, x=x, name=name, wide=wide, narrow=narrow):
                """Return rows of the source, and which of their values are readings."""
                part = {time: slice(lo, hi)}
                shown = None if wide is None else wide(part)
                values, ok = readings(name, x.isel(part), shown)
                if shown is not None:
                    ok = ok & shown if narrow is None else narrow(part)
                return values, ok

            write_series(out, name, read, rows, notes(x), ("time", *x.dims[1:]))
        elif time in x.dims or not set(x.dims) <= axes:
            skipped.append(name)
        elif name in numeric and x.ndim:
            values, ok = readings(name, x)
            values = values if ok.all() else np.where(ok, values, np.nan)
            values = values.astype(values.dtype.newbyteorder("="))
            writer = ArrayWriter(out, name, x.shape, values.dtype, notes(x), [*map(str, x.dims)])
            writer.append(values)
            writer.close()
        elif name in numeric:
            value, ok = readings(name, x)
            constants[name] = value if ok else None
            if "units" in x.attrs:
                constants[f"{name}_units"] = x.attrs["units"]
        else:
            text = x.dtype.kind in "SUO"
            constants[name] = np.asarray(x.values.astype(str) if text else x.values)
    absent = int(rows[-1]) + 1 - len(rows)
    found = {"skipped": skipped, "absent_rows": absent}
    found = {k: v for k, v in found.items() if v}
    out.update_attributes(plain(dataset.attrs | constants | found) | clock)
    if dates:
        replica.update_attributes({"t0_since": EPOCH})
    return out


def raw_to_xarray(replica: zarr.Group, group: str) -> xr.Dataset:
    """Open a group of a replica as a dataset with a time axis, read on demand.

    Values are as stored, with their masks, and are not compared with their seals: use
    `rawstore.verify` for that. `to_netcdf` and the like work from here.
    """
    replica = open_raw(replica)
    node, clock = replica[group], replica.attrs
    for name in node.array_keys():
        mask_of(replica, f"{group}/{name}")  # raises if it is lost
    view = xr.open_zarr(replica.store, group=node.path, consolidated=False, decode_cf=False, chunks=None)
    steps = np.arange(view.sizes["time"]) * node.attrs.get("every", 1)
    times = clock.get("t0", 0.0) + (steps + node.attrs.get("offset", 0)) * clock["dt"]
    units = UNITS[clock["dt_unit"]].split()[0]
    if "t0_since" in clock:
        units += f" since {clock['t0_since'].replace('T', ' ').removesuffix('Z')}"
    return view.assign_coords(time=("time", times, {"units": units}))
