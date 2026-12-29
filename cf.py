"""Convert xarray datasets to raw stores, and view raw stores as datasets.

xarray reads netCDF and Zarr, and other readers can fill a `Dataset` in memory, so this
is also the way in for formats without a converter. The CF conventions give the meaning:
units, calendar dates, packed values and gaps. Open files with `decode_cf=False`: values
then keep the dtype they were recorded in, and are decoded here.

To raw, a gap becomes NaN with `NAME_ok` false, packed values are unpacked, and rows
that the recorder left out become gaps. Left out, and listed in `skipped`: text and
dates that change in time, the bounds of the time axis, and variables on other axes.
"""

from collections.abc import Hashable

import numpy as np
import xarray as xr
import zarr

from rawstore import (
    PICOSECONDS,
    ArrayWriter,
    place_with_gaps,
    plain,
    rounding_of,
    write_series,
)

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
CONSUMED = {"_FillValue", "missing_value", "sha256", *PACKING}
EPOCH = "1970-01-01T00:00:00Z"


def times_of(dataset: xr.Dataset, time: str) -> tuple[np.ndarray, str, float, bool]:
    """Return the times, their unit, what they are rounded to, and if they are dates.

    Dates count in seconds since 1970 UTC, whatever the file counts from.
    """
    axis = dataset[time].variable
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
            f"{time} is not on the standard calendar: count from its start instead, "
            f"with a plain unit such as `days`"
        )
    seconds = (axis.values - np.datetime64(0, "s")) / np.timedelta64(1, "s")
    return seconds, "s", rounding, True


def start_of(dataset: xr.Dataset, time: str = "time") -> float:
    """Return the first time, for `t0`: dates in seconds since 1970 UTC."""
    return float(times_of(dataset, time)[0][0])


def readings(name: Hashable, x: xr.Variable) -> tuple[np.ndarray, np.ndarray]:
    """Return the values of a variable by the CF rules, and which are not missing."""
    for key in ("_FillValue", "missing_value"):
        if np.asarray(x.attrs.get(key, 0)).dtype.kind not in "iuf":
            raise ValueError(f"{name}: {key} is text, and would mark nothing")
    x = x.load()
    seen = xr.decode_cf(xr.Dataset({name: x}), decode_times=False)[name]
    ok = seen.notnull().values
    values = seen.values if any(k in x.attrs for k in PACKING) else x.values
    limits = x.attrs.get("valid_range", (None, None))
    for key, limit, wrong in (
        ("valid_min", limits[0], np.less),
        ("valid_max", limits[1], np.greater),
    ):
        limit = np.asarray(x.attrs.get(key, limit))
        if limit.dtype.kind in "iuf":
            packed = limit.dtype == x.dtype
            if out := int((ok & wrong(x.values if packed else values, limit)).sum()):
                raise ValueError(
                    f"{name}: {out} values beyond {key} {limit}. CF counts them as "
                    "missing: set them so, or delete the attribute"
                )
    return values, ok


def notes(x: xr.Variable) -> dict[str, object]:
    """Return the attributes to keep, with how packed values were stored."""
    kept = {k: v for k, v in x.attrs.items() if k not in CONSUMED}
    packed = {f"packed_{k.strip('_')}": x.attrs[k] for k in PACKING if k in x.attrs}
    return plain(kept | packed | ({"packed_dtype": x.dtype.str} if packed else {}))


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
    dataset = xr.decode_cf(
        dataset, mask_and_scale=False, decode_times=False, decode_coords=False
    )
    times, unit, rounding, dates = times_of(dataset, time)
    if dates and "t0" not in replica.attrs:
        raise ValueError(
            f"{replica.path}: {time} holds dates, so the replica needs `t0`. The first "
            f"is {times[0]:.17g} s since 1970: see `start_of`"
        )
    clock, rows = place_with_gaps(replica, times, unit, rounding)

    variables = {k: x for k, x in dataset.variables.items() if k != time}
    numeric = {k for k, x in variables.items() if x.dtype.kind in "fciub"}
    numeric -= {dataset[time].attrs.get("bounds")}
    series = {k for k in numeric if time in variables[k].dims}
    masks = {f"{k}_ok" for k in series} & {
        k for k in series if dataset[k].dtype == bool
    }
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
            mask = f"{name}_ok" if f"{name}_ok" in masks else None

            def read(lo: int, hi: int, x=x, name=name, mask=mask):
                """Return rows of the source, and which of their values are readings."""
                part = {time: slice(lo, hi)}
                values, ok = readings(name, x.isel(part))
                if mask is not None:
                    given = variables[mask].transpose(time, ...).isel(part).values
                    ok = ok & given.reshape(given.shape + (1,) * (ok.ndim - given.ndim))
                return values, ok

            write_series(out, name, read, rows, notes(x), ("time", *x.dims[1:]))
        elif time in x.dims or not set(x.dims) <= axes:
            skipped.append(name)
        elif name in numeric and x.ndim:
            values, ok = readings(name, x)
            values = values if ok.all() else np.where(ok, values, np.nan)
            values = values.astype(values.dtype.newbyteorder("="))
            writer = ArrayWriter(
                out, name, x.shape, values.dtype, notes(x), [*map(str, x.dims)]
            )
            writer.append(values)
            writer.close()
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
    node, clock = replica[group], replica.attrs
    view = xr.open_zarr(
        replica.store, group=node.path, consolidated=False, decode_cf=False, chunks=None
    )
    steps = np.arange(view.sizes["time"]) * node.attrs.get("every", 1)
    times = clock.get("t0", 0.0) + (steps + node.attrs.get("offset", 0)) * clock["dt"]
    units = UNITS[clock["dt_unit"]].split()[0]
    if "t0_since" in clock:
        units += f" since {clock['t0_since'].replace('T', ' ').removesuffix('Z')}"
    return view.assign_coords(time=("time", times, {"units": units}))
