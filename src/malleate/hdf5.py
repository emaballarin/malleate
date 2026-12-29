"""Convert arrays in an HDF5 file to raw stores.

HDF5 holds arrays and names, and no rule for time, units or episodes. Whoever saved the
file knows them, and passes them here: which arrays, which rows, on what clock. There is
no way back, for lack of a layout to aim at. `cf.raw_to_xarray(...).to_netcdf(...)`
writes netCDF-4, which is HDF5 with the missing rules.
"""

import warnings
from collections.abc import Mapping

import h5py
import numpy as np
import zarr

from .rawstore import place_with_gaps
from .rawstore import plain
from .rawstore import rounding_of
from .rawstore import write_series

INTERNAL = {"CLASS", "NAME", "DIMENSION_LIST", "REFERENCE_LIST"}


def check_written(x: h5py.Dataset, marker: np.generic | None) -> None:
    """Refuse an array with parts that were never written: HDF5 reads them as zeros.

    It knows only of whole chunks, or a whole array if it has none. Rows that a killed run
    left out of space already set aside look like rows of zeros. Of a virtual array it
    knows nothing: a marker excuses what its files lack, by the word of the caller.
    """
    whole = x.id.get_space_status() == h5py.h5d.SPACE_STATUS_ALLOCATED
    told = marker is not None and np.array_equal(x.fillvalue, marker, equal_nan=x.dtype.kind == "f")
    if (x.is_virtual or x.external or not whole) and not told:
        raise ValueError(
            f"{x.name}: parts were never written, or are kept in other files, and read "
            f"as {x.fillvalue}. If that marks a gap, pass it as `missing`"
        )


def marker_of(x: h5py.Dataset, missing: float | None) -> np.generic | None:
    """Return the marker of a gap as the array holds it, or None if it cannot.

    -99.9 is another number in FP32, NaN is no integer, and true and false are both readings.
    """
    if missing is None or x.dtype.kind not in "iuf":
        return None
    with np.errstate(invalid="ignore", over="ignore"):
        marker = np.asarray(missing).astype(x.dtype)[()]
    held = marker == missing if x.dtype.kind in "iu" else np.isfinite(marker) == np.isfinite(missing)
    return marker if held else None


def hdf5_to_raw(
    source: h5py.Group,
    replica: zarr.Group,
    variables: Mapping[str, str],
    *,
    group: str = "signals",
    rows: slice = slice(None),
    every: int = 1,
    offset: int = 0,
    time: str | None = None,
    time_unit: str = "s",
    missing: float | None = None,
    attributes: Mapping[str, Mapping[str, object]] | None = None,
) -> zarr.Group:
    """Add arrays with time first to an open replica, on its clock.

    `variables` maps new names to paths below `source`, an open file or group. `rows`
    picks one episode where a file joins many. The clock is `every` and `offset`, or
    comes from the array of times at `time`, whose absent rows become gaps. `missing` is
    the value that marks a gap, in the arrays that can hold it: NaN does not mark
    integers, and nothing marks booleans. A NaN without it raises. Give units, `fields`
    and the like in `attributes`, by variable.
    """
    arrays = {name: source[path] for name, path in variables.items()}
    if time is not None and source[time].ndim != 1:
        raise ValueError(f"{time}: times have one axis, not shape {source[time].shape}")
    timed = arrays | ({"the times": source[time]} if time is not None else {})
    lengths = {name: x.shape[0] if x.ndim else 0 for name, x in timed.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"one length per group, got {lengths}: import them apart")
    start, stop, step = rows.indices(min(lengths.values()))
    if step != 1 or stop <= start:
        raise ValueError(f"{rows} is not a run of rows out of {lengths}")
    clock, places = {"every": every, "offset": offset}, np.arange(stop - start)
    if time is not None:
        if (every, offset) != (1, 0):
            raise ValueError("give `time`, or `every` and `offset`, not both")
        check_written(source[time], None)
        times = source[time][start:stop]
        clock, places = place_with_gaps(replica, times, time_unit, rounding_of(times))
    markers = {name: marker_of(x, missing) for name, x in arrays.items()}
    if missing is not None and all(m is None for m in markers.values()):
        found = ", ".join(sorted({str(x.dtype) for x in arrays.values()}))
        raise ValueError(f"{missing} is no value of {found}, and would mark nothing")
    for name, x in arrays.items():
        check_written(x, markers[name])
    if missing is None and all((x[stop - 1] == x.fillvalue).all() for x in arrays.values()):
        warnings.warn("every array ends in HDF5's fill value: was the run killed while writing?", stacklevel=2)
    out = replica.create_group(group, attributes=clock)
    for name, x in arrays.items():

        def read(lo: int, hi: int, x=x, marker=markers[name]) -> tuple[np.ndarray, np.ndarray | None]:
            """Return rows of the source, and which of their values are readings."""
            values = x[start + lo : start + hi]
            if marker is None:
                return values, None
            return values, ~(np.isnan(values) if np.isnan(marker) else values == marker)

        found = {k: v for k, v in x.attrs.items() if k not in INTERNAL}
        notes = plain(found | dict((attributes or {}).get(name, {})))
        write_series(out, name, read, places, notes)
    return out
