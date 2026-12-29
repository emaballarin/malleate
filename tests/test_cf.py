"""Check datasets under CF conventions, on made-up ones and on a real buoy."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr

from malleate.cf import raw_to_xarray
from malleate.cf import start_of
from malleate.cf import xarray_to_raw
from malleate.rawstore import arrays
from malleate.rawstore import new_replica
from malleate.rawstore import verify

BUOY = Path(__file__).parents[1] / "reference/buoy.nc"
HOURS = {"units": "hours since 2020-01-01"}


def series(x, time=None, attrs=HOURS, dims=("time",), **notes) -> xr.Dataset:
    """Return a dataset with one variable, hourly unless given other times."""
    time = np.arange(np.shape(x)[dims.index("time")]) if time is None else time
    return xr.Dataset({"x": (dims, x, notes)}, coords={"time": ("time", time, attrs)})


def load(data: xr.Dataset, raw: Path, dt: float = 3600, **options) -> zarr.Group:
    """Import a dataset into a store of its own."""
    clock = {"dt": dt, "dt_unit": "s", "t0": start_of(data)}
    with new_replica(raw, "r", **clock) as replica:
        xarray_to_raw(data, replica, **options)
    return replica


def seals(replica: zarr.Group) -> dict[str, str]:
    """Return the digest of every array by path."""
    return {a.path: a.attrs["sha256"] for a in arrays(replica)}


@pytest.mark.parametrize("decoded", [False, True])
def test_a_real_buoy(tmp_path: Path, decoded: bool) -> None:
    """Readings, gaps and times are those that xarray itself decodes."""
    replica = load(xr.open_dataset(BUOY, decode_cf=decoded), tmp_path / "raw", 600)
    assert replica["signals"].attrs["absent_rows"] == 42
    assert replica["signals"].attrs["station"] == "41001"
    kind = "f" if decoded else "i"
    assert replica["signals/wind_dir"].dtype.kind == kind
    truth = xr.open_dataset(BUOY)
    view = xr.decode_cf(raw_to_xarray(replica, "signals"))
    assert view.sizes["time"] == 4042 and len(truth.data_vars) == 13
    present = view.sel(time=truth.time)
    absent = view.drop_sel(time=truth.time)
    for name, x in truth.data_vars.items():
        ok = present[f"{name}_ok"].values
        np.testing.assert_array_equal(ok, x.notnull().values)
        np.testing.assert_array_equal(present[name].values[ok], x.values[ok])
        assert not absent[f"{name}_ok"].any()


def test_there_and_back(tmp_path: Path) -> None:
    """Raw, dataset and raw again, also through netCDF, keep every seal."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3)).astype("f4")
    x[7, 1] = np.nan
    data = series(x, dims=("time", "height"), units="K").assign(
        n=("time", rng.integers(0, 9, 50)), height=("height", [2.0, 10, 80])
    )
    first = load(data, tmp_path / "a")
    view = raw_to_xarray(first, "signals")
    assert seals(load(view, tmp_path / "b")) == seals(first)
    view.to_netcdf(tmp_path / "x.nc")
    again = xr.open_dataset(tmp_path / "x.nc", decode_cf=False)
    assert seals(load(again, tmp_path / "c")) == seals(first)
    assert again.x.attrs["units"] == "K" and verify(first) == {}
    relative = series(x[:, 0], attrs={"units": "ms"})
    with new_replica(tmp_path / "d", "r", dt=1, dt_unit="ms") as replica:
        xarray_to_raw(relative, replica)
    assert raw_to_xarray(replica, "signals").time.attrs["units"] == "milliseconds"


def test_packed_values_are_unpacked(tmp_path: Path) -> None:
    """Scale, offset and unsigned bytes follow the rules, and leave a note."""
    counts = np.array([0, 100, -999, 200], "i2")
    notes = {"scale_factor": 0.01, "add_offset": 273.15, "_FillValue": np.int16(-999)}
    data = series(counts, **notes).assign(u=("time", np.array([-1, 1, 2, 3], "i1"), {"_Unsigned": "true"}))
    replica = load(data, tmp_path / "raw")
    x, ok = replica["signals/x"], replica["signals/x_ok"][:]
    np.testing.assert_array_equal(ok, [True, True, False, True])
    np.testing.assert_allclose(x[:][ok], [273.15, 274.15, 275.15], rtol=1e-15)
    kept = {k: v for k, v in x.attrs.items() if k.startswith("packed")}
    assert kept == {
        "packed_scale_factor": 0.01,
        "packed_add_offset": 273.15,
        "packed_dtype": "<i2",
    }
    assert not {"scale_factor", "_FillValue"} & set(x.attrs)
    assert replica["signals/u"][:].tolist() == [255, 1, 2, 3]


def test_what_does_not_change_in_time(tmp_path: Path, monkeypatch) -> None:
    """Coordinates stay, time comes first, and the rest is noted or listed."""
    monkeypatch.setattr("malleate.rawstore.BLOCK", 100)
    x = np.arange(120.0).reshape(3, 40)
    data = series(x, dims=("station", "time")).assign(
        lat=("station", np.array([1.0, np.nan, 3])),
        station_name=(
            ("station", "length"),
            np.array([[*"ab"], [*"cd"], [*"ef"]], "S1"),
        ),
        crs=((), 0),
        time_bnds=(("time", "edge"), np.zeros((40, 2))),
        label=("time", ["a"] * 40),
        other=("elsewhere", np.arange(9)),
    )
    data.time.attrs["bounds"] = "time_bnds"
    data.attrs |= {"title": "mast", "limit": np.nan, "every": 7}
    group = load(data, tmp_path / "raw")["signals"]
    np.testing.assert_array_equal(group["x"][:], x.T)
    assert group["x"].metadata.dimension_names == ("time", "station")
    assert group["lat"].metadata.dimension_names == ("station",)
    assert sorted(group.array_keys()) == ["lat", "x"]
    assert group.attrs.asdict() == {
        "title": "mast",
        "limit": "nan",
        "station_name": ["ab", "cd", "ef"],
        "crs": 0,
        "skipped": ["time_bnds", "label", "other"],
        "every": 1,
        "offset": 0,
    }


@pytest.mark.parametrize("name", ["days since 1970-01-01", "days since 1850-01-01"])
def test_times_are_only_as_good_as_their_dtype(tmp_path: Path, name: str) -> None:
    """FP32 days hold hours, and not ten minutes."""
    start = (np.datetime64("2026-12-29") - np.datetime64(name[-10:])).astype(float)
    for dt, fits in ((3600, True), (600, False)):
        days = (start + np.arange(100) * dt / 86400).astype("f4")
        data = series(np.ones(100), days, {"units": name})
        if fits:
            data["time"] = data.time.astype("f4")
            replica = load(data, tmp_path / "raw", dt)
            assert replica["signals"].attrs.asdict() == {"every": 1, "offset": 0}
            assert replica.attrs["t0"] == 1798502400
        else:
            with pytest.raises(ValueError, match="cannot be placed on steps of 600 s"):
                load(data, tmp_path / "bad", dt)


NOLEAP = HOURS | {"calendar": "noleap"}
RAGGED = {"sample_dimension": "obs"}


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (series(np.ones(4), [0, 1, 1, 2]), "time 2 is 0 s after the last one"),
        (series(np.ones(4), [0, 1, 2.5, 3]), "time 2, .* is not a step"),
        (series(np.ones(4), [0, 1, 2, 90]), "4 rows for 91 steps of 3600 s"),
        (series(np.ones(4), attrs={}), "'' is not a unit of fixed length"),
        (series(np.ones(4), attrs={"units": "months since 2000-01-01"}), "'months'"),
        (series(np.ones(4), attrs=NOLEAP), "not on the standard calendar"),
        (series(np.ones(4)).assign(n=("s", [2, 2], RAGGED)), "several series in one"),
        (series(np.ones(4)).drop_vars("time"), "no time axis"),
        (series(np.ones(4)).drop_vars("x"), "nothing in the dataset depends on"),
        (series(np.arange(4.0), valid_max=2.0), "1 values beyond valid_max 2.0"),
        (
            series(np.arange(4, dtype="i2"), valid_range=np.array([1, 9], "i2")),
            "1 values beyond valid_min 1",
        ),
        (series(np.ones(4), missing_value="-999"), "missing_value is text"),
        (series(np.array([1, np.inf])), "1 readings are not finite, first at step 1"),
    ],
)
def test_what_has_no_clock_or_meaning_is_refused(tmp_path: Path, data: xr.Dataset, error: str) -> None:
    """Each breach raises by name, and leaves no replica."""
    clock = {"dt": 3600, "dt_unit": "s", "t0": 1577836800}
    with (
        pytest.raises(ValueError, match=error),
        new_replica(tmp_path / "raw", "r", **clock) as replica,
    ):
        xarray_to_raw(data, replica)
    assert not list((tmp_path / "raw").glob("r"))


def test_dates_need_a_start(tmp_path: Path) -> None:
    """Forgetting `t0` names it, and other axes can serve as time."""
    dates = np.datetime64("2023-01-01T00:00", "ns") + np.arange(5) * np.timedelta64(1, "h")
    data = xr.Dataset({"x": ("valid_time", np.ones(5))}, {"valid_time": dates})
    assert start_of(data, "valid_time") == 1672531200
    with (
        pytest.raises(ValueError, match="needs `t0`. The first is 1672531200 s"),
        new_replica(tmp_path / "raw", "r", dt=1, dt_unit="h") as replica,
    ):
        xarray_to_raw(data, replica, time="valid_time")
    clock = {"dt": 1, "dt_unit": "h", "t0": start_of(data, "valid_time") / 3600}
    with new_replica(tmp_path / "raw", "r", **clock) as replica:
        xarray_to_raw(data, replica, time="valid_time")
    view = xr.decode_cf(raw_to_xarray(replica, "signals"))
    np.testing.assert_array_equal(view.time.values, dates)


def test_view_keeps_the_clock(tmp_path: Path) -> None:
    """A slower series that starts late gets its own times back."""
    data = series(np.ones(4), time=[3, 5, 7, 9])
    with new_replica(tmp_path / "raw", "r", dt=1, dt_unit="h", t0=438288) as replica:
        group = xarray_to_raw(data, replica)
    assert group.attrs.asdict() == {"every": 2, "offset": 3}
    view = xr.decode_cf(raw_to_xarray(replica, "signals"))
    np.testing.assert_array_equal(view.time.values, xr.decode_cf(data).time.values)
