"""Check datasets under CF conventions, on made-up ones and on a real buoy."""

import shutil
from pathlib import Path

import netCDF4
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


@pytest.mark.parametrize("key", ["missing_value", "_FillValue"])
def test_a_marker_is_compared_as_the_file_holds_it(tmp_path: Path, key: str) -> None:
    """-99.9 in FP64 marks the FP32 readings that were written from it."""
    x = np.array([1.5, -99.9, 2.5], "f4")
    replica = load(series(x, **{key: np.float64(-99.9)}), tmp_path / "raw")
    np.testing.assert_array_equal(replica["signals/x_ok"][:], [True, False, True])


def test_what_nobody_wrote_is_not_data(tmp_path: Path) -> None:
    """netCDF fills rows without a value by a number of its own, which files rarely declare."""
    with netCDF4.Dataset(tmp_path / "x.nc", "w") as f:
        f.createDimension("time", None)
        for name in ("time", "x"):
            f.createVariable(name, "f4", ("time",))
        f["time"].units = "hours since 2020-01-01"
        f["time"][:] = np.arange(4)
        f["x"][:2] = [1, 2]
    data = xr.open_dataset(tmp_path / "x.nc", decode_cf=False)
    with pytest.raises(ValueError, match="where nobody wrote"):
        load(data, tmp_path / "raw")
    data["x"].attrs["_FillValue"] = np.float32(9.969209968386869e36)
    np.testing.assert_array_equal(load(data, tmp_path / "raw")["signals/x_ok"][:], [True, True, False, False])


def test_a_packed_time_axis_is_unpacked(tmp_path: Path) -> None:
    """Steps of 10 s, counted in tens."""
    attrs = {"units": "s", "scale_factor": 10.0}
    with new_replica(tmp_path / "raw", "r", dt=10, dt_unit="s") as replica:
        xarray_to_raw(series(np.arange(4.0), np.arange(4), attrs), replica)
    assert replica["signals"].attrs["every"] == 1
    with new_replica(tmp_path / "raw", "wide", dt=60, dt_unit="s") as replica:  # 72,000 s do not fit into 16 bits
        xarray_to_raw(
            series(np.arange(4.0), np.arange(4, dtype="i2") * 400, {"units": "s", "scale_factor": np.int16(60)}),
            replica,
        )
    assert replica["signals"].attrs["every"] == 400
    with pytest.raises(ValueError, match="not a step"), new_replica(tmp_path / "raw", "q", dt=4, dt_unit="s") as bad:
        xarray_to_raw(series(np.arange(4.0), np.arange(4), attrs), bad)


def test_masks_are_matched_by_the_names_of_their_axes(tmp_path: Path) -> None:
    """A mask over heights hides heights, also where there are as many stations; one over sensors keeps its shape."""
    x, high = np.arange(36.0).reshape(4, 3, 3), np.array([True, True, False])
    data = xr.Dataset(
        {
            "x": (("time", "station", "height"), x),
            "x_ok": (("time", "height"), np.tile(high, (4, 1))),
            "y": (("time", "station", "height"), x),
            "y_ok": (("time", "station"), np.tile(high, (4, 1))),
        },
        coords={"time": ("time", np.arange(4), HOURS)},
    )
    group = load(data, tmp_path / "raw")["signals"]
    np.testing.assert_array_equal(np.isfinite(group["x"][:]), np.broadcast_to(high, (4, 3, 3)))
    assert group["x_ok"].shape == (4, 3, 3) and group["y_ok"].shape == (4, 3)
    np.testing.assert_array_equal(np.isfinite(group["y"][:]), np.broadcast_to(high[:, None], (4, 3, 3)))


@pytest.mark.parametrize("decoded", [False, True])
@pytest.mark.parametrize(
    ("x", "attrs", "fine"),
    [
        (np.array([100, 20000], "i2"), {"scale_factor": 0.1, "valid_range": np.array([0, 10000], "i4")}, False),
        (np.array([100, 9999], "i2"), {"scale_factor": 0.1, "valid_range": np.array([0, 10000], "i4")}, True),
        (np.array([100, 9999], "i2"), {"scale_factor": 0.1, "valid_range": np.array([0.0, 100.0])}, False),
        (np.array([100, 999], "i2"), {"scale_factor": 0.1, "valid_range": np.array([0.0, 100.0])}, True),
        (np.array([100, 999], "i2"), {"scale_factor": -0.1, "valid_min": np.int16(200)}, False),
        (np.array([5, -1], "i1"), {"_Unsigned": "true", "valid_min": np.int16(200)}, False),
        (np.array([-50, -1], "i1"), {"_Unsigned": "true", "valid_min": np.int8(-56)}, True),
        (np.array([5, -1], "i1"), {"_Unsigned": "true", "valid_min": np.int8(-56)}, False),
        (np.array([1.0, 2.0]), {"valid_range": "0 5"}, False),
        (np.array([1.5, 99.9], "f4"), {"valid_max": np.float64(99.9)}, True),
        (np.array([1.5, 99.90002], "f4"), {"valid_max": np.float64(99.9)}, False),
        (np.array([1, 3], "i2"), {"scale_factor": 0.1, "valid_max": np.array([0.3])}, True),
        (np.array([250, 7], "u1"), {"_Unsigned": "false", "valid_range": np.array([-6, 100], "i1")}, True),
        (np.array([250, 7], "u1"), {"_Unsigned": "false", "valid_min": np.uint8(251)}, False),
        (np.array([250, 7], "u1"), {"_Unsigned": "false", "valid_min": np.uint8(250)}, True),
        (np.array([1, 7]), {"valid_max": np.array([7])}, True),
    ],
)
def test_valid_limits_in_either_unit(tmp_path: Path, x, attrs: dict, fine: bool, decoded: bool) -> None:
    """Limits of packed data are packed, unless they are of the unpacked type."""
    data = series(x, **attrs)
    if decoded:
        data = xr.decode_cf(data, decode_times=False)
    if not fine:
        with pytest.raises(ValueError, match="beyond valid|is text"):
            load(data, tmp_path / "raw")
        return
    replica = load(data, tmp_path / "raw")
    packs = "scale_factor" in attrs or "_Unsigned" in attrs
    assert {k.removeprefix("packed_") for k in replica["signals/x"].attrs if "valid" in k} == {
        k for k in attrs if "valid" in k
    }
    assert all(k.startswith("packed_") == packs for k in replica["signals/x"].attrs if "valid" in k)
    again = xr.decode_cf(raw_to_xarray(replica, "signals"), decode_times=False)
    assert seals(load(again, tmp_path / "again")) == seals(replica)


def test_single_values_are_decoded_too(tmp_path: Path) -> None:
    """A packed height of 2 m is not 20, and a missing one is not -999."""
    data = series(np.arange(3.0))
    data["h"] = ((), np.int16(20), {"scale_factor": 0.1, "units": "m"})
    data["depth"] = ((), np.float32(-999), {"_FillValue": np.float32(-999)})
    notes = load(data, tmp_path / "raw")["signals"].attrs
    assert notes["h"] == pytest.approx(2) and notes["h_units"] == "m" and notes["depth"] is None


def test_dates_and_climatologies_are_no_signals(tmp_path: Path) -> None:
    """Dates that change in time, and the bounds of a climatology, are left out and listed."""
    data = series(np.arange(3.0), attrs=HOURS | {"climatology": "span"})
    data["seen"] = ("time", np.arange(3.0), {"units": "days since 2020-01-01"})
    data["span"] = (("time", "edge"), np.arange(6.0).reshape(3, 2))
    group = load(data, tmp_path / "raw")["signals"]
    assert [*group.array_keys()] == ["x"] and sorted(group.attrs["skipped"]) == ["seen", "span"]


@pytest.mark.parametrize(
    "x",
    [np.array([1, -999, 9.969209968386869e36], "f4"), np.array([1, 2**32 - 1], "u4"), np.array([1, 2**64 - 2], "u8")],
)
def test_netcdfs_own_fill_value_is_found_beside_another_marker(tmp_path: Path, x: np.ndarray) -> None:
    """A file may declare -999, and still hold rows that nobody wrote."""
    with pytest.raises(ValueError, match="where nobody wrote"):
        load(series(x, missing_value=x.dtype.type(99)), tmp_path / "raw")


@pytest.mark.parametrize(
    ("x", "attrs"),
    [
        (np.array([20, 0, 30], "i2"), {"valid_min": np.int16(10)}),
        (np.array([1.0, 500.0, 2.0]), {"valid_max": 100.0}),
        (np.array([1.0, 9.969209968386869e36, 2.0], "f4"), {}),
    ],
)
@pytest.mark.parametrize("dims", [("time",), ("time", "one")])
def test_what_a_mask_hides_need_not_be_valid(tmp_path: Path, x: np.ndarray, attrs: dict, dims: tuple) -> None:
    """A gap is stored as 0, beyond a limit perhaps, and comes back as a gap."""
    data = series(x.reshape(3, *[1] * (len(dims) - 1)), dims=dims, **attrs)
    data["x_ok"] = ("time", np.array([True, False, True]))
    replica = load(data, tmp_path / "raw")
    assert replica["signals/x_ok"][:].tolist() == [True, False, True]
    assert seals(load(raw_to_xarray(replica, "signals"), tmp_path / "again")) == seals(replica)


@pytest.mark.parametrize(
    ("x", "attrs", "values"),
    [
        (
            np.array([100, -999999999, 300], "i4"),
            {"_FillValue": np.int32(-999999999), "scale_factor": np.float32(0.01)},
            [1, 3],
        ),
        (
            np.array([100, -(2**31) + 1, 300], "i4"),
            {"_FillValue": np.int32(-(2**31) + 1), "scale_factor": np.float32(0.01)},
            [1, 3],
        ),
        (np.array([10, -1, 100], "i1"), {"missing_value": np.int8(-1), "_Unsigned": "true"}, [10, 100]),
        (np.array([10, -1, 100], "i1"), {"missing_value": np.uint8(255), "_Unsigned": "true"}, [10, 100]),
        (np.array([10.0, -99.9, 30]), {"missing_value": -99.9, "scale_factor": np.float32(0.5)}, [5, 15]),
        (np.array([10, -99.9, 30], "c8"), {"missing_value": -99.9}, [10, 30]),
        (
            np.array([100, 2**32 - 1_312_796_539, 300], "u4"),
            {"_FillValue": np.int32(-1_312_796_539), "_Unsigned": "false", "scale_factor": np.float32(0.01)},
            [1, 3],
        ),
    ],
)
def test_markers_count_before_anything_is_converted(tmp_path: Path, x: np.ndarray, attrs: dict, values: list) -> None:
    """xarray compares them after unpacking, where rounding or a change of sign hides them."""
    group = load(series(x, **attrs), tmp_path / "raw")["signals"]
    assert group["x_ok"][:].tolist() == [True, False, True]
    np.testing.assert_allclose(group["x"][:][[0, 2]], values, rtol=1e-6)


def test_a_marker_of_another_dtype_marks_nothing_else(tmp_path: Path) -> None:
    """-999 in 16 bits is 25 in 8 bits, which is a reading."""
    group = load(series(np.array([25, 7], "i1"), missing_value=np.int16(-999)), tmp_path / "raw")["signals"]
    assert group["x"][:].tolist() == [25, 7] and "x_ok" not in group
    group = load(series(np.array([-1, 7], "i1"), missing_value=np.uint8(255)), tmp_path / "raw2")["signals"]
    assert group["x"][:].tolist() == [-1, 7] and "x_ok" not in group  # the same bits, but nothing says `_Unsigned`


def test_packing_in_whole_numbers_and_capitals(tmp_path: Path) -> None:
    """A scale of 10 in 16 bits does not overflow them, and `True` is true."""
    group = load(series(np.array([10, 5000], "i2"), scale_factor=np.int16(10)), tmp_path / "raw")["signals"]
    assert group["x"][:].tolist() == [100, 50_000]
    group = load(series(np.array([10, -56], "i1"), _Unsigned="True"), tmp_path / "raw2")["signals"]
    assert group["x"][:].tolist() == [10, 200]


def test_a_view_misses_a_lost_mask(tmp_path: Path) -> None:
    """Without it, gaps in integers would read as 0."""
    data = series(np.array([3, 0, 5]))
    data["x_ok"] = ("time", np.array([True, False, True]))
    replica = load(data, tmp_path / "raw")
    del replica["signals/x_ok"]
    with pytest.raises(ValueError, match="x_ok is lost"):
        raw_to_xarray(replica, "signals")


def test_a_view_through_an_old_listing_misses_a_lost_mask(tmp_path: Path) -> None:
    """Consolidated metadata still name it."""
    data = series(np.array([3, 0, 5]))
    data["x_ok"] = ("time", np.array([True, False, True]))
    load(data, tmp_path / "raw")
    zarr.consolidate_metadata(tmp_path / "raw")
    shutil.rmtree(tmp_path / "raw/r/signals/x_ok")
    with pytest.raises(ValueError, match="x_ok is lost"):
        raw_to_xarray(zarr.open_group(tmp_path / "raw")["r"], "signals")


def test_an_attribute_may_be_called_dtype(tmp_path: Path) -> None:
    """Some files say `REAL` there, which is no dtype of NumPy."""
    replica = load(series(np.array([1, 2], "i2"), dtype="REAL", scale_factor=0.5), tmp_path / "raw")
    assert replica["signals/x"].attrs["dtype"] == "REAL" and replica["signals/x"].attrs["packed_dtype"] == "<i2"
    load(series(np.array([1.0, 2.0]), dtype="REAL"), tmp_path / "raw2")
    load(series(np.array([1, 2], "i2"), dtype="REAL", valid_max=np.int16(5)), tmp_path / "raw3")
