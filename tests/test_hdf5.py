"""Check HDF5 imports on the three layouts in which MuJoCo runs are saved."""

from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np
import pytest

from malleate.hdf5 import hdf5_to_raw
from malleate.rawstore import new_replica

CLOCK = {"dt": 2, "dt_unit": "ms"}


def test_one_group_per_episode(tmp_path: Path) -> None:
    """Paths are relative, notes are added, and a longer series gets its own group."""
    rng = np.random.default_rng(0)
    states, actions = rng.normal(size=(51, 4)), rng.normal(size=(50, 2)).astype("f4")
    with h5py.File(tmp_path / "x.h5", "w") as f:
        episode = f.create_group("data/demo_7")
        episode["observations"], episode["actions"] = states, actions
        episode["actions"].attrs["units"] = "N m"
        episode["done"] = np.arange(50) == 49
    with (
        h5py.File(tmp_path / "x.h5") as f,
        new_replica(tmp_path / "raw", "demo_7", **CLOCK) as replica,
    ):
        demo = f["data/demo_7"]
        notes = {"state": {"fields": ["q1", "q2", "v1", "v2"], "reduce": "last"}}
        hdf5_to_raw(demo, replica, {"state": "observations"}, group="states", attributes=notes)
        steps = {"torque": "actions", "done": "done"}
        hdf5_to_raw(demo, replica, steps, group="steps", every=5, offset=10)
        with pytest.raises(ValueError, match="one length per group, got .*51.*50"):
            hdf5_to_raw(demo, replica, {"s": "observations", "a": "actions"}, group="x")
    np.testing.assert_array_equal(replica["states/state"][:], states)
    np.testing.assert_array_equal(replica["steps/torque"][:], actions)
    assert replica["steps/torque"].dtype == "f4" and replica["steps/done"][49]
    assert replica["steps/torque"].attrs["units"] == "N m"
    assert replica["states/state"].attrs["fields"] == ["q1", "q2", "v1", "v2"]
    assert replica["steps"].attrs.asdict() == {"every": 5, "offset": 10}


def test_episodes_joined_in_one_array(tmp_path: Path) -> None:
    """Rows are picked by episode, across the blocks in which they are read."""
    x = np.arange(3000, dtype="f8").reshape(1000, 3)
    ends = np.array([400, 401, 1000])
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["qpos"] = x
    with h5py.File(tmp_path / "x.h5") as f:
        for k, (lo, hi) in enumerate(pairwise([0, *ends])):
            with new_replica(tmp_path / "raw", f"{k}", **CLOCK) as replica:
                hdf5_to_raw(f, replica, {"q": "qpos"}, rows=slice(lo, hi))
            np.testing.assert_array_equal(replica["signals/q"][:], x[lo:hi])
        for rows in (slice(5, 5), slice(0, 10, 2), slice(2000, 3000)):
            with (
                pytest.raises(ValueError, match="is not a run of rows"),
                new_replica(tmp_path / "raw", "bad", **CLOCK) as replica,
            ):
                hdf5_to_raw(f, replica, {"q": "qpos"}, rows=rows)


def test_time_is_checked_as_a_simulator_counts_it(tmp_path: Path, monkeypatch) -> None:
    """A clock that adds its step 100,000 times drifts, and is still that clock."""
    monkeypatch.setattr("malleate.rawstore.BLOCK", 1000)
    time = np.concatenate([[0], np.cumsum(np.full(99_999, 0.002))])
    assert np.abs(time - 0.002 * np.arange(100_000)).max() > 2e-10
    kept = np.delete(np.arange(100_000), [3, 4, 700])
    slow = time * (1 + 3e-5)
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["time"], f["x"] = time, np.arange(100_000)
        f["holes/time"], f["holes/x"] = time[kept], kept
        f["slow"], f["single"] = slow, np.cumsum(np.full(100_000, 0.002, "f4"))
    with h5py.File(tmp_path / "x.h5") as f:
        with new_replica(tmp_path / "raw", "a", **CLOCK) as replica:
            hdf5_to_raw(f, replica, {"x": "x"}, time="time")
            hdf5_to_raw(f, replica, {"x": "x"}, time="time", rows=slice(10, 20), group="b")
            hdf5_to_raw(f["holes"], replica, {"x": "x"}, time="time", group="c")
        for bad in ("slow", "single"):
            with (
                pytest.raises(ValueError, match="is not a step|cannot be placed"),
                new_replica(tmp_path / "raw", "bad", **CLOCK) as other,
            ):
                hdf5_to_raw(f, other, {"x": "x"}, time=bad)
        with pytest.raises(ValueError, match="not both"):
            hdf5_to_raw(f, replica, {"x": "x"}, time="time", every=2)
    assert replica["b"].attrs.asdict() == {"every": 1, "offset": 10}
    assert "x_ok" not in replica["signals"]
    gone = np.flatnonzero(~replica["c/x_ok"][:])
    assert gone.tolist() == [3, 4, 700] and not replica["c/x"][:][gone].any()
    np.testing.assert_array_equal(replica["c/x"][:][kept], kept)


def test_what_was_never_written_is_not_zero(tmp_path: Path) -> None:
    """HDF5 invents values for missing parts; they raise unless they mark gaps."""
    x = np.ones((40, 2), "f4")
    x[5, 1] = np.nan
    with h5py.File(tmp_path / "part.h5", "w") as f:
        f["x"] = x
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["nan"], f["whole"] = x, np.nan_to_num(x)
        options = {"chunks": (10, 2), "dtype": "f4"}
        f.create_dataset("chunks", (40, 2), **options)[:25] = 1
        f.create_dataset("empty", (40, 2), "f4")
        f.create_dataset("marked", (40, 2), fillvalue=-9, **options)[:20] = 1
        parts = h5py.VirtualLayout((40, 2), "f4")
        parts[:] = h5py.VirtualSource("lost.h5", "x", (40, 2))
        f.create_virtual_dataset("virtual", parts)
    with h5py.File(tmp_path / "x.h5") as f:
        for name in ("chunks", "empty", "virtual", "marked"):
            with (
                pytest.raises(ValueError, match="never written, or are kept in other"),
                new_replica(tmp_path / "raw", name, **CLOCK) as replica,
            ):
                hdf5_to_raw(f, replica, {"x": name})
        with (
            pytest.raises(ValueError, match="1 readings are not finite, first at step 5"),
            new_replica(tmp_path / "raw", "nan", **CLOCK) as replica,
        ):
            hdf5_to_raw(f, replica, {"x": "nan"})
        for name, missing, gaps in (("nan", np.nan, 1), ("marked", -9, 40)):
            with new_replica(tmp_path / "raw", name, **CLOCK) as replica:
                hdf5_to_raw(f, replica, {"x": name}, missing=missing)
            ok = replica["signals/x_ok"][:]
            assert (~ok).sum() == gaps
            assert (np.isnan(replica["signals/x"][:]) == ~ok).all()


@pytest.mark.parametrize(
    ("count", "shape", "reason"), [(50, (50,), "one length"), (101, (101,), "one length"), (100, (100, 1), "one axis")]
)
def test_times_must_match_the_rows(tmp_path: Path, count: int, shape: tuple, reason: str) -> None:
    """Rows without a time, and times without a row, are no rows to drop."""
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["x"], f["t"] = np.ones(100), (np.arange(count) * 0.002).reshape(shape)
        with pytest.raises(ValueError, match=reason), new_replica(tmp_path / "raw", "a", **CLOCK) as replica:
            hdf5_to_raw(f, replica, {"x": "x"}, time="t")


def test_markers_are_compared_as_the_file_holds_them(tmp_path: Path) -> None:
    """-99.9 in FP64 marks FP32 readings; NaN fills what was not written; half a unit marks no integer."""
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["x"] = np.array([1, -99.9, 3], "f4")
        partly = f.create_dataset("y", (30,), "f4", chunks=(10,), fillvalue=np.nan)
        partly[:10] = 1
        f["n"] = np.arange(3)
        with new_replica(tmp_path / "raw", "a", **CLOCK) as replica:
            hdf5_to_raw(f, replica, {"x": "x"}, group="x", missing=np.float64(-99.9))
            hdf5_to_raw(f, replica, {"y": "y"}, group="y", missing=np.nan)
            with pytest.raises(ValueError, match="is no value of int64"):
                hdf5_to_raw(f, replica, {"n": "n"}, group="n", missing=0.5)
    np.testing.assert_array_equal(replica["x/x_ok"][:], [True, False, True])
    assert replica["y/y_ok"][:].sum() == 10


def test_a_run_killed_in_space_set_aside_is_suspected(tmp_path: Path) -> None:
    """HDF5 cannot tell unwritten rows of a contiguous array from zeros, so a warning is all there is."""
    with h5py.File(tmp_path / "x.h5", "w") as f:
        for name in ("q", "v"):
            f.create_dataset(name, (100, 2), "f8")[:40] = 1
        with (
            pytest.warns(UserWarning, match="killed while writing"),
            new_replica(tmp_path / "raw", "a", **CLOCK) as replica,
        ):
            hdf5_to_raw(f, replica, {"q": "q", "v": "v"})


def test_arrays_kept_in_another_file_are_refused(tmp_path: Path) -> None:
    """What an external file lacks reads as zeros."""
    np.ones(10).tofile(tmp_path / "x.raw")
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f.create_dataset("x", (100,), "f8", external=[(str(tmp_path / "x.raw"), 0, 800)])
        with pytest.raises(ValueError, match="kept in other files"), new_replica(tmp_path / "raw", "a", **CLOCK) as r:
            hdf5_to_raw(f, r, {"x": "x"})


def test_notes_in_bytes_are_text(tmp_path: Path) -> None:
    """h5py and MATLAB write strings of fixed length."""
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["x"] = np.ones(3)
        f["x"].attrs["units"] = np.bytes_("N m")
        with new_replica(tmp_path / "raw", "a", **CLOCK) as replica:
            hdf5_to_raw(f, replica, {"x": "x"})
    assert replica["signals/x"].attrs["units"] == "N m"


@pytest.mark.parametrize("missing", [np.nan, -999])
def test_a_marker_counts_where_the_dtype_can_hold_it(tmp_path: Path, missing: float) -> None:
    """NaN in a force says nothing about contacts and counts beside it."""
    truth = {
        "force": np.array([0.5, missing, 0.25], "f4"),
        "contact": [True, False, True],
        "n": np.arange(3, dtype="u1"),
    }
    with h5py.File(tmp_path / "x.h5", "w") as f:
        for name, x in truth.items():
            f[name] = x
        with new_replica(tmp_path / "raw", "a", **CLOCK) as replica:
            hdf5_to_raw(f, replica, {k: k for k in truth}, missing=missing)
    group = replica["signals"]
    assert sorted(group.array_keys()) == ["contact", "force", "force_ok", "n"]
    assert group["force_ok"][:].tolist() == truth["contact"] == group["contact"][:].tolist()
