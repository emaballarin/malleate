"""Check that raw arrays are written whole, and that every kind of damage is seen."""

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr
from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper
from fsspec.implementations.local import LocalFileSystem
from zarr.core.sync import sync
from zarr.storage import FsspecStore

from malleate.__main__ import main
from malleate.rawstore import archive
from malleate.rawstore import ArrayWriter
from malleate.rawstore import new_replica
from malleate.rawstore import open_raw
from malleate.rawstore import place_on_clock
from malleate.rawstore import place_with_gaps
from malleate.rawstore import seal
from malleate.rawstore import verify
from malleate.rawstore import write_array
from malleate.rawstore import write_series
from malleate.windowpack import build_pack

DTYPES = ("f2", "f4", "f8", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "?")


def sample(dtype: str, shape: tuple[int, ...] = (300, 7)) -> np.ndarray:
    """Return values of a dtype, with NaN among floats."""
    x = np.random.default_rng(0).integers(0, 2 if dtype == "?" else 100, shape)
    x = x.astype(dtype)
    if x.dtype.kind == "f":
        x[5:9] = np.nan
    return x


@pytest.mark.parametrize("dtype", DTYPES)
def test_round_trip_and_damage(tmp_path: Path, dtype: str) -> None:
    """Every dtype reads back exactly; a flipped bit or a lost file is reported."""
    x = sample(dtype)
    root = zarr.open_group(tmp_path / "raw", mode="w")
    np.testing.assert_array_equal(write_array(root, "x", x, units="m")[:], x)
    assert root["x"].attrs["units"] == "m" and verify(root) == {}
    (file,) = (f for f in (tmp_path / "raw/x/c").rglob("*") if f.is_file())
    data = bytearray(file.read_bytes())
    data[len(data) // 2] ^= 8
    file.write_bytes(data)
    assert list(verify(root)) == ["x"]
    file.unlink()
    assert "ChunkNotFoundError" in verify(root)["x"]


def test_blocks_of_any_length_give_the_same_array(tmp_path: Path, monkeypatch) -> None:
    """Shards and digest do not depend on how the data arrives."""
    monkeypatch.setattr("malleate.rawstore.CHUNK", 200)
    monkeypatch.setattr("malleate.rawstore.SHARD", 800)
    x, seals = sample("f4"), set()
    root = zarr.open_group(tmp_path / "raw", mode="w")
    for i, sizes in enumerate(([300], [1] * 300, [7, 100, 0, 193])):
        writer = ArrayWriter(root, f"x{i}", x.shape, x.dtype)
        for block in np.split(x, np.cumsum(sizes)[:-1]):
            writer.append(block)
        array = writer.close()
        assert (array.chunks, array.shards) == ((7, 7), (28, 7))
        np.testing.assert_array_equal(array[:], x)
        seals.add(array.attrs["sha256"])
    foreign = root.create_array("foreign", data=x, chunks=(50, 7))
    seal(foreign)
    assert seals == {root["foreign"].attrs["sha256"]}


def test_seal_can_be_recomputed_without_this_module(tmp_path: Path) -> None:
    """The digest covers the dtype, the shape and the little-endian contents."""
    root = zarr.open_group(tmp_path / "raw", mode="w")
    x = np.arange(6, dtype=">f4").reshape(3, 2)
    text = b'["<f4", [3, 2]]' + x.astype("<f4").tobytes()
    seal = write_array(root, "x", x.astype("<f4")).attrs["sha256"]
    assert seal == hashlib.sha256(text).hexdigest()


def test_wrong_lengths_and_types_are_refused(tmp_path: Path) -> None:
    """A short, long or differently typed array is never sealed."""
    root = zarr.open_group(tmp_path / "raw", mode="w")
    writer = ArrayWriter(root, "x", (5, 2), "f4")
    with pytest.raises(ValueError, match="expected float32"):
        writer.append(np.ones((1, 2)))
    writer.append(np.ones((3, 2), "f4"))
    with pytest.raises(ValueError, match="3 of 5 rows"):
        writer.close()
    with pytest.raises(ValueError, match="more than 5 rows"):
        writer.append(np.ones((3, 2), "f4"))
    assert "sha256" not in root["x"].attrs


def test_replica_is_all_or_nothing(tmp_path: Path) -> None:
    """An error removes the replica; one left by a kill is replaced only on purpose."""
    raw, clock = tmp_path / "raw", {"dt": 1, "dt_unit": "ms"}
    with pytest.raises(RuntimeError), new_replica(raw, "a", **clock) as replica:
        write_array(replica, "x", np.ones(3))
        raise RuntimeError
    with pytest.raises(ValueError, match="sealed"), new_replica(raw, "a", **clock) as r:
        r.create_array("x", data=np.ones(3))
    assert "a" not in zarr.open_group(raw)
    zarr.open_group(raw).create_group("a", attributes={"complete": False})
    with pytest.raises(FileExistsError, match="unfinished"):
        new_replica(raw, "a", **clock).__enter__()
    with new_replica(raw, "a", **clock, replace_unfinished=True, robot="r1") as replica:
        write_array(replica, "x", np.ones(3))
    attributes = {"dt": 1.0, "dt_unit": "ms", "complete": True, "robot": "r1", "arrays": ["x"]}
    assert dict(zarr.open_group(raw)["a"].attrs) == attributes
    with pytest.raises(FileExistsError, match="already"):
        new_replica(raw, "a", **clock, replace_unfinished=True).__enter__()
    for dt, unit in ((0, "ms"), (np.nan, "ms"), (1, "")):
        with pytest.raises(ValueError, match="dt must be"):
            new_replica(raw, "b", dt=dt, dt_unit=unit).__enter__()


def test_times_find_their_steps(tmp_path: Path) -> None:
    """Times give `every` and `offset` in steps of a replica, whatever its unit."""
    clock = {"dt": 0.5, "dt_unit": "ns", "t0": 2}
    with new_replica(tmp_path / "raw", "a", **clock) as replica:
        write_array(replica, "x", np.ones(3))
    times = 1000 * (2 + 0.5 * (6 + 4 * np.arange(5)))
    assert place_on_clock(replica, times, "ps", 1e-3) == {"every": 4, "offset": 6}
    nudged = times + 0.9 * np.array([1, -1, 1, 1, -1])
    assert place_on_clock(replica, nudged, "ps", 1) == {"every": 4, "offset": 6}
    for bad, resolution, error in (
        (times, 126, "cannot be placed"),
        (nudged, 0.5, "is not a step"),
        (times - 4000, 1e-3, "is not a step"),
        (times[::-1], 1e-3, "after the last"),
        (np.delete(times, 2), 1e-3, "time 2 is 4 ns after"),
        (times[:1], 1e-3, "at least two"),
    ):
        with pytest.raises(ValueError, match=error):
            place_on_clock(replica, bad, "ps", resolution)


def test_a_drifting_recorder_is_refused(tmp_path: Path) -> None:
    """A rate 30 ppm off the declared one is noticed, not stretched to fit."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ms") as replica:
        write_array(replica, "x", np.ones(3))
    times = np.round(np.arange(1000) * (1 + 30e-6), 3)
    with pytest.raises(ValueError, match="time 50, 50.002 ms .* is not a step"):
        place_on_clock(replica, times, "ms", 1e-3)


def test_absolute_times_are_checked_as_closely(tmp_path: Path) -> None:
    """Seconds since 1970 do not hide a late sample behind their own size."""
    start = 1.767e9
    clock = {"dt": 1, "dt_unit": "ms", "t0": start * 1e3}
    with new_replica(tmp_path / "raw", "a", **clock) as replica:
        write_array(replica, "x", np.ones(3))
    times = start + 1e-3 * np.arange(100_000)
    assert place_on_clock(replica, times, "s", 1e-6) == {"every": 1, "offset": 0}
    times[70_000] += 5e-6
    with pytest.raises(ValueError, match="time 70000, .* is not a step"):
        place_on_clock(replica, times, "s", 1e-6)


@pytest.mark.parametrize("dtype", ["f4", "i2", "?", ">f8"])
@pytest.mark.parametrize("size", [1, 7, 10_000])
def test_series_with_gaps(tmp_path: Path, monkeypatch, dtype: str, size: int) -> None:
    """Lost readings and absent rows become gaps, whatever the block they fall in."""
    monkeypatch.setattr("malleate.rawstore.BLOCK", size * 3 * np.dtype(dtype).itemsize)
    rng = np.random.default_rng(size)
    x = rng.integers(0, 2, (200, 3)).astype(dtype)
    read_ok = rng.random(x.shape) > 0.1
    read_ok[:40] = True  # the mask starts late, and must cover what came before
    rows = np.flatnonzero(rng.random(200) > 0.2)
    rows = np.unique([0, *range(30), *rows, 199])
    present = np.zeros(200, bool)
    present[rows] = True

    def read(lo: int, hi: int):
        """Return source rows, which hold only what was recorded."""
        return x[rows[lo:hi]], read_ok[rows[lo:hi]]

    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ms") as replica:
        group = replica.create_group("g")
        write_series(group, "x", read, rows, attributes={"units": "V", "name": "y"})
        write_series(group, "y", lambda lo, hi: (x[lo:hi], None), np.arange(200))
    ok = read_ok & present[:, None]
    np.testing.assert_array_equal(group["x_ok"][:], ok)
    np.testing.assert_array_equal(group["x"][:][ok], x[ok])
    gaps = group["x"][:][~ok]
    assert np.isnan(gaps).all() if group["x"].dtype.kind == "f" else not gaps.any()
    assert group["x"].attrs["name"] == "y" and "y_ok" not in group
    names = [group[k].metadata.dimension_names for k in ("x", "x_ok", "y")]
    assert names == [("time", "x_1"), ("time", "x_1"), ("time", "y_1")]


def test_absent_rows_are_placed(tmp_path: Path) -> None:
    """Rows keep their steps, also on a slower clock; too few of them raise."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s", t0=50) as replica:
        write_array(replica, "x", np.ones(3))
    kept = np.array([0, 1, 2, 5, 6, 9])
    stamps = 50 + 20 + 10 * kept + np.array([0, 9e-3, -9e-3, 0, 0, 0])
    clock, rows = place_with_gaps(replica, stamps, "s", 0.0)
    assert clock == {"every": 10, "offset": 20} and rows.tolist() == kept.tolist()
    clock, rows = place_with_gaps(replica, 50 + kept / 60, "min", 1e-9)
    for bad, error in (
        (stamps + 0.02, "time 0, 20.02 s after t0, is not a step"),
        (np.append(stamps, 1070), "7 rows for 101 steps of 10 s"),
        (np.append(stamps, np.nan), "all finite"),
    ):
        with pytest.raises(ValueError, match=error):
            place_with_gaps(replica, bad, "s", 0.0)


def test_axes_of_a_group_must_agree(tmp_path: Path) -> None:
    """Series of different lengths need a group each; other axes need names."""
    clock = {"dt": 1, "dt_unit": "ms"}
    with (
        pytest.raises(ValueError, match="g/y: time has 6 steps, and 5 elsewhere"),
        new_replica(tmp_path / "raw", "a", **clock) as replica,
    ):
        group = replica.create_group("g")
        write_array(group, "x", np.ones(5))
        write_array(group, "y", np.ones(6))
    with new_replica(tmp_path / "raw", "a", **clock) as replica:
        write_array(replica.create_group("g"), "x", np.ones((5, 2)))
        write_array(replica["g"], "mass", np.ones(9), dimensions=["atom"])
        write_array(replica.create_group("h"), "x", np.ones(6))


def test_an_archive_stands_in_for_its_store(tmp_path: Path) -> None:
    """One file gives the same pack as the folder, and cannot be added to."""
    for name in "ab":
        with new_replica(tmp_path / "raw", name, dt=1, dt_unit="s") as replica:
            write_array(replica.create_group("g"), "x", sample("f4")[20:])
    file = archive(tmp_path / "raw", tmp_path / "raw.zip")
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == ["raw.zip"]
    packs = [build_pack(raw, tmp_path / f"p{i}", ["g/x"]) for i, raw in enumerate((tmp_path / "raw", str(file)))]
    assert packs[0].name == packs[1].name
    with (
        pytest.raises(ValueError, match="cannot be added to"),
        new_replica(file, "c", dt=1, dt_unit="s"),
    ):
        pass


@pytest.mark.parametrize("harm", ["damage", "unfinished"])
def test_a_store_in_a_bad_state_is_not_archived(tmp_path: Path, harm: str) -> None:
    """An archive holds finished, undamaged replicas or does not exist."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", sample("i4"))
    if harm == "unfinished":
        replica.update_attributes({"complete": False})
    else:
        (chunk,) = (f for f in (tmp_path / "raw/a/g/x/c").rglob("*") if f.is_file())
        chunk.unlink()
    with pytest.raises(ValueError, match="'a': 'unfinished'" if harm == "unfinished" else "ChunkNotFound"):
        archive(tmp_path / "raw", tmp_path / "raw.zip")
    assert [p.name for p in tmp_path.iterdir()] == ["raw"]


def test_the_command_line_reports_damage(tmp_path: Path, monkeypatch, capsys) -> None:
    """`verify` tells a store from a pack, and its exit status says if either is damaged."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", sample("f4")[20:])
    pack = build_pack(tmp_path / "raw", tmp_path / "packs", ["g/x"])

    def run(*words: object) -> int:
        """Run one command."""
        monkeypatch.setattr("sys.argv", ["malleate", *map(str, words)])
        return main()

    assert [run("verify", path) for path in (tmp_path / "raw", pack)] == [0, 0]
    assert run("show", tmp_path / "raw") == 0 and "g/x  float32 (280, 7)" in capsys.readouterr().out
    (chunk,) = (f for f in (tmp_path / "raw/a/g/x/c").rglob("*") if f.is_file())
    chunk.unlink()
    (file,) = (tmp_path / "packs/files").glob("*.safetensors")
    data = bytearray(file.read_bytes())
    data[-1] ^= 1
    file.write_bytes(data)
    assert [run("verify", path) for path in (tmp_path / "raw", pack)] == [1, 1]
    assert "a/g/x" in capsys.readouterr().out


def test_what_is_gone_is_reported(tmp_path: Path) -> None:
    """A lost array, a killed replica and a lost folder entry are damage, not silence."""
    for name in "abc":
        with new_replica(tmp_path / "raw", name, dt=1, dt_unit="s") as replica:
            group = replica.create_group("g")
            write_array(group, "n", np.array([3, 0, 5]))
            write_array(group, "n_ok", np.array([True, False, True]))
    root = zarr.open_group(tmp_path / "raw")
    assert verify(root) == {}
    shutil.rmtree(tmp_path / "raw/a/g/n_ok")
    root["b"].update_attributes({"complete": False})
    (tmp_path / "raw/c/zarr.json").unlink()
    found = verify(root)
    assert found.pop("a/g/n_ok") == "missing" and found.pop("b") == "unfinished"
    assert len(found) == 1 and "c" in str(found)


def test_leftovers_of_a_killed_deletion_do_not_come_back(tmp_path: Path) -> None:
    """Arrays under a name without a replica block it, and are cleared on purpose only."""
    raw, clock = tmp_path / "raw", {"dt": 1, "dt_unit": "s"}
    with new_replica(raw, "a", **clock) as replica:
        write_array(replica, "x", np.arange(4.0))
        write_array(replica, "x_ok", np.array([True, False, True, True]))
    shutil.rmtree(raw / "a/x")
    (raw / "a/zarr.json").unlink()
    with pytest.raises(FileExistsError, match="has files but is no replica"):
        new_replica(raw, "a", **clock).__enter__()
    with new_replica(raw, "a", **clock, replace_unfinished=True) as replica:
        write_array(replica, "x", np.arange(4.0) + 10)
    assert [*zarr.open_group(raw)["a"].array_keys()] == ["x"]


@pytest.mark.parametrize("shards", [None, (40,)])
def test_chunks_that_may_be_lost_are_not_sealed(tmp_path: Path, shards) -> None:
    """Zarr leaves out what it was never given, also inside a shard, and reads it as zeros."""
    root = zarr.open_group(tmp_path / "raw", mode="w")
    array = root.create_array("x", shape=(40,), chunks=(10,), shards=shards, dtype="f4", fill_value=0)
    array[:20] = np.arange(1, 21)
    with pytest.raises(ValueError, match="may be lost: use write_array"):
        seal(root)
    array[:] = np.arange(1, 41)
    seal(root)
    assert verify(root) == {}


def test_recorded_byte_order_does_not_matter(tmp_path: Path) -> None:
    """Numbers from a big-endian file are the same numbers."""
    root = zarr.open_group(tmp_path / "raw", mode="w")
    x = sample("f4")
    seals = {write_array(root, f"x{k}", v).attrs["sha256"] for k, v in enumerate((x, x.astype(">f4")))}
    assert len(seals) == 1


def test_a_mask_keeps_its_own_axes(tmp_path: Path) -> None:
    """A sensor that fails, fails on all its axes: its mask needs one value, also between absent rows."""
    x, ok = np.arange(24.0).reshape(4, 2, 3), np.array([[1, 1], [1, 0], [1, 1], [0, 1]], bool)
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_series(replica.create_group("g"), "x", lambda a, b: (x[a:b], ok[a:b]), np.array([0, 1, 3, 4]))
    want = np.zeros((5, 2), bool)
    want[[0, 1, 3, 4]] = ok
    np.testing.assert_array_equal(replica["g/x_ok"][:], want)
    np.testing.assert_array_equal(np.isfinite(replica["g/x"][:]), np.repeat(want[..., None], 3, 2))


def test_units_of_time_are_known_ones(tmp_path: Path) -> None:
    """A clock in frames has no place on one in seconds."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="frames") as replica:
        write_array(replica, "x", np.ones(2))
        with pytest.raises(ValueError, match="is not a unit of time"):
            place_on_clock(replica, np.arange(3.0), "s", 0)


def test_consolidated_metadata_hides_nothing(tmp_path: Path) -> None:
    """A replica written after someone consolidated the store is seen, and not replaced for unfinished."""
    clock = {"dt": 1, "dt_unit": "s"}
    for name in "ab":
        with new_replica(tmp_path / "raw", name, **clock) as replica:
            write_array(replica.create_group("g"), "x", np.ones(3))
        if name == "a":
            zarr.consolidate_metadata(tmp_path / "raw")
    for raw in (tmp_path / "raw", zarr.open_group(tmp_path / "raw", mode="a")):
        with pytest.raises(FileExistsError, match="already"):
            new_replica(raw, "b", **clock, replace_unfinished=True).__enter__()
        assert sorted(open_raw(raw).group_keys()) == ["a", "b"]


def test_an_archive_follows_links(tmp_path: Path) -> None:
    """A replica that lives on another disk is in the archive too."""
    for name in "ab":
        with new_replica(tmp_path / "raw", name, dt=1, dt_unit="s") as replica:
            write_array(replica.create_group("g"), "x", np.ones(3))
    shutil.move(tmp_path / "raw/b", tmp_path / "elsewhere")
    (tmp_path / "raw/b").symlink_to(tmp_path / "elsewhere")
    assert sorted(open_raw(archive(tmp_path / "raw", tmp_path / "raw.zip")).group_keys()) == ["a", "b"]


def test_files_that_are_no_part_of_a_store_do_no_harm(tmp_path: Path) -> None:
    """A note, or what a file manager leaves, is no damage; a lost entry is named with its replica."""
    for name in "ab":
        with new_replica(tmp_path / "raw", name, dt=1, dt_unit="s") as replica:
            write_array(replica.create_group("g"), "x", np.ones(3))
    for name in (".DS_Store", "README.md", "a/notes.txt"):
        (tmp_path / "raw" / name).write_text("hello")
    assert verify(open_raw(tmp_path / "raw")) == {}
    archive(tmp_path / "raw", tmp_path / "raw.zip")
    (tmp_path / "raw/a/g/zarr.json").unlink()
    (tmp_path / "raw/b/zarr.json").unlink()
    lost = "files without a zarr.json"
    assert verify(open_raw(tmp_path / "raw")) == {"a/g": lost, "a/g/x": "missing", "b": lost}


def test_a_store_behind_fsspec_is_judged_alike(tmp_path: Path) -> None:
    """Buckets come through fsspec, which lists files as if they were folders of their own."""
    store = FsspecStore.from_url(f"memory://{tmp_path.name}", read_only=False)
    for name in ("run", "run10", "run1"):
        with new_replica(store, name, dt=1, dt_unit="s") as replica:
            write_array(replica.create_group("g"), "x", np.ones(3))
    assert verify(open_raw(store)) == {} and len([*open_raw(store).group_keys()]) == 3
    sync(store.delete("run/zarr.json"))
    assert verify(open_raw(store)) == {"run": "files without a zarr.json"}
    with pytest.raises(FileExistsError, match="has files but is no replica"):
        new_replica(store, "run", dt=1, dt_unit="s").__enter__()


def test_a_store_on_a_file_system_of_another_library(tmp_path: Path) -> None:
    """Below the wrapper of pyarrow's file systems lies nothing that knows of fsspec's caches."""

    class Wrapped(LocalFileSystem):
        """Hold another library's file system, as `ArrowFSWrapper` does."""

        fs = object()

    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica, "x", np.ones(3))
    store = FsspecStore(AsyncFileSystemWrapper(Wrapped()), path=str(tmp_path / "raw"))
    root = open_raw(zarr.open_group(store, mode="r"))
    assert [*root.group_keys()] == ["a"] and root["a/x"][:].tolist() == [1, 1, 1]


def test_only_what_is_there_can_be_continued(tmp_path: Path) -> None:
    """A wrong name would leave the parts of a run on two sides of a split, without a word."""
    raw = zarr.open_group(tmp_path / "raw", mode="a")
    with new_replica(raw, "run-0", dt=1, dt_unit="s") as replica:
        write_array(replica, "x", np.arange(3.0))
    raw.create_group("killed", attributes={"dt": 1.0, "dt_unit": "s", "complete": False})
    for before in ("run-O", "killed", "run-1", "run-0/x"):
        with (
            pytest.raises(ValueError, match="no finished replica"),
            new_replica(raw, "run-1", dt=1, dt_unit="s", continues=before),
        ):
            pass
        assert "run-1" not in raw


def test_show_tells_what_a_run_continues(tmp_path: Path, capsys, monkeypatch) -> None:
    """The name of the part before stands beside the other notes, however it was noted."""
    raw = zarr.open_group(tmp_path / "raw", mode="a")
    for name, notes in {"a": {}, "b": {"continues": "a"}, "c": {"system": "water"}}.items():
        with new_replica(raw, name, dt=1, dt_unit="s", **notes) as replica:
            write_array(replica, "x", np.arange(3.0))
    zarr.open_group(tmp_path / "raw")["c"].update_attributes({"continues": "b"})
    monkeypatch.setattr("sys.argv", ["malleate", "show", str(tmp_path / "raw")])
    assert main() == 0
    heads = [line for line in capsys.readouterr().out.splitlines() if not line.startswith(" ")]
    assert heads == ["a  step 1 s", "b  step 1 s, continues=a", "c  step 1 s, system=water, continues=b"]


@pytest.mark.parametrize("damaged", [False, True])
def test_a_store_is_verified_however_it_is_named(tmp_path: Path, damaged: bool) -> None:
    """By path, as text, as a store or open; a replica by its own path; and a .zip file."""
    raw = tmp_path / "raw.zarr"
    for name in "ab":
        with new_replica(raw, name, dt=1, dt_unit="s") as replica:
            write_array(replica.create_group("g"), "x", np.arange(3000.0))
    zipped = archive(raw, tmp_path / "raw.zip")
    if damaged:
        (chunk,) = (p for p in (raw / "a/g/x/c").rglob("*") if p.is_file())
        content = bytearray(chunk.read_bytes())
        content[len(content) // 2] ^= 1
        chunk.write_bytes(content)
    for node in (raw, str(raw), zarr.storage.LocalStore(raw), open_raw(raw)):
        assert [*verify(node)] == ["a/g/x"] * damaged
    assert [*verify(raw / "a")] == ["g/x"] * damaged
    assert verify(raw / "b") == verify(open_raw(raw)["b/g/x"]) == verify(zipped) == {}


def test_what_cannot_be_verified_is_not_called_sound(tmp_path: Path) -> None:
    """Neither what is no store, nor a store that holds nothing, as a wrong name opened for writing makes one."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", np.arange(30.0))
    pack = build_pack(tmp_path / "raw", tmp_path / "packs", ["g/x"])
    (tmp_path / "folder").mkdir()
    (tmp_path / "file").write_text("x")
    for node in (
        tmp_path / "none",
        "",
        tmp_path / "folder",
        tmp_path / "file",
        pack,
        None,
        3,
        [open_raw(tmp_path / "raw")],
    ):
        with pytest.raises((FileNotFoundError, TypeError)):
            verify(node)
    assert not (tmp_path / "none").exists()
    mistyped = zarr.open_group(tmp_path / "rwa")
    assert verify(mistyped) == verify(tmp_path / "rwa") == {"": "holds no arrays"}
    mistyped.create_group("b")
    assert verify(mistyped["b"]) == {"b": "holds no arrays"}
    zarr.open_group(tmp_path / "raw").create_group("notes")  # a group without arrays among others is no fault
    assert verify(tmp_path / "raw") == {}


def test_an_empty_store_is_told_from_the_shell_too(tmp_path: Path, capsys, monkeypatch) -> None:
    """In the same words as in Python, and once."""
    zarr.open_group(tmp_path / "raw")
    monkeypatch.setattr("sys.argv", ["malleate", "verify", str(tmp_path / "raw")])
    assert main() == 1
    assert capsys.readouterr().out.splitlines() == ["damaged:", "the store: holds no arrays"]


def test_lost_metadata_are_found_at_every_depth(tmp_path: Path) -> None:
    """Zarr passes over a folder without a zarr.json, so its data would be gone without a word."""
    raw = zarr.open_group(tmp_path / "raw", mode="a")
    deep = raw.create_group("project")
    for name in "ab":
        with new_replica(deep, name, dt=1, dt_unit="s") as replica:
            write_array(replica.create_group("g"), "x", np.arange(30.0))
    write_array(raw.create_group("loose/inner"), "y", np.arange(30.0))
    assert verify(raw) == verify(tmp_path / "raw") == {}
    for lost in ("project/a", "loose/inner/y"):
        (tmp_path / "raw" / lost / "zarr.json").unlink()
    want = dict.fromkeys(("project/a", "loose/inner/y"), "files without a zarr.json")
    assert verify(raw) == verify(tmp_path / "raw") == want
    (tmp_path / "raw/project/b/g/x/zarr.json").unlink()  # one that its replica lists is still called missing
    assert verify(raw) == want | {"project/b/g/x": "missing"}


def test_a_handle_does_not_hide_that_its_own_metadata_are_gone(tmp_path: Path) -> None:
    """It remembers them, and nobody else could open the store."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", np.arange(30.0))
    root = open_raw(tmp_path / "raw")
    for path, node in (("a/zarr.json", root["a"]), ("zarr.json", root)):
        assert verify(node) == {}
        (tmp_path / "raw" / path).rename(tmp_path / "aside")
        assert verify(node) == {node.path: "its zarr.json is lost"}
        (tmp_path / "aside").rename(tmp_path / "raw" / path)


def test_a_store_without_arrays_can_be_archived(tmp_path: Path) -> None:
    """Notes are worth keeping too; a replica that was not finished is refused, as ever."""
    raw = zarr.open_group(tmp_path / "raw", mode="a")
    with new_replica(raw, "a", dt=1, dt_unit="s", system="water"):
        pass
    assert open_raw(archive(tmp_path / "raw", tmp_path / "raw.zip"))["a"].attrs["system"] == "water"
    raw.create_group("killed", attributes={"dt": 1.0, "dt_unit": "s", "complete": False})
    with pytest.raises(ValueError, match="'killed': 'unfinished'"):
        archive(tmp_path / "raw", tmp_path / "again.zip")
