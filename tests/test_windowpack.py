"""Check packs and windows against direct indexing, and check that damage is refused."""

import json
import mmap
import multiprocessing
import pickle
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import zarr
from safetensors.numpy import load_file
from zarr.errors import ChunkNotFoundError

from malleate import windowpack as wp
from malleate.rawstore import new_replica
from malleate.rawstore import seal
from malleate.rawstore import verify
from malleate.rawstore import write_array

GOLDEN = (
    1,
    "a-a2224222d70104c5.safetensors",
    "46774d4d863544e7d132d10db41950d41ebe3f3f03a02f7420e7e8b4770e6e03",
)
# without gaps: two variables in FP64, one of them integers
GOLDEN_WHOLE = (
    "a-dba69e6824cfa3e4.safetensors",
    "0016fdf441d41c91f17a177aa1ba61b8a5c0e994020f6413579d0ba6c107c633",
)
# bytes with gaps beside FP32
GOLDEN_BYTES = (
    "a-e6fa1ddeceecc41a.safetensors",
    "9572832c244f06a2d6a43e8611186084f099d14aace1821fdff6e2084ef8de6b",
)
SIGNED = {"reduce": "circular", "range": [-np.pi, np.pi]}


def write_foreign(replica: zarr.Group, rep: str, rng, t: int, *, gaps: bool) -> dict:
    """Write one replica with plain Zarr calls and small shards; return its arrays."""
    truth = {}
    fast, slow = (replica.require_group(g) for g in ("fast", "slow"))
    slow.attrs.update({"every": 4, "offset": 0})
    shapes = {"fast/pos": (t, 5, 3), "slow/aux": (-(-t // 4), 2)}
    for (name, shape), group in zip(shapes.items(), (fast, slow), strict=True):
        x, leaf = rng.normal(size=shape), name.split("/")[1]
        if gaps:
            ok = rng.random(shape[:2]) > 0.1
            x[~ok] = np.nan
            group.create_array(f"{leaf}_ok", data=ok, chunks=(16, shape[1]))
        z = group.create_array(
            leaf,
            shape=shape,
            dtype="f8",
            chunks=(8, *shape[1:]),
            shards=(32, *shape[1:]),
            fill_value=np.nan,
            attributes={"reduce": "mean"},
        )
        z[:] = x
        truth[rep, name] = x
    return truth


def write_one(path: Path, **arrays: tuple) -> None:
    """Write replica `a` with group `g`, from pairs of data and attributes."""
    with new_replica(path, "a", dt=1, dt_unit="ms") as replica:
        group = replica.create_group("g")
        for name, (data, attributes) in arrays.items():
            write_array(group, name, data, **attributes)


def write_raw(path: Path, seed: int, *, gaps: bool, steps: int = 240) -> dict:
    """Write a two-replica raw store and return its arrays, NaN where missing."""
    rng, root, truth = np.random.default_rng(seed), zarr.open_group(path, mode="w"), {}
    for rep, extra in (("a", 0), ("b", 37)):
        with new_replica(root, rep, dt=1, dt_unit="ms") as replica:
            truth |= write_foreign(replica, rep, rng, steps + extra, gaps=gaps)
            seal(replica)
    return truth


@pytest.fixture(params=[0, 3000, wp.BLOCK], ids=["1-step", "some", "whole"])
def block(request, monkeypatch) -> None:
    """Pack in blocks of one step, of a few steps, and of a whole replica."""
    monkeypatch.setattr(wp, "BLOCK", request.param)


@pytest.mark.usefixtures("block")
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_windows_match_direct_indexing(tmp_path: Path, seed: int, gaps: bool) -> None:
    """Every window of every configuration equals a naive per-step lookup."""
    truth = write_raw(tmp_path / "raw", seed, gaps=gaps)
    rng = np.random.default_rng(1000 + seed)
    every = int(rng.choice([1, 2, 4, 8]))
    average = int(rng.choice([w for w in (4, 8) if w <= every] or [1]))
    average = average if rng.random() < 0.5 else 1
    names = ["fast/pos"] + ["slow/aux"] * (every % 4 == 0)
    pack = wp.build_pack(tmp_path / "raw", tmp_path, names, every=every, average=average)
    n, lag = int(rng.integers(1, 5)), every * int(rng.integers(1, 6))
    stride, need = every * int(rng.integers(1, 4)), float(rng.choice([0, 0.6, 1]))
    w = wp.Windows(pack, ["b", "a"], n, lag, stride=stride, min_present=need)
    got = w[np.arange(len(w))]

    want = []
    for r, rep in enumerate(("b", "a")):
        series = {}
        for name in names:
            x, size = truth[rep, name], every // (4 if name == "slow/aux" else 1)
            window = max(1, average // (4 if name == "slow/aux" else 1))
            if window > 1:
                starts = range(0, len(x) - window + 1, size)
                x = np.stack([x[s : s + window] for s in starts])
                few = np.isfinite(x).mean(1) < 0.5
                x = np.where(few, np.nan, np.nansum(x, 1) / np.isfinite(x).sum(1).clip(1))
            else:
                x = x[::size]
            series[name] = x.astype("f4")
        steps = min(map(len, series.values()))
        for s in range(0, steps, stride // every):
            t = [s + i * lag // every for i in range(n)]
            if t[-1] >= steps:
                continue
            cells = [np.concatenate([x[i].ravel() for x in series.values()]) for i in t]
            if all(np.isfinite(c).mean() >= need for c in cells):
                want.append((r, s * every, {k: x[t] for k, x in series.items()}))

    assert len(w) == len(want)
    assert got.replica.tolist() == [r for r, _, _ in want]
    assert got.start.tolist() == [s for _, s, _ in want]
    for name in names:
        ref = np.stack([x[name] for _, _, x in want])
        np.testing.assert_allclose(got.x[name], np.nan_to_num(ref), rtol=1e-6)
        np.testing.assert_array_equal(got.ok[name], np.isfinite(ref))


def test_files_are_valid_safetensors(tmp_path: Path) -> None:
    """The reference library reads the hand-written files identically."""
    write_raw(tmp_path / "raw", 0, gaps=True)
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"])
    ours, ref = (
        wp.map_tensors(wp.replica_path(pack, "a")),
        load_file(wp.replica_path(pack, "a")),
    )
    assert ours.keys() == ref.keys()
    for name in ref:
        np.testing.assert_array_equal(ours[name], ref[name])


def test_lost_shard_is_refused(tmp_path: Path) -> None:
    """A deleted shard stops the build, with and without a mask."""
    for gaps in (False, True):
        raw = tmp_path / f"raw{gaps}"
        write_raw(raw, 0, gaps=gaps)
        (raw / "a/fast/pos/c/1/0/0").unlink()
        with pytest.raises(ChunkNotFoundError):
            wp.build_pack(raw, tmp_path, ["fast/pos"])


def test_lost_mask_is_refused(tmp_path: Path) -> None:
    """Data with gaps cannot pass as complete when its mask is gone."""
    write_raw(tmp_path / "raw", 0, gaps=True)
    del zarr.open_group(tmp_path / "raw")["a/fast/pos_ok"]
    with pytest.raises(ValueError, match="pos_ok is lost"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"])
    del zarr.open_group(tmp_path / "raw")["a"].attrs["arrays"]  # as in a store that does not list them
    with pytest.raises(ValueError, match="not finite, first at step"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"])


def test_interrupted_build_resumes(tmp_path: Path, monkeypatch) -> None:
    """A failed build returns no pack, keeps finished replicas and completes later."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    real, calls = wp.write_replica, []

    def flaky(f, plans, *rest):
        """Fail on the second replica of the first attempt."""
        calls.append(plans["fast/pos"]["array"].path[0])
        if calls == ["a", "b"]:
            raise KeyboardInterrupt
        return real(f, plans, *rest)

    monkeypatch.setattr(wp, "write_replica", flaky)
    with pytest.raises(KeyboardInterrupt):
        wp.build_pack(tmp_path / "raw", tmp_path / "out", ["fast/pos"])
    assert [p.name[:2] for p in (tmp_path / "out/files").glob("*.safetensors")] == ["a-"]
    assert not list((tmp_path / "out").rglob("*.partial"))
    assert not list((tmp_path / "out").glob("*/pack.json"))
    wp.build_pack(tmp_path / "raw", tmp_path / "out", ["fast/pos"])
    assert calls == ["a", "b", "b"]


def test_named_mask_adds_to_real_one(tmp_path: Path) -> None:
    """A synthetic mask combines with the sensor mask; a misspelt one is refused."""
    truth = write_raw(tmp_path / "raw", 0, gaps=True)
    root, drop = zarr.open_group(tmp_path / "raw"), {}
    for rep in ("a", "b"):
        shape = truth[rep, "fast/pos"].shape[:2]
        drop[rep] = np.random.default_rng(5).random(shape) > 0.3
        write_array(root[f"{rep}/fast"], "pos_drop30", drop[rep])
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"], mask="drop30")
    got = np.isfinite(wp.map_tensors(wp.replica_path(pack, "a"))["fast/pos"])
    real = np.isfinite(truth["a", "fast/pos"])
    np.testing.assert_array_equal(got, real & drop["a"][..., None])
    with pytest.raises(KeyError, match="drop3 "):
        wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"], mask="drop3")


def test_averaging_rules(tmp_path: Path) -> None:
    """Averaging needs a declared rule, and the circular one stays in its range."""
    x = np.mod(9.9 + 0.004 * np.arange(100), 10.0)[:, None]
    ring = {"reduce": "circular", "range": [0.0, 10.0]}
    write_one(tmp_path / "raw", x=(x, {}), y=(x, ring), phi=(x * 0 - 0.1, SIGNED))
    once = {"every": 100, "average": 100}
    with pytest.raises(ValueError, match="cannot average"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], **once)
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/y", "g/phi"], **once)
    got = wp.map_tensors(wp.replica_path(pack, "a"))
    assert got["g/y"][0, 0] == pytest.approx(0.098)
    assert got["g/phi"][0, 0] == pytest.approx(-0.1)


def test_circular_mean_never_reaches_the_upper_end(tmp_path: Path) -> None:
    """Rounding to FP32 cannot move a mean from just below the range to its end."""
    x = np.full((4, 1), np.nextafter(np.pi, 0))
    write_one(tmp_path / "raw", phi=(x, SIGNED))
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/phi"], every=4, average=4)
    got = wp.map_tensors(wp.replica_path(pack, "a"))["g/phi"][0, 0]
    assert got == np.float32(-np.pi)


def test_cancelling_angles_are_reported(tmp_path: Path) -> None:
    """A block of opposite angles has no direction, and `pack.json` shows it."""
    x = np.array([0.0, np.pi, 0.0, np.pi, 1.0, 1.0, 1.0, 1.0])[:, None]
    write_one(tmp_path / "raw", phi=(x, SIGNED))
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/phi"], every=4, average=4)
    entry = wp.read_spec(pack)["replicas"]["a"]
    assert entry["shortest_resultant"]["g/phi"] < 1e-12


def test_last_reading_needs_enough_of_its_block(tmp_path: Path) -> None:
    """The `last` rule keeps a block's final reading only if `min_block` is met."""
    ok = np.array([[0, 0, 0, 1], [0, 1, 0, 1], [1, 1, 1, 0], [1, 1, 1, 1]], bool)
    x = np.where(ok, np.arange(16.0).reshape(4, 4), np.nan).reshape(16, 1)
    raw = tmp_path / "raw"
    write_one(raw, x=(x, {"reduce": "last"}), x_ok=(ok.reshape(16, 1), {}))
    for need, want in ((0.5, [np.nan, 7, np.nan, 15]), (0.25, [3, 7, np.nan, 15])):
        pack = wp.build_pack(raw, tmp_path, ["g/x"], every=4, average=4, min_block=need)
        got = wp.map_tensors(wp.replica_path(pack, "a"))
        np.testing.assert_array_equal(got["g/x"][:, 0], want)
        np.testing.assert_array_equal(got["g/x.n_ok"], np.isfinite(want))


def test_zero_min_block_keeps_any_reading(tmp_path: Path) -> None:
    """Only `min_block=0` keeps a long block with a single reading."""
    ok, raw = np.arange(200) == 199, tmp_path / "raw"
    x = np.where(ok, 7.0, np.nan)[:, None]
    write_one(raw, x=(x, {"reduce": "last"}), x_ok=(ok, {}))
    for need, want in ((0.01, np.nan), (0, 7)):
        pack = wp.build_pack(raw, tmp_path, ["g/x"], every=200, average=200, min_block=need)
        got = wp.map_tensors(wp.replica_path(pack, "a"))["g/x"]
        np.testing.assert_array_equal(got, [[want]])


def test_impossible_requests_are_refused(tmp_path: Path) -> None:
    """Clocks without readings and lags between pack steps raise."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    with pytest.raises(ValueError, match="no readings"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos", "slow/aux"], every=2)
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"], every=4)
    with pytest.raises(ValueError, match="multiples of 4"):
        wp.Windows(pack, ["a"], 2, 6)


@pytest.mark.usefixtures("block")
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize(("every", "average", "offset"), [(10, 3, 7), (10, 1, 7), (7, 7, 2), (8, 4, 4)])
def test_short_averages_and_offsets(tmp_path: Path, every: int, average: int, offset: int, gaps: bool) -> None:
    """Each pack step averages the right readings, and `start` says where they begin."""
    x = write_raw(tmp_path / "raw", 2, gaps=gaps)["b", "fast/pos"]
    clock = {"every": every, "average": average, "offset": offset}
    names = ["fast/pos"] + ["slow/aux"] * (every == 8)
    pack = wp.build_pack(tmp_path / "raw", tmp_path, names, **clock)
    windows = wp.Windows(pack, ["a", "b"], 2, 3 * every, min_present=0)
    batch = windows[np.arange(len(windows))]
    seen = set()
    for i in np.flatnonzero(batch.replica == 1):
        seen.add(start := int(batch.start[i]))
        for j in (0, 1):
            t = start + j * 3 * every
            parts = x[t : t + average]
            assert len(parts) == average and (t - offset) % every == 0
            ok = np.isfinite(parts)
            enough = ok.sum(0) >= max(1, np.ceil(average / 2))
            want = np.where(ok, parts, 0).sum(0) / ok.sum(0).clip(1)
            want = np.where(enough, want, 0).astype("f4")
            np.testing.assert_allclose(batch.x["fast/pos"][i, j], want, rtol=1e-6)
    last = len(x) - average - 3 * every
    assert seen == set(range(offset, last + 1, every))


def test_averages_must_suit_every_clock(tmp_path: Path) -> None:
    """An average cannot be shorter than the step of a slower variable, or too long."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    names = ["fast/pos", "slow/aux"]
    with pytest.raises(ValueError, match="cannot average 6 of every 4 steps"):
        wp.build_pack(tmp_path / "raw", tmp_path, names, every=8, average=6)
    for average in (0, 9):
        with pytest.raises(ValueError, match="between 1 and every=8"):
            wp.build_pack(tmp_path / "raw", tmp_path, names, every=8, average=average)


def test_pickle_leaves_data_behind(tmp_path: Path) -> None:
    """Workers receive paths, not arrays, and read the same windows."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    w = wp.Windows(wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"]), "ab", 3, 7)
    data = pickle.dumps(w)
    assert len(data) < 2000
    index = np.arange(len(w))
    np.testing.assert_array_equal(pickle.loads(data)[index].x["fast/pos"], w[index].x["fast/pos"])


def test_growing_raw_repacks_only_what_is_new(tmp_path: Path) -> None:
    """New replicas and unused masks leave existing files alone; copies do too."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    write_raw(raw, 0, gaps=False)

    def files() -> dict[str, int]:
        """Return the pack files and when each was written."""
        return {p.name: p.stat().st_mtime_ns for p in out.glob("files/*.safetensors")}

    old = wp.build_pack(raw, out, ["fast/pos"])
    before = files()
    root = zarr.open_group(raw)
    write_array(root["a/fast"], "pos_drop30", np.ones((240, 5), bool))
    assert wp.build_pack(raw, out, ["fast/pos"]) == old
    shutil.copytree(raw, tmp_path / "copy", copy_function=shutil.copyfile)
    assert wp.build_pack(tmp_path / "copy", out, ["fast/pos"]) == old
    assert files() == before
    with new_replica(root, "c", dt=1, dt_unit="ms") as replica:
        write_array(replica.create_group("fast"), "pos", np.ones((50, 5, 3)))
    new = wp.build_pack(raw, out, ["fast/pos"])
    assert new != old and before.items() < files().items() and len(files()) == 3
    assert wp.build_pack(raw, out, ["fast/pos"], replicas=["b", "a"]) == old


def test_edit_after_sealing_is_refused(tmp_path: Path) -> None:
    """Raw is written once: a later edit stops the next build that reads it."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    zarr.open_group(tmp_path / "raw")["a/fast/pos"][0, 0, 0] = 9.0
    with pytest.raises(ValueError, match="differ from what was sealed"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"])


def test_unsealed_and_unfinished_data_are_refused(tmp_path: Path) -> None:
    """Data that no writer finished cannot be packed."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    root = zarr.open_group(tmp_path / "raw")
    root["a/fast"].create_array("vel", data=np.ones((240, 5)))
    with pytest.raises(ValueError, match="a/fast/vel is not sealed"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["fast/vel"], replicas=["a"])
    root.create_group("half", attributes={"dt": 1.0, "dt_unit": "ms"})
    with pytest.raises(ValueError, match=r"unfinished .*half"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"])


def build_and_sum(raw: Path, out: Path, start, results) -> None:
    """Build a pack when told to, and report the digest of what it holds."""
    start.wait()
    pack = wp.build_pack(raw, out, ["g/x"])
    results.put((pack.name, wp.verify_pack(pack)))


@pytest.mark.parametrize("kill", [False, True])
def test_concurrent_builds_do_not_interfere(tmp_path: Path, kill: bool) -> None:
    """Four simultaneous builds agree, also when one is killed on the way."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    x = np.random.default_rng(0).normal(size=(40_000, 100, 3)).astype("f4")
    for replica in ("a", "b"):
        with new_replica(raw, replica, dt=1, dt_unit="ms") as root:
            write_array(root.create_group("g"), "x", x)
    context = multiprocessing.get_context("spawn")
    start, results = context.Event(), context.Queue()
    jobs = [context.Process(target=build_and_sum, args=(raw, out, start, results)) for _ in range(4)]
    for job in jobs:
        job.start()
    start.set()
    if kill:
        while not list(out.glob("files/*.partial")):
            time.sleep(0.001)
        jobs[0].kill()
    found = [results.get(timeout=120) for _ in jobs[kill:]]
    for job in jobs:
        job.join()
    assert len({name for name, _ in found}) == 1 and not any(bad for _, bad in found)
    for replica in ("a", "b"):
        path = wp.replica_path(out / found[0][0], replica)
        np.testing.assert_array_equal(wp.map_tensors(path)["g/x"], x)


def test_prefetch_changes_nothing_but_speed(tmp_path: Path) -> None:
    """Requesting rows first returns the same batches, up to the last step."""
    write_raw(tmp_path / "raw", 0, gaps=True)
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos", "slow/aux"], every=4)
    one, two = (wp.Windows(pack, ["a", "b"], 3, 8, min_present=0, prefetch=p) for p in (0, 1))
    index = np.arange(len(one))
    for name in ("fast/pos", "slow/aux"):
        np.testing.assert_array_equal(one[index].x[name], two[index].x[name])


def test_first_finished_file_wins(tmp_path: Path, monkeypatch) -> None:
    """A build that differs in rounding, then dies, cannot replace a finished file."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    real, calls = wp.file_digest, []

    def interrupted(path: Path) -> str:
        """Between a file and its description, run another build up to that point."""
        digest = real(path)
        calls.append(path)
        if len(calls) == 1:
            with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
                patch.setattr(wp, "BLOCK", 0)
                wp.build_pack(tmp_path / "raw", tmp_path / "out", ["fast/pos"])
        elif len(calls) == 2:
            raise KeyboardInterrupt
        return digest

    monkeypatch.setattr(wp, "file_digest", interrupted)
    pack = wp.build_pack(tmp_path / "raw", tmp_path / "out", ["fast/pos"])
    assert calls[0] == calls[1]
    assert wp.verify_pack(pack) == []


def test_damaged_pack_is_found(tmp_path: Path) -> None:
    """One flipped bit in a pack shows in its recorded SHA-256."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"])
    assert wp.verify_pack(pack) == []
    path = wp.replica_path(pack, "b")
    data = bytearray(path.read_bytes())
    data[-5] ^= 4
    path.write_bytes(data)
    assert wp.verify_pack(pack) == ["b"]


def test_lossy_casts_are_refused(tmp_path: Path) -> None:
    """Integers that FP32 would merge and values it would overflow stop the build."""
    count = np.arange(2**24 - 2, 2**24 + 2)[:, None]
    write_one(tmp_path / "raw", n=(count, {}), x=(np.full((4, 1), 1e39), {}))
    for name, error in (("g/n", "would be rounded"), ("g/x", "overflow")):
        with pytest.raises(ValueError, match=error):
            wp.build_pack(tmp_path / "raw", tmp_path, [name])
        pack = wp.build_pack(tmp_path / "raw", tmp_path, [name], dtype="<f8")
        got = wp.map_tensors(wp.replica_path(pack, "a"))[name]
        np.testing.assert_array_equal(got, count if name == "g/n" else 1e39)


def test_time_steps_must_agree(tmp_path: Path) -> None:
    """Replicas with another step or unit share a store but not a `Windows`."""
    for name, dt, unit in (("a", 100, "ms"), ("b", 100, "ps"), ("c", 50, "ms")):
        with new_replica(tmp_path / "raw", name, dt=dt, dt_unit=unit) as replica:
            write_array(replica.create_group("g"), "x", np.ones((9, 1)))
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"])
    windows = wp.Windows(pack, ["a"], 2, 1)
    assert (windows.dt, windows.dt_unit) == (100, "ms")
    for other in ("b", "c"):
        with pytest.raises(ValueError, match="has a step of"):
            wp.Windows(pack, ["a", other], 2, 1)


@pytest.mark.usefixtures("block")
@pytest.mark.parametrize("gaps", [False, True])
def test_statistics_match_the_data(tmp_path: Path, gaps: bool) -> None:
    """Merged moments equal a direct computation over the chosen replicas."""
    truth = write_raw(tmp_path / "raw", 3, gaps=gaps)
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"])
    for chosen in (["a"], ["b", "a"]):
        x = np.concatenate([truth[r, "fast/pos"] for r in chosen])
        x = x.astype("f4").astype("f8")  # nanstd subtracts the mean in x's own dtype
        mean, std = wp.statistics(pack, chosen)["fast/pos"]
        np.testing.assert_allclose(mean, np.nanmean(x, 0), rtol=1e-12)
        np.testing.assert_allclose(std, np.nanstd(x, 0), rtol=1e-12)


def test_padding_counts_as_missing(tmp_path: Path) -> None:
    """Replicas of different shapes share batches only when padding is asked for."""
    rng, x = np.random.default_rng(0), {}
    for name, atoms in (("a", 3), ("b", 5)):
        x[name] = rng.normal(size=(20, atoms, 3)).astype("f4")
        with new_replica(tmp_path / "raw", name, dt=1, dt_unit="ps") as replica:
            write_array(replica.create_group("g"), "x", x[name])
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"])
    with pytest.raises(ValueError, match="differ in shape"):
        wp.Windows(pack, ["a", "b"], 2, 1)
    windows = wp.Windows(pack, ["a", "b"], 2, 1, pad=True)
    batch = windows[[0, 19]]
    np.testing.assert_array_equal(batch.x["g/x"][0, :, :3], x["a"][:2])
    np.testing.assert_array_equal(batch.x["g/x"][1], x["b"][:2])
    assert not batch.ok["g/x"][0, :, 3:].any() and not batch.x["g/x"][0, :, 3:].any()
    assert batch.ok["g/x"][0, :, :3].all() and batch.ok["g/x"][1].all()


@pytest.mark.parametrize("gaps", [False, True])
def test_pack_to_raw_and_back(tmp_path: Path, gaps: bool) -> None:
    """Unpacking and packing again gives the same values, gaps and clock."""
    write_raw(tmp_path / "raw", 1, gaps=gaps)
    first = wp.build_pack(tmp_path / "raw", tmp_path, ["fast/pos"], every=4, offset=1)
    wp.pack_to_raw(first, tmp_path / "back")
    again = wp.build_pack(tmp_path / "back", tmp_path, ["fast/pos"], every=4, offset=1)
    assert verify(zarr.open_group(tmp_path / "back", mode="r")) == {}
    for replica in ("a", "b"):
        one, two = (wp.map_tensors(wp.replica_path(p, replica)) for p in (first, again))
        assert one.keys() == two.keys()
        for name in one:
            np.testing.assert_array_equal(one[name], two[name])


def test_files_change_only_with_the_format(tmp_path: Path) -> None:
    """Fixed inputs give fixed bytes: if this fails, raise PACK_FORMAT and update it.

    Eighths averaged over 2 or 4 readings are exact, so the bytes hold on any machine. What
    only changes the last digits of a sum therefore goes unnoticed.
    """
    x, ok = np.arange(48.0).reshape(16, 3) / 8, np.arange(16) % 8 < 6
    gappy = np.where(ok[:, None], x, np.nan)
    write_one(tmp_path / "raw", x=(gappy, {"reduce": "mean"}), x_ok=(ok, {}))
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], every=4, average=4)
    entry = wp.read_spec(pack)["replicas"]["a"]
    assert (wp.PACK_FORMAT, entry["file"], entry["sha256"]) == GOLDEN
    frames = np.arange(80, dtype="u1").reshape(16, 5) * 3
    write_one(tmp_path / "bytes", y=(frames, {}), y_ok=(ok, {}), x=(x, {}))
    pack = wp.build_pack(tmp_path / "bytes", tmp_path, ["g/y", "g/x"], dtype={"g/y": "|u1"})
    entry = wp.read_spec(pack)["replicas"]["a"]
    assert (entry["file"], entry["sha256"]) == GOLDEN_BYTES
    write_one(tmp_path / "whole", b=(x, {}), a=(np.arange(16), {}))
    pack = wp.build_pack(tmp_path / "whole", tmp_path, ["g/b", "g/a"], every=2, dtype="<f8")
    entry = wp.read_spec(pack)["replicas"]["a"]
    assert (entry["file"], entry["sha256"]) == GOLDEN_WHOLE


def test_many_replicas_need_few_open_files(tmp_path: Path) -> None:
    """A thousand short episodes must open under the usual limit on open files."""
    with new_replica(tmp_path / "one", "a", dt=1, dt_unit="ms") as replica:
        write_array(replica.create_group("g"), "x", np.arange(9.0))
    for i in range(200):
        shutil.copytree(tmp_path / "one/a", tmp_path / f"raw/{i:03d}")
    zarr.open_group(tmp_path / "raw", mode="a")
    pack = wp.build_pack(tmp_path / "raw", tmp_path / "packs", ["g/x"])
    old = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, old[1]))
    try:
        names = sorted(p.name for p in (tmp_path / "raw").iterdir() if p.is_dir())
        data = wp.Windows(pack, names, n=2, lag=1, prefetch=True)
        assert data[np.arange(len(data))].x["g/x"].sum() == 200 * 64
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, old)


def test_only_series_are_packed(tmp_path: Path) -> None:
    """An array whose first axis is not time cannot be cut into windows."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ms") as replica:
        group = replica.create_group("g")
        write_array(group, "x", np.ones((9, 4)))
        write_array(group, "height", np.ones(4), dimensions=["height"])
    with pytest.raises(ValueError, match="g/height is not a time series"):
        wp.build_pack(tmp_path / "raw", tmp_path / "packs", ["g/x", "g/height"])


def test_the_order_of_variables_changes_no_file(tmp_path: Path) -> None:
    """Two packs that ask for the same in another order share a file with one SHA-256."""
    write_one(tmp_path / "raw", x=(np.arange(9.0), {}), y=(np.arange(9.0) ** 2, {}))
    entries = []
    for k, names in enumerate((["g/x", "g/y"], ["g/y", "g/x"])):
        pack = wp.build_pack(tmp_path / "raw", tmp_path / f"p{k}", names)
        entries.append(wp.read_spec(pack)["replicas"])
        batch = wp.Windows(pack, ["a"], n=1, lag=1)[np.arange(9)]
        np.testing.assert_array_equal(batch.x["g/y"][:, 0], np.arange(9) ** 2)
    assert entries[0] == entries[1]


def test_names_of_moments_are_taken(tmp_path: Path) -> None:
    """A variable called like the stored mean of another would be overwritten by it."""
    write_one(tmp_path / "raw", **{"wind": (np.arange(4.0), {}), "wind.mean": (np.arange(4.0), {})})
    with pytest.raises(ValueError, match="rename the variable"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["g/wind.mean", "g/wind"])
    assert len(wp.Windows(wp.build_pack(tmp_path / "raw", tmp_path, ["g/wind.mean"]), ["a"], 1, 1)) == 4


@pytest.mark.parametrize(
    ("x", "attributes", "options", "reason"),
    [
        (2**24 + np.arange(8), {"reduce": "last"}, {"every": 4, "average": 4}, "would be rounded"),
        (np.full(8, 1e308), {"reduce": "mean"}, {"every": 4, "average": 4, "dtype": "<f8"}, "overflow"),
        (np.arange(8) * 1j, {}, {}, "complex"),
        (np.arange(8.0), {}, {"dtype": "<i8"}, "dtype one of"),
        (np.arange(8.0), {"reduce": "mean"}, {"every": 4, "average": 4, "min_block": 50}, "min_block must be"),
        (np.arange(8.0), {}, {"replicas": []}, "no replicas"),
    ],
)
@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning")
def test_values_that_would_change_unseen_are_refused(tmp_path: Path, x, attributes, options, reason) -> None:
    """Rounded, truncated, overflowing or missing values stop the build."""
    write_one(tmp_path / "raw", x=(x, attributes))
    with pytest.raises(ValueError, match=reason):
        wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], **options)


def test_clocks_are_whole_numbers(tmp_path: Path) -> None:
    """A group read every 2.5 steps cannot be, and NumPy's integers are integers."""
    write_one(tmp_path / "raw", x=(np.arange(8.0), {}))
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], every=np.int64(2))
    assert len(wp.Windows(pack, ["a"], n=1, lag=2)) == 4
    zarr.open_group(tmp_path / "raw")["a/g"].update_attributes({"every": 2.5})
    with pytest.raises(ValueError, match="whole numbers of steps"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], every=5)


def test_a_mask_must_fit_its_variable(tmp_path: Path) -> None:
    """A mask of another length is named, instead of a seal that never broke."""
    write_one(tmp_path / "raw", x=(np.arange(8.0), {}))
    replica = zarr.open_group(tmp_path / "raw")["a"]
    write_array(replica.create_group("h"), "x", np.arange(8.0))
    write_array(replica["h"], "x_ok", np.ones(9, bool))
    with pytest.raises(ValueError, match="do not match"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["h/x"])


def test_fractions_mean_what_they_say(tmp_path: Path) -> None:
    """55 of 100 readings are 0.55 of them, although 0.55 * 100 is a little more than 55."""
    ok = np.arange(100) < 55
    write_one(tmp_path / "raw", x=(np.where(ok, 1.0, np.nan), {"reduce": "mean"}), x_ok=(ok, {}))
    options = {"every": 100, "average": 100}
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], min_block=0.55, **options)
    assert wp.Windows(pack, ["a"], 1, 100)[[0]].x["g/x"].item() == 1
    with pytest.raises(ValueError, match="no window fits"):
        wp.Windows(wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], min_block=0.56, **options), ["a"], 1, 100)
    write_one(tmp_path / "wide", x=(np.where(ok, 1.0, np.nan)[None], {}), x_ok=(ok[None], {}))
    pack = wp.build_pack(tmp_path / "wide", tmp_path, ["g/x"])
    assert len(wp.Windows(pack, ["a"], 1, 1, min_present=0.55)) == 1


def test_a_channel_never_read_has_no_statistics(tmp_path: Path) -> None:
    """Its mean is unknown, not 0, and the other channels keep theirs."""
    x, ok = np.arange(8.0).reshape(4, 2), np.ones((4, 2), bool)
    x[:, 1], ok[:, 1] = np.nan, False
    write_one(tmp_path / "raw", x=(x, {}), x_ok=(ok, {}))
    mean, std = wp.statistics(wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"]), ["a"])["g/x"]
    np.testing.assert_array_equal(mean, [3, np.nan])
    np.testing.assert_allclose(std, [5**0.5, np.nan])


def test_a_boolean_index_is_refused(tmp_path: Path) -> None:
    """As integers, True and False would mean the windows 1 and 0."""
    write_one(tmp_path / "raw", x=(np.arange(4.0), {}))
    windows = wp.Windows(wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"]), ["a"], 1, 1)
    for index in (np.array([True, False, True, True]), np.array([0.7])):
        with pytest.raises(IndexError, match="expected integers"):
            windows[index]


def test_messages_name_the_base_step(tmp_path: Path) -> None:
    """Row 7 of a group read every 10 steps from step 5 is step 75."""
    x = np.where(np.arange(9) == 7, np.nan, 1.0)
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ms") as replica:
        write_array(replica.create_group("g", attributes={"every": 10, "offset": 5}), "x", x)
    with pytest.raises(ValueError, match="first at step 75 "):
        wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], every=10, offset=5)


def film(
    raw: Path, name: str, rng, *, steps: int = 60, size: tuple = (5, 4, 3), whole: bool = True, **attributes
) -> None:
    """Write frames of bytes, some of them dropped, and a state of three channels, with gaps of its own."""
    with new_replica(raw, name, dt=20, dt_unit="ms") as replica:
        frames = rng.integers(0, 256, (steps, *size), "u1")
        group = replica.create_group("cam")
        write_array(group, "rgb", frames, **attributes)
        ok = np.ones((steps, *size), bool) if whole else rng.random((steps, *size)) > 0.02
        ok[rng.random(steps) < 0.15] = False
        write_array(group, "rgb_ok", ok[:, 0, 0, 0] if whole else ok)
        write_array(group, "rgb_good", rng.random(steps) > 0.1)
        write_array(group, "flag", rng.random(steps) > 0.5, reduce="last")
        state = replica.create_group("arm")
        ok = rng.random((steps, 3)) > 0.05
        write_array(state, "q", np.where(ok, rng.normal(size=(steps, 3)), np.nan), reduce="mean")
        write_array(state, "q_ok", ok)


@pytest.mark.parametrize("seed", range(12))
def test_bytes_give_the_windows_that_floats_give(tmp_path: Path, seed: int) -> None:
    """Frames in bytes, dropped or padded ones too, are those of an FP32 pack, in a quarter of the space."""
    rng = np.random.default_rng(seed)
    average = int(rng.choice([1, 1, 2]))
    every = average * int(rng.choice([1, 2]))
    sizes = [(5, 4, 3), (3, 4, 3)] if (pad := bool(rng.random() < 0.4)) else [(5, 4, 3)] * 2
    for name, size in zip("ab", sizes, strict=True):
        film(tmp_path / "raw", name, rng, steps=int(rng.integers(40, 80)), size=size, reduce="last")
    settings = {"every": every, "average": average, "mask": "ok", "min_block": float(rng.choice([0.5, 1]))}
    names = ["cam/flag", "arm/q", "cam/rgb"]
    if average == 1 and rng.random() < 0.4:
        names, settings["mask"] = ["cam/rgb"], "good"
    packs = [
        wp.build_pack(tmp_path / "raw", tmp_path / "packs", names, dtype=dtype, **settings)
        for dtype in ("<f4", {k: "|u1" for k in names if k != "arm/q"})
    ]
    options = {"n": 3, "lag": every, "pad": pad, "min_present": float(rng.choice([0, 0.5, 0.99, 1]))}
    floats, small = (wp.Windows(p, ["a", "b"], **options) for p in packs)
    assert len(floats) == len(small)
    index = rng.permutation(len(small))
    one, two = floats[index], small[index]
    assert two.x["cam/rgb"].dtype == np.uint8 and one.x["cam/rgb"].dtype == np.float32
    np.testing.assert_array_equal(one.start, two.start)
    for name in names:
        np.testing.assert_array_equal(one.x[name], two.x[name])
        np.testing.assert_array_equal(one.ok[name], two.ok[name])
    for a, b in zip(*(wp.statistics(p, ["a", "b"])["cam/rgb"] for p in packs), strict=True) if not pad else ():
        np.testing.assert_allclose(a, b, rtol=1e-12)
    file = wp.map_tensors(wp.replica_path(packs[1], "a"))
    assert all(tensor.ctypes.data % tensor.itemsize == 0 for tensor in file.values())
    theirs = load_file(wp.replica_path(packs[1], "a"))
    np.testing.assert_array_equal(theirs["cam/rgb"], file["cam/rgb"])


def test_bytes_go_back_to_raw(tmp_path: Path) -> None:
    """A dropped frame is one gap in time, and the way there and back again gives the same file."""
    rng = np.random.default_rng(5)
    film(tmp_path / "raw", "a", rng)
    settings = {"every": 2, "dtype": {"cam/rgb": "|u1", "cam/flag": "|u1"}}
    names = ["cam/rgb", "cam/flag", "arm/q"]
    pack = wp.build_pack(tmp_path / "raw", tmp_path / "packs", names, **settings)
    assert wp.read_spec(pack)["dtype"] == {"cam/rgb": "|u1", "cam/flag": "|u1", "arm/q": "<f4"}
    wp.pack_to_raw(pack, tmp_path / "back")
    back = zarr.open_group(tmp_path / "back")["a"]
    raw = zarr.open_group(tmp_path / "raw")["a"]
    ok = raw["cam/rgb_ok"][::2]
    assert back["cam/rgb"].dtype == np.uint8 and back["cam/rgb_ok"].shape == (30,) and verify(back) == {}
    np.testing.assert_array_equal(back["cam/rgb_ok"][:], ok)
    np.testing.assert_array_equal(back["cam/rgb"][:], np.where(ok[:, None, None, None], raw["cam/rgb"][::2], 0))
    np.testing.assert_array_equal(back["cam/flag"][:], raw["cam/flag"][::2])
    again = wp.build_pack(tmp_path / "back", tmp_path / "packs", names, **settings)
    one, two = (wp.read_spec(p)["replicas"]["a"]["sha256"] for p in (pack, again))
    assert one == two


def test_one_way_to_say_a_dtype(tmp_path: Path) -> None:
    """A pack is the same whether all variables are named, some, or none."""
    film(tmp_path / "raw", "a", np.random.default_rng(6))
    names = ["cam/rgb", "arm/q"]
    said = ["<f4", {}, {"arm/q": "<f4"}, {"cam/rgb": "<f4", "arm/q": "<f4"}]
    assert len({wp.build_pack(tmp_path / "raw", tmp_path / "packs", names, dtype=d) for d in said}) == 1
    mixed = wp.build_pack(tmp_path / "raw", tmp_path / "packs", names, dtype={"arm/q": "<f8"})
    tensors = wp.map_tensors(wp.replica_path(mixed, "a"))
    assert (tensors["arm/q"].dtype, tensors["cam/rgb"].dtype) == (np.float64, np.float32)
    said = [{"cam/rgb": "|u1"}, {"cam/rgb": np.dtype("u1")}]
    assert len({wp.build_pack(tmp_path / "raw", tmp_path / "packs", names, dtype=d) for d in said}) == 1
    assert wp.build_pack(tmp_path / "raw", tmp_path, names[:1], dtype=np.dtype("u1"))


def test_every_tensor_lies_in_line(tmp_path: Path) -> None:
    """An odd number of short values does not shift the long ones behind them."""
    x = np.arange(45.0).reshape(15, 3)
    write_one(tmp_path / "raw", a=(x, {}), b=(x, {}), c=(x.astype("u1"), {}))
    dtype = {"g/a": "<f4", "g/b": "<f8", "g/c": "|u1"}
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/c", "g/a", "g/b"], dtype=dtype)
    tensors = wp.map_tensors(wp.replica_path(pack, "a"))
    assert all(t.ctypes.data % t.itemsize == 0 for t in tensors.values())
    for name in "abc":
        np.testing.assert_array_equal(tensors[f"g/{name}"], x)


def test_a_mean_that_overflows_both_ways_is_refused(tmp_path: Path) -> None:
    """It is NaN, which would pass for a gap."""
    x = np.tile([1.7e308, 1.7e308, -1.7e308, -1.7e308], 4)
    write_one(tmp_path / "raw", x=(x, {"reduce": "mean"}))
    with pytest.raises(ValueError, match="overflow"), np.errstate(all="ignore"):
        wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"], every=16, average=16, dtype="<f8")


def test_packs_from_before_the_number_was_reset_are_refused(tmp_path: Path) -> None:
    """The first format was called 1 as well, and told one dtype for all."""
    write_one(tmp_path / "raw", x=(np.arange(9.0), {}))
    path = wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"]) / "pack.json"
    spec = json.loads(path.read_text())
    for old in (spec | {"dtype": "<f4"}, {k: v for k, v in spec.items() if k != "dtype"}):
        path.write_text(json.dumps(old))
        with pytest.raises(ValueError, match="earlier format"):
            wp.read_spec(path.parent)


@pytest.mark.parametrize(
    ("names", "options", "reason"),
    [
        (["arm/q"], {"dtype": "|u1"}, "is float64, and only uint8 and booleans fit"),
        (["cam/rgb"], {"dtype": {"cam/rbg": "|u1"}}, "cam/rbg"),
        (["cam/rgb"], {"dtype": {"cam/rgb": "<i4"}}, "dtype"),
        (["cam/rgb"], {"dtype": "|u1", "every": 2, "average": 2}, "a mean does not fit"),
    ],
)
def test_what_bytes_cannot_hold_is_refused(tmp_path: Path, names: list, options: dict, reason: str) -> None:
    """Floats, means and misspelt names say so before a file is written."""
    film(tmp_path / "raw", "a", np.random.default_rng(7), reduce="mean")
    with pytest.raises(ValueError, match=reason):
        wp.build_pack(tmp_path / "raw", tmp_path / "packs", names, **options)
    assert not list((tmp_path / "packs").rglob("*.safetensors"))


def test_a_frame_with_a_hole_is_refused(tmp_path: Path) -> None:
    """Bytes have no NaN: only the count of a step tells that it is missing, so it must be missing as a whole."""
    film(tmp_path / "raw", "a", np.random.default_rng(8), whole=False)
    with pytest.raises(ValueError, match="partly missing.*'<f4'"):
        wp.build_pack(tmp_path / "raw", tmp_path / "packs", ["cam/rgb"], dtype="|u1")
    wp.build_pack(tmp_path / "raw", tmp_path / "packs", ["cam/rgb"])


@pytest.mark.parametrize("options", [{}, {"min_present": 0}, {"pad": True}], ids=["complete", "all", "pad"])
def test_a_mask_is_always_there(tmp_path: Path, options: dict) -> None:
    """A loss that masks runs on a clean pack too; there the mask takes a byte, and cannot be written to."""
    write_raw(tmp_path / "raw", 0, gaps=False)
    write_one(tmp_path / "one", x=(np.arange(80, dtype="u1").reshape(16, 5), {}))
    for raw, names in (("raw", ["fast/pos", "slow/aux"]), ("one", ["g/x"])):
        pack = wp.build_pack(tmp_path / raw, tmp_path, names, every=4, dtype="|u1" if raw == "one" else "<f4")
        batch = wp.Windows(pack, ["a"], 2, 4, **options)[np.arange(3)]
        assert batch.ok.keys() == batch.x.keys() == {*names}
        for name in names:
            assert batch.ok[name].dtype == bool and batch.ok[name].shape == batch.x[name].shape
            assert batch.ok[name].all() and batch.ok[name].base.nbytes == 1 and not batch.ok[name].flags.writeable
        assert batch.copy.tolist() == [0, 0, 0]


# ---- windows over an axis of independent copies


def write_copies(path: Path, seed: int, *, gaps: str = "") -> dict[str, np.ndarray]:
    """Write replicas of 5 and 3 copies: an axis in second and one in third place, bytes, and one shared variable."""
    rng, truth = np.random.default_rng(seed), {}
    for replica, copies, steps in (("a", 5, 40), ("b", 3, 33)):
        shapes = {"x": (steps, copies, 4, 3), "v": (steps, 2, copies), "box": (steps, 3), "seen": (steps, copies, 2)}
        axes = {"x": ("copy", "atom", "xyz"), "v": ("part", "copy"), "box": ("side",), "seen": ("copy", "pixel")}
        with new_replica(path, replica, dt=1, dt_unit="ps") as r:
            group = r.create_group("g")
            for name, shape in shapes.items():
                x, names = rng.normal(size=shape).astype("f4"), ("time", *axes[name])
                x = rng.integers(0, 255, shape, dtype="u1") if name == "seen" else x
                write_array(group, name, x, dimensions=names)
                truth[replica, name] = x.astype("f8")
                if name in gaps.split():
                    ok = rng.random(shape[:1] if name == "seen" else shape) > 0.02
                    ok[10 if name == "seen" else 20] = False  # a step without any, for all copies
                    write_array(group, f"{name}_ok", ok, dimensions=names[: ok.ndim])
                    truth[replica, name][~ok] = np.nan
    return truth


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("need", [0, 0.8, 1])
@pytest.mark.parametrize("gaps", ["", "x", "v seen", "x v box seen"])
def test_windows_over_copies_match_direct_indexing(tmp_path: Path, monkeypatch, gaps: str, need: float, prefetch: bool):
    """A window is one copy at n steps: that of a pack in which each copy was a replica, in the same order."""
    monkeypatch.setattr(wp, "BLOCK", 1000)
    truth, names = write_copies(tmp_path / "raw", 3, gaps=gaps), ["g/x", "g/v", "g/box", "g/seen"]
    pack = wp.build_pack(tmp_path / "raw", tmp_path, names, every=2, dtype={"g/seen": "|u1"})
    w = wp.Windows(pack, ["b", "a"], 3, 4, stride=4, min_present=need, over="copy", prefetch=prefetch)
    want = []
    for r, (replica, copies) in enumerate((("b", 3), ("a", 5))):
        x = {k: truth[replica, k][::2] for k in ("x", "v", "box", "seen")}
        for c in range(copies):
            one = {"x": x["x"][:, c], "v": x["v"][:, :, c], "box": x["box"], "seen": x["seen"][:, c]}
            for s in range(0, len(x["x"]) - 4, 2):
                t = [s, s + 2, s + 4]
                share = [np.isfinite(np.concatenate([v[i].ravel() for v in one.values()])).mean() for i in t]
                if min(share) >= need - 1e-9:
                    want.append((r, c, 2 * s, {k: v[t] for k, v in one.items()}))
    order = np.random.default_rng(0).permutation(len(w))
    got = pickle.loads(pickle.dumps(w))[order]
    want = [want[i] for i in order]
    assert len(w) == len(want) > 0
    assert list(zip(got.replica, got.copy, got.start, strict=True)) == [(r, c, s) for r, c, s, _ in want]
    for name in ("x", "v", "box", "seen"):
        ref = np.stack([x[name] for *_, x in want])
        np.testing.assert_array_equal(got.x[f"g/{name}"], np.nan_to_num(ref), strict=False)
        np.testing.assert_array_equal(got.ok[f"g/{name}"], np.isfinite(ref))


def test_statistics_over_copies_pool_them(tmp_path: Path) -> None:
    """A model that sees one copy at a time is normalised by the mean and spread over all of them."""
    truth, names = write_copies(tmp_path / "raw", 4, gaps="x v"), ["g/x", "g/v", "g/box"]
    pack = wp.build_pack(tmp_path / "raw", tmp_path, names)
    found = wp.statistics(pack, ["a", "b"], over="copy")
    for name, axis in (("x", 1), ("v", 2), ("box", None)):
        x = [truth[r, name] for r in "ab"]
        x = [v if axis is None else np.moveaxis(v, axis, 1).reshape(-1, *np.delete(v.shape, [0, axis])) for v in x]
        x = np.concatenate(x)
        np.testing.assert_allclose(found[f"g/{name}"][0], np.nanmean(x, 0), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(found[f"g/{name}"][1], np.nanstd(x, 0), rtol=1e-5)
    assert wp.statistics(pack, ["a"])["g/x"][0].shape == (5, 4, 3)
    with pytest.raises(ValueError, match="differs in shape"):
        wp.statistics(pack, ["a", "b"])


def test_copies_differ_in_shape_or_do_not_exist(tmp_path: Path) -> None:
    """Padding serves copies of other sizes; an axis that no variable has, or that has two lengths, raises."""
    truth = write_copies(tmp_path / "raw", 5)
    with new_replica(tmp_path / "raw", "big", dt=1, dt_unit="ps") as replica:
        write_array(replica.create_group("g"), "x", np.ones((40, 2, 6, 3)), dimensions=("time", "copy", "atom", "xyz"))
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/x"])
    batch = wp.Windows(pack, ["a", "big"], 2, 1, over="copy", pad=True)
    batch = batch[[0, len(batch) - 1]]
    assert batch.x["g/x"].shape == (2, 2, 6, 3) and batch.copy.tolist() == [0, 1]
    assert batch.ok["g/x"][0, :, :4].all() and not batch.ok["g/x"][0, :, 4:].any() and batch.ok["g/x"][1].all()
    np.testing.assert_array_equal(batch.x["g/x"][0, :, :4], truth["a", "x"][:2, 0])
    for call in (lambda k: wp.Windows(pack, ["a"], 2, 1, over=k), lambda k: wp.statistics(pack, ["a"], over=k)):
        for axis in ("molecule", "time"):
            with pytest.raises(ValueError, match=f"no variable has an axis '{axis}'"):
                call(axis)
    old = json.loads((pack / "pack.json").read_text())
    for entry in old["replicas"].values():
        del entry["axes"]
    (tmp_path / "old").mkdir()
    (tmp_path / "old/pack.json").write_text(json.dumps(old))
    assert len(wp.Windows(tmp_path / "old", ["a"], 2, 1)) == 39  # it serves as before
    with pytest.raises(ValueError, match="build it again"):
        wp.Windows(tmp_path / "old", ["a"], 2, 1, over="copy")
    with new_replica(tmp_path / "two", "a", dt=1, dt_unit="ps") as replica:
        for k in (2, 3):
            write_array(replica.create_group(f"g{k}"), "x", np.ones((9, k)), dimensions=("time", "copy"))
    pack = wp.build_pack(tmp_path / "two", tmp_path, ["g2/x", "g3/x"])
    with pytest.raises(ValueError, match=r"axis 'copy' has the lengths \[2, 3\]"):
        wp.Windows(pack, ["a"], 2, 1, over="copy")


def test_axes_keep_their_names_through_a_pack(tmp_path: Path) -> None:
    """So copies are still copies in what `pack_to_raw` returns, and in a pack of that."""
    write_copies(tmp_path / "raw", 6, gaps="x")
    pack = wp.build_pack(tmp_path / "raw", tmp_path, ["g/x", "g/v"], every=2)
    wp.pack_to_raw(pack, tmp_path / "back")
    again = wp.build_pack(tmp_path / "back", tmp_path / "again", ["g/x", "g/v"], every=2)
    one, two = (wp.Windows(p, ["a", "b"], 2, 2, over="copy", min_present=0) for p in (pack, again))
    one, two = (w[np.arange(len(w))] for w in (one, two))
    for name in one.x:
        np.testing.assert_array_equal(one.x[name], two.x[name])
        np.testing.assert_array_equal(one.ok[name], two.ok[name])


def test_only_what_a_batch_needs_is_asked_from_the_disk() -> None:
    """Of a row that holds many copies, `prefetch` requests the pages of the copy in question."""
    asked = []

    class Watched(mmap.mmap):
        """Memory that tells what is asked of it."""

        def madvise(self, option: int, start: int, length: int) -> None:
            """Note the request instead of passing it on."""
            assert option == mmap.MADV_WILLNEED
            asked.append((start, start + length))

    page, steps = mmap.PAGESIZE, np.array([[2, 5], [3, 6]])
    tensor = np.ndarray((8, 3, page), "|u1", Watched(-1, 4 * page + 8 * 3 * page), offset=4 * page)
    wp.request_rows(tensor, steps)
    assert asked == [((4 + 3 * t) * page, (7 + 3 * t) * page) for t in steps.ravel()]
    asked.clear()
    wp.request_rows(tensor, steps, np.array([2, 0]))
    assert asked == [((4 + 3 * t + c) * page, (5 + 3 * t + c) * page) for t, c in ((2, 2), (5, 2), (3, 0), (6, 0))]
