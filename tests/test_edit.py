"""Check that pieces, copies and derived variables say what the replica they come from says."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr

from malleate.colvar import raw_to_colvar
from malleate.configs import draw_splits
from malleate.edit import cut
from malleate.edit import derive
from malleate.edit import families
from malleate.edit import fingerprint
from malleate.rawstore import archive
from malleate.rawstore import arrays
from malleate.rawstore import new_replica
from malleate.rawstore import open_raw
from malleate.rawstore import read_file
from malleate.rawstore import verify
from malleate.rawstore import write_array
from malleate.rawstore import write_bytes
from malleate.windowpack import build_pack
from malleate.windowpack import pack_to_raw
from malleate.windowpack import Windows

CORE = {"sharding_indexed", "bytes", "blosc", "zstd", "crc32c"}


def with_gaps(rng: np.random.Generator, shape: tuple[int, ...], part: float) -> tuple[np.ndarray, np.ndarray]:
    """Return FP32 values with NaN where a mask of the same shape is false."""
    ok = rng.random(shape) >= part
    return np.where(ok, rng.normal(size=shape), np.nan).astype("f4"), ok


def make(
    raw: Path | zarr.Group, seed: int, *, late: int = 0, gaps: float = 0.1, steps: int = 203, t0: float | None = 7.0
) -> zarr.Group:
    """Write a run with a fast group, one read every 4 steps from step `late`, a file and a static array."""
    rng = np.random.default_rng(seed)
    start = {} if t0 is None else {"t0": t0}
    with new_replica(raw, "run", dt=0.5, dt_unit="ps", system="water", **start) as replica:
        write_bytes(replica.create_group("inputs"), "run.txt", b"as it was")
        write_array(replica.create_group("topology"), "masses", np.arange(5.0), dimensions=("atom",))
        fast = replica.create_group("fast", attributes={"absent_rows": 3})
        slow = replica.create_group("slow", attributes={"every": 4, "offset": late})
        for group, name, shape in ((fast, "pos", (steps, 5, 3)), (slow, "aux", (-((late - steps) // 4), 2))):
            x, ok = with_gaps(rng, shape, gaps)
            write_array(group, name, x, reduce="mean", units="nm")
            if gaps:
                write_array(group, f"{name}_ok", ok)
    return replica


def contents(node: zarr.Group) -> tuple[dict, dict]:
    """Return the attributes of every array and group, by path below the node."""
    found = {k: m.attrs.asdict() for k, m in node.members(max_depth=None)}
    return node.attrs.asdict(), found


@pytest.fixture
def small_shards(monkeypatch) -> None:
    """Make shards of a few steps, so that pieces cross them."""
    monkeypatch.setattr("malleate.rawstore.CHUNK", 400)
    monkeypatch.setattr("malleate.rawstore.SHARD", 1600)


@pytest.mark.usefixtures("small_shards")
@pytest.mark.parametrize("seed", range(16))
def test_a_piece_packs_as_its_parent(tmp_path: Path, seed: int) -> None:
    """The windows of a piece are those of the whole that lie in it, at the same times."""
    rng = np.random.default_rng(100 + seed)
    every, late = int(rng.choice([4, 8])), int(rng.choice([0, 3, 4, 26]))
    average = int(rng.choice([1, 4, every]))
    t0 = 7.0 if seed % 2 else None
    replica = make(tmp_path / "raw", seed, late=late, gaps=float(rng.choice([0, 0.1])), t0=t0)
    start = every * int(rng.integers(0, 12))
    stop = start + late + int(rng.integers(60, 90))
    cut(replica, tmp_path / "raw", {"other": (0, 80), "piece": (start, stop)})
    pack = build_pack(tmp_path / "raw", tmp_path, ["fast/pos", "slow/aux"], every=every, average=average, offset=late)
    whole, part = (Windows(pack, [name], 3, every, min_present=0) for name in ("run", "piece"))
    a, b = (w[np.arange(len(w))] for w in (whole, part))
    last = a.start + 2 * every + average  # the first step after those that the window used
    inside = (a.start >= start + late) & (last <= stop)
    np.testing.assert_array_equal(b.start + start, a.start[inside])
    assert len(b.start) > 3
    for name in a.x:
        np.testing.assert_array_equal(b.x[name], a.x[name][inside])
        np.testing.assert_array_equal(b.ok[name], a.ok[name][inside])
    piece = zarr.open_group(tmp_path / "raw", mode="r")["piece"]
    assert piece.attrs.get("t0", 0.0) == (t0 or 0.0) + start * 0.5
    assert piece.attrs["cut_from"] == {
        "replica": "run",
        "run": "run",
        "steps": [start, stop],
        "fingerprint": fingerprint(replica),
    }
    assert "absent_rows" not in piece["fast"].attrs
    assert read_file(piece["inputs/run.txt"]) == b"as it was"


@pytest.mark.parametrize("portable", [False, True])
def test_a_copy_is_the_same_replica(tmp_path: Path, portable: bool) -> None:
    """A copy keeps every seal, attribute and pack; a portable one holds common codecs only."""
    replica = make(tmp_path / "raw", 0, late=8)
    cut(replica, tmp_path / "copy", {"run": (0, None)}, portable=portable)
    copy = zarr.open_group(tmp_path / "copy", mode="r")["run"]
    assert verify(copy) == {} and contents(copy) == contents(replica)
    packs = [build_pack(tmp_path / raw, tmp_path, ["fast/pos"], every=2) for raw in ("raw", "copy")]
    assert packs[0] == packs[1]

    def names(node: object) -> set[str]:
        """Collect the names of all codecs, at any depth."""
        nested = node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
        own = {node["name"]} if isinstance(node, dict) and "name" in node else set()
        return own.union(*map(names, nested))

    used = [
        json.loads(f.read_text())["codecs"] for f in (tmp_path / "copy").rglob("zarr.json") if "codecs" in f.read_text()
    ]
    assert (names(used) <= CORE) == portable


def test_damage_to_a_portable_copy_is_seen(tmp_path: Path) -> None:
    """One flipped bit in the values raises, as it does in our own codec."""
    cut(make(tmp_path / "raw", 0), tmp_path / "copy", {"run": (0, None)}, portable=True)
    (file,) = (f for f in (tmp_path / "copy/run/fast/pos/c").rglob("*") if f.is_file())
    data = bytearray(file.read_bytes())
    data[len(data) // 2] ^= 8
    file.write_bytes(data)
    copy = zarr.open_group(tmp_path / "copy", mode="r")
    assert list(verify(copy)) == ["run/fast/pos"]
    with pytest.raises(ValueError, match="checksum"):  # any reader sees it, also without the seal
        copy["run/fast/pos"][:]


@pytest.mark.parametrize(
    ("pieces", "reason"),
    [
        ({"a": (0, 8), "b": (2, 50)}, "multiple of 4"),
        ({"a": (0, 8), "b": (8, 8)}, "not within"),
        ({"a": (0, 8), "b": (0, 204)}, "not within"),
        ({"a": (0, 40), "run": (0, 40)}, "already in the store"),
    ],
)
def test_impossible_cuts_leave_nothing(tmp_path: Path, pieces: dict, reason: str) -> None:
    """A cut that cannot be made whole says why, and removes the pieces already begun."""
    replica = make(tmp_path / "raw", 0, late=24)
    with pytest.raises((ValueError, FileExistsError), match=reason):
        cut(replica, tmp_path / "raw", pieces)
    replica.update_attributes({"complete": False})
    with pytest.raises(ValueError, match="unfinished"):
        cut(replica, tmp_path / "raw", {"a": (0, None)})
    assert [*zarr.open_group(tmp_path / "raw").group_keys()] == ["run"]


def flip(replica: zarr.Group, path: str) -> None:
    """Change one value of a sealed array through Zarr, which keeps its checksums right."""
    writable = replica[path]
    values = writable[:]
    values.flat[-1] = 1.5
    writable[:] = values


def test_damage_is_not_cut_or_derived(tmp_path: Path) -> None:
    """An array that no longer matches its seal stops both, and neither leaves a trace."""
    replica = make(tmp_path / "raw", 0, gaps=0)
    flip(replica, "fast/pos")
    with pytest.raises(ValueError, match="differ from what was sealed"):
        cut(replica, tmp_path / "raw", {"a": (0, 8), "b": (100, None)})
    with pytest.raises(ValueError, match="differ from what was sealed"):
        derive(replica, "fast/norm", lambda x: np.linalg.norm(x, axis=2), ["fast/pos"])
    assert [*zarr.open_group(tmp_path / "raw").group_keys()] == ["run"]
    assert "fast/norm" not in replica


@pytest.mark.parametrize("block", [1, 700, 1 << 25])
@pytest.mark.parametrize("gaps", [0, 0.1])
def test_derived_values_equal_a_direct_computation(tmp_path: Path, monkeypatch, block: int, gaps: float) -> None:
    """Results do not depend on the blocks, and a gap in any input is a gap in the result."""
    replica = make(tmp_path / "raw", 1, gaps=gaps)
    pos = replica["fast/pos"][:]
    origin, _ = with_gaps(np.random.default_rng(9), (203, 3), gaps)
    write_array(replica["fast"], "origin", origin)
    if gaps:
        write_array(replica["fast"], "origin_ok", np.isfinite(origin))
    monkeypatch.setattr("malleate.edit.BLOCK", block)

    def distance(x: np.ndarray, o: np.ndarray) -> np.ndarray:
        """Return the distance of each atom from a moving origin."""
        return np.linalg.norm(x - o[:, None], axis=2)

    derive(replica, "fast/distance", distance, ["fast/pos", "fast/origin"], units="nm")
    want = distance(pos, origin)
    np.testing.assert_array_equal(replica["fast/distance"][:], want)
    near = lambda x, o: distance(x, o) < 1.5
    derive(replica, "fast/near", near, ["fast/pos", "fast/origin"])
    whole = np.isfinite(want).all(1)
    np.testing.assert_array_equal(replica["fast/near"][:][whole], near(pos, origin)[whole])
    if gaps:
        np.testing.assert_array_equal(replica["fast/distance_ok"][:], np.isfinite(want))
        np.testing.assert_array_equal(replica["fast/near_ok"][:], np.repeat(whole[:, None], 5, 1))
    else:
        assert "fast/distance_ok" not in replica
    seals = {v: replica[v].attrs["sha256"] for v in ("fast/pos", "fast/origin")}
    assert replica["fast/distance"].attrs["derived_from"] == seals and verify(replica) == {}


@pytest.mark.parametrize(
    "mixes",
    [
        lambda x: x - np.nanmean(x, 0),
        lambda x: np.nan_to_num(x).cumsum(0),
        lambda x: np.gradient(x, axis=0),
        lambda x: x[::-1],
        lambda x: np.nan_to_num(np.diff(x, axis=0, append=x[-1:])),
        lambda x: np.nan_to_num(np.diff(x, axis=0, prepend=x[:1])),
        lambda x: x - len(x),
        lambda x: x + 1e-5 * np.nan_to_num(np.concatenate([x[:1], x[:-1]])),
        lambda x: x + 1e-5 * np.nan_to_num(np.concatenate([x[1:], x[-1:]])),
    ],
    ids=["centre", "sum", "difference", "reverse", "next", "previous", "length", "faint previous", "faint next"],
)
@pytest.mark.parametrize("block", [1, 1 << 25])
def test_functions_that_mix_steps_are_refused(tmp_path: Path, monkeypatch, mixes, block: int) -> None:
    """Their result would change with the size of the blocks, also if a step fills one."""
    monkeypatch.setattr("malleate.edit.BLOCK", block)
    replica = make(tmp_path / "raw", 2, gaps=0)
    with pytest.raises(ValueError, match="depend on their neighbours"):
        derive(replica, "fast/y", mixes, ["fast/pos"])


@pytest.mark.parametrize(
    ("name", "function", "inputs", "reason"),
    [
        ("fast/pos", lambda x: x, ["fast/pos"], "already in"),
        ("slow/y", lambda x: x, ["fast/pos"], "another clock"),
        ("new/y", lambda x, y: x, ["fast/pos", "slow/aux"], "do not share a clock"),
        ("new/y", lambda x: x[:-1], ["fast/pos"], "returned shape"),
        ("new/y", lambda x: np.log(-np.abs(x)), ["fast/pos"], "not finite"),
        ("new/y", lambda m: m, ["topology/masses"], "do not share a clock"),
    ],
)
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_failed_derivations_leave_the_replica_alone(tmp_path: Path, name, function, inputs, reason) -> None:
    """Whatever goes wrong, a finished replica stays finished, with the arrays it had."""
    replica = make(tmp_path / "raw", 3, gaps=0)
    before = contents(replica)
    with pytest.raises((ValueError, FileExistsError), match=reason):
        derive(replica, name, function, inputs)
    assert contents(replica) == before


def test_what_a_killed_derivation_leaves_is_replaced_on_purpose(tmp_path: Path) -> None:
    """An unsealed array blocks its name, and never passes for data."""
    replica = make(tmp_path / "raw", 4, gaps=0)
    replica["fast"].create_array("y", shape=(203, 5, 3), dtype="f4", chunks=(203, 5, 3))
    with pytest.raises(FileExistsError, match="replace_unfinished"):
        derive(replica, "fast/y", lambda x: x + 1, ["fast/pos"])
    derive(replica, "fast/y", lambda x: x + 1, ["fast/pos"], replace_unfinished=True)
    np.testing.assert_array_equal(replica["fast/y"][:], replica["fast/pos"][:] + 1)
    assert all("sha256" in a.attrs for a in arrays(replica))


def test_channels_can_be_chosen(tmp_path: Path) -> None:
    """Fewer atoms fit beside all of them, although both have an axis of atoms."""
    replica = make(tmp_path / "raw", 5)
    derive(replica, "fast/heavy", lambda x: x[:, [0, 3]], ["fast/pos"], dimensions=("time", "heavy", "xyz"))
    np.testing.assert_array_equal(replica["fast/heavy"][:], replica["fast/pos"][:][:, [0, 3]])
    assert replica["fast/heavy_ok"].metadata.dimension_names == ("time", "heavy", "xyz")
    with pytest.raises(ValueError, match="use another group, or pass `dimensions`"):
        derive(replica, "fast/first", lambda x: x[:, :1], ["fast/pos"], dimensions=("time", "heavy", "xyz"))
    assert "fast/first" not in replica


def test_a_diverging_function_is_not_a_gap(tmp_path: Path) -> None:
    """A result that is not finite raises where every input was read, also if other steps have gaps."""
    replica = make(tmp_path / "raw", 6)
    complete = np.flatnonzero(replica["fast/pos_ok"][:].all((1, 2)))
    pole = float(replica["fast/pos"][int(complete[0]), 0, 0])
    with pytest.raises(ValueError, match=f"1 readings are not finite, first at step {complete[0]}"):
        derive(replica, "fast/y", lambda x: np.where(x == np.float32(pole), np.nan, x), ["fast/pos"])
    assert "fast/y" not in replica


def test_functions_may_change_their_input(tmp_path: Path) -> None:
    """A function that works in place gives what it says, in every block."""
    replica = make(tmp_path / "raw", 7, gaps=0)

    def double(x: np.ndarray) -> np.ndarray:
        """Double the array it was given."""
        x *= 2
        return x

    derive(replica, "fast/double", double, ["fast/pos"])
    np.testing.assert_array_equal(replica["fast/double"][:], 2 * replica["fast/pos"][:])


def test_arrays_at_the_top_masks_with_fewer_axes_and_pieces_of_pieces(tmp_path: Path) -> None:
    """All keep their rows, and a piece of a piece knows the run it comes from."""
    x = np.arange(120.0).reshape(20, 2, 3)
    ok = np.arange(40).reshape(20, 2) % 7 > 0
    with new_replica(tmp_path / "raw", "run", dt=1, dt_unit="s") as replica:
        write_array(replica, "x", np.where(ok[..., None], x, np.nan))
        write_array(replica, "x_ok", ok)
    root = zarr.open_group(tmp_path / "raw")
    cut(replica, root, {"p": (4, 18)})
    cut(root["p"], root, {"pp": (2, 9)})
    np.testing.assert_array_equal(root["pp/x_ok"][:], ok[6:13])
    np.testing.assert_array_equal(root["pp/x"][:], replica["x"][6:13])
    assert root["pp"].attrs["t0"] == 6 and root["pp"].attrs["cut_from"]["run"] == "run"


def test_a_group_without_a_step_in_a_piece_is_left_out(tmp_path: Path) -> None:
    """The last state of an episode, in a group of its own, belongs to its last piece only."""
    with new_replica(tmp_path / "raw", "run", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("steps"), "x", np.arange(10.0))
        write_array(replica.create_group("last", attributes={"offset": 10}), "x", np.array([99.0]))
    cut(replica, tmp_path / "raw", {"a": (0, 6), "b": (np.int64(6), None)})
    root = zarr.open_group(tmp_path / "raw")
    assert "last" not in root["a"] and root["b/last/x"][:].tolist() == [99] and root["b/last"].attrs["offset"] == 4
    assert verify(root) == {}


def test_no_split_divides_a_run_from_its_pieces(tmp_path: Path) -> None:
    """In a store that holds runs, pieces and copies, those with steps in common stay together."""
    raw = zarr.open_group(tmp_path / "raw", mode="a")
    for k in range(8):
        with new_replica(raw, f"r{k}", dt=1, dt_unit="s") as replica:
            write_array(replica, "x", np.arange(9.0))
        cut(replica, raw, {f"r{k}-a": (0, 6), f"other{k}": (3, None), f"copy{k}": (0, None)})
        cut(raw[f"r{k}-a"], raw, {f"piece{k}": (1, 3)})
    for seed in range(20):
        splits = draw_splits(raw.group_keys(), np.random.default_rng(seed), eval=0.2, test=0.2, family=families(raw))
        runs = [
            {name.strip("-abcdefghijklmnopqrstuvwxyz") for name in part}
            for part in (splits.train, splits.eval, splits.test)
        ]
        assert sum(map(len, runs)) == 8 and len(set.union(*runs)) == 8


def test_functions_may_reuse_their_output(tmp_path: Path) -> None:
    """A result in a buffer that the next call overwrites is copied in time."""
    replica = make(tmp_path / "raw", 8, gaps=0)
    buffer = np.empty((203, 5, 3), "f4")
    derive(replica, "fast/y", lambda x: np.multiply(x, 2, out=buffer[: len(x)]), ["fast/pos"])
    np.testing.assert_array_equal(replica["fast/y"][:], 2 * replica["fast/pos"][:])


@pytest.mark.parametrize(
    ("late", "swing"),
    [(False, 0), (True, 0), (False, 1e5)],
    ids=["beside a large channel", "after a rest", "beside one that varies much"],
)
def test_mixed_steps_show_in_small_channels_and_late(tmp_path: Path, monkeypatch, late: bool, swing: float) -> None:
    """A pressure of 1e5 beside it, or a start at rest, does not hide a mean over time."""
    monkeypatch.setattr("malleate.edit.BLOCK", 400)
    x = np.stack([np.full(100, 1e5), np.random.default_rng(0).normal(size=100)], 1)
    x[:, 0] += swing * np.sin(np.arange(100))
    if late:
        x[:60, 1] = 0
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", x)
    with pytest.raises(ValueError, match="depend on their neighbours"):
        derive(replica, "g/y", lambda x: x - [0, 1] * x.mean(0), ["g/x"])


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_infinity_is_never_a_gap(tmp_path: Path) -> None:
    """1/0 raises also where another channel of the same step is missing."""
    x, ok = np.array([[1.0, 2], [0, np.nan], [4, 5]]), np.array([[True, True], [True, False], [True, True]])
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", x)
        write_array(replica["g"], "x_ok", ok)
    with pytest.raises(ValueError, match="1 readings are not finite, first at step 1"):
        derive(replica, "g/y", lambda x: 1 / x, ["g/x"])


def test_new_groups_get_the_clock_and_the_list(tmp_path: Path) -> None:
    """A variable in a group of its own runs on the clock of its inputs, and two handles list both of theirs."""
    make(tmp_path / "raw", 9, late=8)
    one, two = (zarr.open_group(tmp_path / "raw")["run"] for _ in range(2))
    derive(one, "new/deep/sum", lambda x: x.sum(1), ["slow/aux"])
    derive(two, "slow/twice", lambda x: 2 * x, ["slow/aux"])
    now = zarr.open_group(tmp_path / "raw")["run"]
    assert now["new/deep"].attrs.asdict() == {"every": 4, "offset": 8}
    listed = set(now.attrs["arrays"])
    assert {"new/deep/sum", "new/deep/sum_ok", "slow/twice", "slow/twice_ok"} <= listed
    del now["slow/twice_ok"]
    assert verify(now) == {"run/slow/twice_ok": "missing"}
    before = contents(now)
    with pytest.raises(ValueError, match="returned shape"):
        derive(now, "more/deep/y", lambda x: x[1:], ["slow/aux"])
    assert contents(now) == before and "more" not in now


def test_a_lost_mask_stops_all_that_read_it(tmp_path: Path) -> None:
    """Gaps in integers are stored as 0, which passes for a reading once the mask is gone."""
    replica = make(tmp_path / "raw", 10)
    del replica["fast/pos_ok"]
    with pytest.raises(ValueError, match="has lost .'fast/pos_ok'"):
        cut(replica, tmp_path / "new", {"a": (0, None)})
    with pytest.raises(ValueError, match="fast/pos_ok is lost"):
        derive(replica, "fast/y", lambda x: x, ["fast/pos"])
    with pytest.raises(ValueError, match="fast/pos_ok is lost"):
        raw_to_colvar(replica, tmp_path / "C", ["fast/pos"])
    assert not (tmp_path / "C").exists() and not list((tmp_path / "new").glob("*/zarr.json"))


@pytest.mark.parametrize(
    ("dtype", "middle", "mixes"),
    [
        ("f2", 3, lambda x: np.diff(x, axis=0, prepend=x[:1])),
        ("f2", 3, lambda x: (np.cumsum(x, 0, dtype="f8") / 100).astype("f2")),
        ("f4", 101325, lambda x: np.broadcast_to(x.mean(0, dtype="f8"), x.shape).astype("f4")),
    ],
    ids=["FP16 differences", "FP16 sum", "FP32 mean of a pressure"],
)
def test_mixed_steps_show_in_every_precision(tmp_path: Path, monkeypatch, dtype: str, middle: float, mixes) -> None:
    """Few digits, or an offset that takes most of them, do not excuse a function that mixes steps."""
    count, block = (150_000, 1 << 18) if dtype == "f2" else (6000, 1 << 12)  # a sum in FP16 ends at 65504
    monkeypatch.setattr("malleate.edit.BLOCK", block)
    drift = 5 * np.sin(np.arange(count) / 400) if middle > 3 else np.zeros(count)
    x = (np.random.default_rng(0).normal(size=(count, 2)) + middle + drift[:, None]).astype(dtype)
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", x)
    with pytest.raises(ValueError, match="depend on their neighbours"):
        derive(replica, "g/y", mixes, ["g/x"])


def test_rounding_is_no_mixing_of_steps(tmp_path: Path, monkeypatch) -> None:
    """A channel that is 0 but for rounding, which differs with the number of rows, is an honest result."""
    replica = make(tmp_path / "raw", 11, gaps=0)
    monkeypatch.setattr("malleate.edit.BLOCK", 67 * 5 * 3 * 4)  # two steps in the last block

    def rounded(x: np.ndarray) -> np.ndarray:
        """Round as a matrix product does, whose inner blocks depend on the number of rows."""
        noise = np.random.default_rng(len(x)).normal(size=len(x)) * 1e-6
        return np.stack([x[:, 0, 0], noise], 1).astype("f4")

    derive(replica, "fast/y", rounded, ["fast/pos"])


def writable(raw: Path) -> zarr.Group:
    """Open the run as it is on disk now, whatever consolidated metadata say."""
    return zarr.open_group(raw, use_consolidated=False)["run"]


def test_other_handles_lose_nothing(tmp_path: Path) -> None:
    """What was noted through another handle stays, and a handle that zarr opened by old metadata sees all."""
    make(tmp_path / "raw", 12)
    zarr.consolidate_metadata(tmp_path / "raw")
    old, new = zarr.open_group(tmp_path / "raw")["run"], writable(tmp_path / "raw")
    derive(new, "fast/a", lambda x: 2 * x, ["fast/pos"])
    new.attrs["quality"] = "bad: sensor 3 loose"
    derive(old, "fast/b", lambda x: 2 * x, ["fast/pos"])
    twice = derive(old, "fast/of_a", lambda x: 2 * x, ["fast/a"])  # which the old listing does not hold
    old.attrs["seen"] = True  # and Zarr writes the old listing into the replica
    now = open_raw(tmp_path / "raw")["run"]
    assert {"fast/a", "fast/a_ok", "fast/b", "fast/b_ok"} <= {*now.attrs["arrays"]}
    np.testing.assert_array_equal(twice[:], 4 * now["fast/pos"][:])
    assert verify(now) == verify(zarr.open_group(tmp_path / "raw")) == {}
    cut(old, tmp_path / "new", {"copy": (0, None)})
    assert "b" in open_raw(tmp_path / "new")["copy/fast"]
    build_pack(tmp_path / "raw", tmp_path, ["fast/a", "fast/b"])
    before = contents(writable(tmp_path / "raw"))
    with pytest.raises(ValueError, match="returned shape"):
        derive(old, "fast/c", lambda x: x[1:], ["fast/pos"])
    assert contents(open_raw(tmp_path / "raw")["run"]) == before


def test_notes_through_a_fresh_handle_survive_a_derivation(tmp_path: Path) -> None:
    """An older handle writes its list of arrays, and not all that it remembers."""
    old = make(tmp_path / "raw", 13)
    writable(tmp_path / "raw").attrs["quality"] = "bad: sensor 3 loose"
    derive(old, "fast/b", lambda x: 2 * x, ["fast/pos"])
    assert writable(tmp_path / "raw").attrs["quality"] == "bad: sensor 3 loose"


def test_the_list_follows_what_became_of_a_variable(tmp_path: Path, monkeypatch) -> None:
    """A failure does not hide a loss, and a mask that is needed no more is not missed."""
    replica = make(tmp_path / "raw", 14)
    derive(replica, "fast/y", lambda x: 2 * x, ["fast/pos"])
    for name in ("fast/y", "fast/y_ok"):
        del replica[name]
    with pytest.raises(ZeroDivisionError):
        derive(replica, "fast/y", lambda x: 1 / 0, ["fast/pos"])
    assert verify(replica) == {"run/fast/y": "missing", "run/fast/y_ok": "missing"}
    derive(replica, "fast/y", np.nan_to_num, ["fast/pos"])
    assert verify(replica) == {}
    with monkeypatch.context() as patch:  # killed after the names were listed
        patch.setattr("malleate.rawstore.SeriesWriter.close", lambda self: os._exit(9))
        if (child := os.fork()) == 0:
            derive(replica, "fast/z", lambda x: 2 * x, ["fast/pos"])
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 9
    now = writable(tmp_path / "raw")
    assert "fast/z_ok" in now.attrs["arrays"]
    assert "not sealed" in verify(now)["run/fast/z"]
    with pytest.raises(ZeroDivisionError):
        derive(now, "fast/z", lambda x: 1 / 0, ["fast/pos"], replace_unfinished=True)
    assert verify(now) == {}  # it never was there
    derive(now, "fast/z", np.nan_to_num, ["fast/pos"])
    assert verify(now) == {}


def test_families_survive_a_pack(tmp_path: Path) -> None:
    """Pieces made coarser through a pack still know their run."""
    replica = make(tmp_path / "raw", 15, gaps=0)
    cut(replica, tmp_path / "pieces", {"a": (0, 80), "b": (40, 120)})
    pack_to_raw(build_pack(tmp_path / "pieces", tmp_path, ["fast/pos"], every=2), tmp_path / "coarse")
    assert {families(open_raw(tmp_path / "coarse"))(name) for name in "ab"} == {"run"}


@pytest.mark.parametrize(
    "mixes",
    [
        lambda t, p: np.stack([t - t[0], p], 1).astype("f4"),
        lambda t, p: np.stack([t * 0, p - p.mean(dtype="f8")], 1).astype("f4"),
    ],
    ids=["time since the block began", "pressure less its mean"],
)
def test_a_large_input_does_not_excuse_mixing(tmp_path: Path, monkeypatch, mixes) -> None:
    """Unix time counts in 1e9 s, and an FP32 result cannot tell 100 s there: that is no measure of its rounding."""
    monkeypatch.setattr("malleate.edit.BLOCK", 1 << 12)
    pressure = 101325 + 0.02 * np.sin(np.arange(6000) / 400) + 0.01 * np.random.default_rng(0).normal(size=6000)
    with new_replica(tmp_path / "raw", "a", dt=10, dt_unit="ms") as replica:
        group = replica.create_group("g")
        write_array(group, "unix", 1.8e9 + 0.01 * np.arange(6000))
        write_array(group, "p", pressure)
    with pytest.raises(ValueError, match="depend on their neighbours"):
        derive(replica, "g/y", mixes, ["g/unix", "g/p"])


def test_older_handles_know_of_no_loss(tmp_path: Path) -> None:
    """What was derived and lost since a handle was opened is missed by it, too."""
    make(tmp_path / "raw", 16)
    zarr.consolidate_metadata(tmp_path / "raw")
    plain, old = writable(tmp_path / "raw"), zarr.open_group(tmp_path / "raw")["run"]
    derive(writable(tmp_path / "raw"), "fast/y", lambda x: 2 * x, ["fast/pos"])
    shutil.rmtree(tmp_path / "raw/run/fast/y")
    shutil.rmtree(tmp_path / "raw/run/fast/y_ok")
    lost = {"run/fast/y": "missing", "run/fast/y_ok": "missing"}
    with pytest.raises(ZeroDivisionError):
        derive(plain, "fast/y", lambda x: 1 / 0, ["fast/pos"])
    assert verify(old) == verify(writable(tmp_path / "raw")) == lost


def test_a_failure_leaves_nothing_in_a_group_with_an_old_listing(tmp_path: Path, monkeypatch) -> None:
    """Zarr writes one into a group when an attribute is set through a handle that was opened by it."""
    make(tmp_path / "raw", 17)
    zarr.consolidate_metadata(tmp_path / "raw")
    zarr.open_group(tmp_path / "raw")["run"]["fast"].attrs["note"] = "x"
    before = verify(writable(tmp_path / "raw"))
    monkeypatch.setattr("malleate.edit.BLOCK", 1000)
    begun = tmp_path / "raw/run/fast/y"
    with pytest.raises(ZeroDivisionError):  # once a part of it is written
        derive(writable(tmp_path / "raw"), "fast/y", lambda x: 1 / 0 if begun.exists() else 2 * x, ["fast/pos"])
    assert not list((tmp_path / "raw/run/fast").glob("y*")) and before == verify(writable(tmp_path / "raw")) == {}


def test_pieces_of_a_replica_opened_by_itself_know_its_name(tmp_path: Path) -> None:
    """`zarr.open_group("raw/run")` has no name of its own, but its store has."""
    make(tmp_path / "raw", 18, gaps=0)
    alone = zarr.open_group(tmp_path / "raw/run")
    cut(alone, tmp_path / "pieces", {"a": (0, 80), "b": (40, 120)})
    pack_to_raw(build_pack(tmp_path / "pieces", tmp_path, ["fast/pos"]), tmp_path / "back")
    for raw in ("pieces", "back"):
        assert {families(open_raw(tmp_path / raw))(name) for name in "ab"} == {"run"}


@pytest.mark.parametrize("unit", [1, 1e3, 1e9], ids=["s", "ms", "ns"])
@pytest.mark.parametrize(
    "mixes",
    [
        lambda t, w: w - w.mean(0),
        lambda t, w: w.cumsum(0),
        lambda t, w: np.gradient(w, axis=0),
        lambda t, w: np.diff(w, axis=0, append=w[-1:]),
        lambda t, w: (w - w.mean(0)) / w.std(0),
        lambda t, w: w + 0.01 * np.arange(len(w))[:, None],
        lambda t, w: w / len(w),
    ],
    ids=["centre", "sum", "difference", "next", "standardise", "place", "length"],
)
def test_fine_time_stamps_do_not_excuse_mixing(tmp_path: Path, monkeypatch, unit: float, mixes) -> None:
    """A clock in ns varies by 1e12 within minutes, and says nothing about how a rotation rate is rounded."""
    monkeypatch.setattr("malleate.edit.BLOCK", 1 << 14)
    rng = np.random.default_rng(0)
    with new_replica(tmp_path / "raw", "a", dt=5, dt_unit="ms") as replica:
        group = replica.create_group("imu")
        write_array(group, "t", (0.005 * unit * np.arange(6000)).astype("i8" if unit > 1 else "f8"))
        write_array(group, "w", rng.normal(size=(6000, 4)))
    with pytest.raises(ValueError, match="depend on their neighbours"):
        derive(replica, "imu/y", lambda t, w: mixes(t, w).astype("f4"), ["imu/t", "imu/w"])


@pytest.mark.parametrize("name", ["trial (1)", "run>", "a.b", "run"])
def test_a_store_of_its_own_keeps_its_name(tmp_path: Path, monkeypatch, name: str) -> None:
    """However it was opened, its pieces belong to the replica that others know by that name."""
    x = np.arange(20.0)
    with new_replica(tmp_path / "raw", name, dt=1, dt_unit="s") as replica:
        write_array(replica, "x", x)
    (tmp_path / "link").symlink_to(tmp_path / "raw" / name)
    monkeypatch.chdir(tmp_path / "raw" / name)
    for k, path in enumerate([tmp_path / "raw" / name, f"../{name}/", "."]):
        cut(zarr.open_group(path), tmp_path / "pieces", {f"p{k}": (0, 10)})
    with pytest.raises(ValueError, match="open it through its store"):  # known as `link`, or by its own name?
        cut(zarr.open_group(tmp_path / "link"), tmp_path / "pieces", {"link": (0, 10)})
    archive(tmp_path / "raw" / name, tmp_path / f"{name}.zip")
    cut(open_raw(tmp_path / f"{name}.zip"), tmp_path / "pieces", {"zip": (0, 10)})
    root = open_raw(tmp_path / "pieces")
    assert {families(root)(piece) for piece in root.group_keys()} == {name}


def test_families_know_replicas_written_since(tmp_path: Path) -> None:
    """A handle opened by old metadata tells of those too."""
    make(tmp_path / "raw", 19)
    zarr.consolidate_metadata(tmp_path / "raw")
    old = zarr.open_group(tmp_path / "raw")
    cut(writable(tmp_path / "raw"), tmp_path / "raw", {"piece": (0, 40)})
    assert families(old)("piece") == "run"


def test_a_function_need_not_repeat_itself_to_the_last_digit(tmp_path: Path) -> None:
    """Sums by index on a GPU are taken in any order, so two calls on one block differ in rounding."""
    replica, rng = make(tmp_path / "raw", 20, gaps=0), np.random.default_rng(0)
    derive(
        replica,
        "fast/y",
        lambda x: np.stack([x[:, 0, 0], rng.normal(size=len(x)) * 1e-6], 1).astype("f4"),
        ["fast/pos"],
    )
    with pytest.raises(ValueError, match="depend on their neighbours"):
        derive(replica, "fast/z", lambda x: x - x.mean(0) + rng.normal(size=x.shape) * 1e-6, ["fast/pos"])


def test_a_short_last_block_is_not_held_against_a_function(tmp_path: Path, monkeypatch) -> None:
    """Two steps at rest tell nothing of how sums that cancel are rounded."""
    monkeypatch.setattr("malleate.edit.BLOCK", 100 * 2 * 4)
    x = np.stack([5 * np.sin(np.arange(202)), np.ones(202)], 1).astype("f4")
    x[-2:] = 3
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", x)

    def rounded(x: np.ndarray) -> np.ndarray:
        """Give 0 but for rounding, which goes by the number of rows."""
        return (np.random.default_rng(len(x)).normal(size=(len(x), 1)) * 1e-6).astype("f4")

    derive(replica, "g/y", rounded, ["g/x"])


def test_runs_that_continue_one_another_are_one_family(tmp_path: Path) -> None:
    """The parts of a run stay together, wherever their pieces and packs go, and whichever part is there."""
    raw = zarr.open_group(tmp_path / "raw", mode="a")
    for run in "ab":
        for k in range(3):
            before = {"continues": f"{run}{k - 1}"} if k else {}
            with new_replica(raw, f"{run}{k}", dt=1, dt_unit="s", t0=9 * k, **before) as replica:
                write_array(replica.create_group("g"), "x", np.arange(9.0))
            cut(replica, tmp_path / "pieces", {f"{run}{k}-early": (0, 4), f"{run}{k}-late": (5, None)})
            cut(zarr.open_group(tmp_path / f"raw/{run}{k}"), tmp_path / "alone", {f"{run}{k}": (0, 4)})
    assert raw["a2"].attrs["continues"] == {"replica": "a1", "run": "a0"}
    for run in "ab":  # a store that lacks the middle part, and one that lacks the first
        cut(raw[f"{run}0"], tmp_path / "ends", {f"{run}0-x": (0, 4)})
        cut(raw[f"{run}2"], tmp_path / "ends", {f"{run}2-x": (0, 4)})
    pack_to_raw(build_pack(raw, tmp_path / "packs", ["g/x"]), tmp_path / "back")
    pack_to_raw(build_pack(tmp_path / "pieces", tmp_path / "packs", ["g/x"], every=2), tmp_path / "coarse")
    for name in ("raw", "pieces", "alone", "ends", "back", "coarse"):
        root = open_raw(tmp_path / name)
        assert {(k[0], families(root)(k)) for k in root.group_keys()} == {("a", "a0"), ("b", "b0")}, name


def test_a_note_made_by_hand_counts_as_well(tmp_path: Path) -> None:
    """`continues` was an attribute like any other before it had a meaning; the parts may come in any order."""
    raw = zarr.open_group(tmp_path / "raw", mode="a")
    for name, attributes in {"z": {}, "m": {"continues": "z"}, "c": {}, "other": {"continues": True}}.items():
        with new_replica(raw, name, dt=1, dt_unit="s") as replica:
            write_array(replica, "x", np.arange(9.0))
        replica.update_attributes(attributes)
    zarr.open_group(tmp_path / "raw")["c"].update_attributes({"continues": "m"})
    cut(zarr.open_group(tmp_path / "raw")["c"], raw, {"piece": (0, 4)})
    family = families(raw)
    assert {family(k) for k in ("z", "m", "c", "piece")} == {"z"} and family("other") == "other"
    zarr.open_group(tmp_path / "raw")["z"].update_attributes({"continues": "c"})  # a circle is one family, and ends
    assert len({families(raw)(k) for k in ("z", "m", "c", "piece")}) == 1
