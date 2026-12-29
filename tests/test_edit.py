"""Check that pieces, copies and derived variables say what the replica they come from says."""

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from malleate.edit import cut
from malleate.edit import derive
from malleate.edit import fingerprint
from malleate.rawstore import arrays
from malleate.rawstore import new_replica
from malleate.rawstore import read_file
from malleate.rawstore import verify
from malleate.rawstore import write_array
from malleate.rawstore import write_bytes
from malleate.windowpack import build_pack
from malleate.windowpack import Windows

CORE = {"sharding_indexed", "bytes", "blosc", "zstd", "crc32c"}


def with_gaps(rng: np.random.Generator, shape: tuple[int, ...], part: float) -> tuple[np.ndarray, np.ndarray]:
    """Return FP32 values with NaN where a mask of the same shape is false."""
    ok = rng.random(shape) >= part
    return np.where(ok, rng.normal(size=shape), np.nan).astype("f4"), ok


def make(raw: Path | zarr.Group, seed: int, *, late: int = 0, gaps: float = 0.1, steps: int = 203) -> zarr.Group:
    """Write a run with a fast group, one read every 4 steps from step `late`, a file and a static array."""
    rng = np.random.default_rng(seed)
    with new_replica(raw, "run", dt=0.5, dt_unit="ps", t0=7.0, system="water") as replica:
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
    every, late = int(rng.choice([4, 8])), int(rng.choice([0, 4, 24]))
    average = int(rng.choice([1, 4, every]))
    replica = make(tmp_path / "raw", seed, late=late, gaps=float(rng.choice([0, 0.1])))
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
        if a.ok is not None:
            np.testing.assert_array_equal(b.ok[name], a.ok[name][inside])
    piece = zarr.open_group(tmp_path / "raw", mode="r")["piece"]
    assert piece.attrs["t0"] == 7.0 + start * 0.5
    assert piece.attrs["cut_from"] == {"replica": "run", "steps": [start, stop], "fingerprint": fingerprint(replica)}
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
        ({"a": (0, 40), "b": (0, 20)}, "no step of run/slow/aux"),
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
    ],
    ids=["centre", "sum", "difference", "reverse"],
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


@pytest.mark.filterwarnings("ignore:divide by zero:RuntimeWarning")
def test_a_diverging_function_is_not_a_gap(tmp_path: Path) -> None:
    """A result that is not finite raises where every input was read, also if other steps have gaps."""
    replica = make(tmp_path / "raw", 6)
    complete = np.flatnonzero(replica["fast/pos_ok"][:].all((1, 2)))
    pole = float(replica["fast/pos"][int(complete[0]), 0, 0])
    with pytest.raises(ValueError, match=f"1 readings are not finite, first at step {complete[0]}"):
        derive(replica, "fast/y", lambda x: 1 / (x - np.float32(pole)), ["fast/pos"])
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
