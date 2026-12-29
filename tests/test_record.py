"""Check that a run recorded step by step holds each step."""

from pathlib import Path

import numpy as np
import pytest
import zarr

from malleate.rawstore import new_replica
from malleate.rawstore import verify
from malleate.record import Recorder
from malleate.windowpack import build_pack
from malleate.windowpack import Windows


class Walker:
    """A simulator that, like MuJoCo, hands out views of a state that it changes in place."""

    def __init__(self) -> None:
        """Start at rest."""
        self.qpos = np.zeros(2)

    def step(self, action: np.ndarray) -> None:
        """Move by an action."""
        self.qpos += action


@pytest.mark.parametrize("known", [False, True], ids=["in-memory", "streamed"])
def test_each_step_is_kept(tmp_path: Path, known: bool) -> None:
    """Rows hold the state before each action, not the last state many times."""
    actions, walker = np.random.default_rng(0).normal(size=(50, 2)), Walker()
    with (
        new_replica(tmp_path / "raw", "a", dt=20, dt_unit="ms") as replica,
        Recorder(replica, "fast", steps=50 if known else None, attributes={"qpos": {"units": "m"}}) as fast,
        Recorder(replica, "slow", every=5, steps=10 if known else None) as slow,
    ):
        for i, action in enumerate(actions):
            fast.add(qpos=walker.qpos, action=action, reward=float(action.sum()))
            if i % 5 == 0:
                slow.add(camera=np.full((4, 6, 3), i, "u1"))
            walker.step(action)
    path = np.concatenate([np.zeros((1, 2)), np.cumsum(actions, 0)[:-1]])
    np.testing.assert_allclose(replica["fast/qpos"][:], path, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(replica["fast/action"][:], actions)
    np.testing.assert_array_equal(replica["fast/reward"][:], actions.sum(1))
    np.testing.assert_array_equal(replica["slow/camera"][:, 0, 0, 0], np.arange(0, 50, 5))
    assert replica["fast/qpos"].attrs["units"] == "m" and verify(replica) == {}
    pack = build_pack(tmp_path / "raw", tmp_path, ["fast/qpos", "slow/camera"], every=5)
    batch = Windows(pack, ["a"], n=2, lag=5)[np.arange(9)]
    np.testing.assert_array_equal(batch.x["slow/camera"][:, 1, 0, 0, 0], batch.start + 5)
    np.testing.assert_allclose(batch.x["fast/qpos"][:, 1], path[5::5], atol=1e-6)


@pytest.mark.parametrize("steps", [None, 3])
@pytest.mark.parametrize(
    ("second", "reason"),
    [
        ({"x": 1.0, "y": 0.5}, "differs from the first"),  # `y` was an integer
        ({"x": 1.0}, "differs from the first"),
        ({"x": np.ones(1), "y": 0}, "differs from the first"),
        ({"x": np.nan, "y": 0}, "not finite"),
    ],
)
def test_a_bad_step_removes_the_replica(tmp_path: Path, steps: int | None, second: dict, reason: str) -> None:
    """A step unlike the first one leaves no replica behind."""
    with (
        pytest.raises(ValueError, match=reason),
        new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica,
        Recorder(replica, "g", steps=steps) as log,
    ):
        log.add(x=0.0, y=0)
        log.add(**second)
    assert "a" not in zarr.open_group(tmp_path / "raw")


def test_a_run_shorter_than_announced_is_refused(tmp_path: Path) -> None:
    """Two of three steps are not a run of three."""
    with (
        pytest.raises(ValueError, match="2 of 3 rows"),
        new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica,
        Recorder(replica, "g", steps=3) as log,
    ):
        log.add(x=0.0)
        log.add(x=1.0)
    assert "a" not in zarr.open_group(tmp_path / "raw")


def test_attributes_need_a_variable(tmp_path: Path) -> None:
    """A misspelt name would lose its units without a word."""
    with (
        pytest.raises(ValueError, match="qpso"),
        new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica,
        Recorder(replica, "g", attributes={"qpso": {"units": "m"}}) as log,
    ):
        log.add(qpos=1.0)


def test_a_nan_stops_the_recording_at_once(tmp_path: Path) -> None:
    """A diverged run does not go on to its end, and what cannot be stored is told at the first step."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as replica, Recorder(replica, "g") as log:
        log.add(x=0.0)
        with pytest.raises(ValueError, match="not finite at step 1"):
            log.add(x=np.nan)
    for value in ("text", np.empty(0)):
        with (
            pytest.raises(ValueError, match="cannot store"),
            new_replica(tmp_path / "raw", "b", dt=1, dt_unit="s") as r,
        ):
            Recorder(r, "g").add(x=value)


@pytest.mark.parametrize("clock", [{"every": 0}, {"every": 2, "offset": -1}])
def test_a_clock_that_cannot_run_is_refused(tmp_path: Path, clock: dict) -> None:
    """No later step would notice."""
    with (
        pytest.raises(ValueError, match="no steps to read at"),
        new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as r,
    ):
        Recorder(r, "g", **clock)


def test_a_late_group_keeps_its_offset(tmp_path: Path) -> None:
    """The last state of an episode, after 5 actions, is step 5."""
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="s") as r, Recorder(r, "last", offset=5) as log:
        log.add(x=1.0)
    assert r["last"].attrs.asdict() == {"every": 1, "offset": 5}
