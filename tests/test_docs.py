"""Run the examples of `DATASETS.md` in order, as a reader would."""

import re
from pathlib import Path

import numpy as np
import pytest
import zarr

ROOT = Path(__file__).parents[1]


def test_the_examples_run(tmp_path: Path, monkeypatch) -> None:
    """Each block works after those before it, and the shapes and claims in them hold."""
    for package in ("mujoco", "openmm", "torch"):
        pytest.importorskip(package)
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"^```python\n(.*?)^```", (ROOT / "DATASETS.md").read_text(), re.DOTALL | re.MULTILINE)
    found = {"master_seed": 20261229}
    for k, block in enumerate(blocks):
        exec(compile(block, f"DATASETS.md, block {k}", "exec"), found)
    assert found["batch"].x["particles/centred"].shape == (64, 2, 2, 3)
    assert tuple(found["first"].shape) == (64, 2, 2, 3)
    assert found["states"].shape == (32, 3, 1) and found["actions"].shape == (32, 3, 5)
    centre = found["batch"].x["particles/centred"].mean(2)  # both beads weigh the same
    np.testing.assert_allclose(centre, 0, atol=1e-7)
    # the five actions of a window lead from its first state to its second, in the simulator itself
    mujoco, window = found["mujoco"], found["window"]
    raw = zarr.open_group("robot.zarr", mode="r")
    for k in range(4):
        data = mujoco.MjData(found["model"])
        signals = raw[found["splits"].train[window.replica[k]]]["signals"]
        data.qpos[:], data.qvel[:] = (signals[name][int(window.start[k])] for name in ("qpos", "qvel"))
        for action in found["actions"][k, 0]:
            data.ctrl[:] = action
            mujoco.mj_step(found["model"], data, nstep=10)
        np.testing.assert_allclose(data.qpos, found["states"][k, 1], atol=1e-4)
    assert abs(found["mean"] - 0.15) < 0.01
    film = zarr.open_group("film.zarr", mode="r")["clip/camera/rgb"][:]
    assert found["frames"].dtype == np.uint8 and found["frames"].shape == (8, 4, 24, 24, 3)
    np.testing.assert_allclose(found["colour_mean"], film.mean((0, 1, 2)))
    np.testing.assert_allclose(found["colour_std"], film.std((0, 1, 2)))
