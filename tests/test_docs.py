"""Run the examples of `DATASETS.md` and `README.md` in order, as a reader would."""

import re
import shutil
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
    assert found["pairs"].x["particles/positions"].shape == (64, 2, 2, 3) and {*found["pairs"].copy} <= {*range(16)}
    assert found["mean_of_one"].shape == (2, 3) and len(found["one"]) == 16 * 95
    assert found["families"](zarr.open_group("dimer.zarr", mode="r"))("run-more") == "run"
    film = zarr.open_group("film.zarr", mode="r")["clip/camera/rgb"][:]
    assert found["frames"].dtype == np.uint8 and found["frames"].shape == (8, 4, 24, 24, 3)
    np.testing.assert_allclose(found["colour_mean"], film.mean((0, 1, 2)))
    np.testing.assert_allclose(found["colour_std"], film.std((0, 1, 2)))


def test_the_first_steps_run(tmp_path: Path, monkeypatch) -> None:
    """What `README.md` shows works as it stands, and its links lead somewhere."""
    for package in ("torch", "MDAnalysis"):
        pytest.importorskip(package)
    for name in ("md.tpr", "md.xtc", "COLVAR"):
        shutil.copy(ROOT / "reference" / name, tmp_path)
    monkeypatch.chdir(tmp_path)
    text, found = (ROOT / "README.md").read_text(), {}
    blocks = re.findall(r"^```python\n(.*?)^```", text, re.DOTALL | re.MULTILINE)
    assert len(blocks) == 4
    for k, block in enumerate(blocks):
        exec(compile(block, f"README.md, block {k}", "exec"), found)
    batch = found["batch"]
    assert batch.x["signals/x"].shape == batch.ok["signals/x"].shape == (256, 3, 3) and batch.ok["signals/x"].all()
    raw = zarr.open_group("raw.zarr", mode="r")
    for k in range(5):
        x = raw[found["splits"].train[batch.replica[k]]]["signals/x"][:]
        np.testing.assert_array_equal(batch.x["signals/x"][k], x[batch.start[k] + np.array([0, 50, 100])].astype("f4"))
    assert found["mean"].shape == (3,) and tuple(found["now"].shape) == (256, 3)
    assert found["pairs"].x["particles/positions"].shape == (3, 2, 663, 3)
    links = re.findall(r"\]\((?!https?:)([^)#]+)(#[^)]*)?\)", text)
    assert links and all((ROOT / path).exists() for path, _ in links)
    headings = re.findall(r"^#+ (.*)$", (ROOT / "SPECIFICATION.md").read_text(), re.MULTILINE)
    anchors = {"#" + re.sub(r"[^\w -]", "", heading).lower().replace(" ", "-") for heading in headings}
    assert {anchor for _, anchor in links if anchor} <= anchors
