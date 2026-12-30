"""Compare packs that hold frames in bytes with packs that hold them in FP32: size on disk, and time per batch.

Run: `python checks/images.py --seed 1 --folder DIR`, with DIR on the disk to measure. Frames are 96 x 96 x 3, as in
Push-T: a plain ground, a block and a disc that move, and noise on a tenth of the pixels.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np

from malleate import build_pack
from malleate import new_replica
from malleate import write_array
from malleate.time_batches import time_pack

EPISODES, STEPS, SIDE = 40, 150, 96


def frames(rng: np.random.Generator) -> np.ndarray:
    """Draw one episode."""
    row, column = np.mgrid[:SIDE, :SIDE]
    paths = 48 + np.cumsum(rng.normal(size=(STEPS, 2, 2)), 0)
    x = np.full((STEPS, SIDE, SIDE, 3), 235, "u1")
    x[(np.abs(row - paths[:, 0, 0, None, None]) < 14) & (np.abs(column - paths[:, 0, 1, None, None]) < 8)] = (
        120,
        130,
        160,
    )
    x[(row - paths[:, 1, 0, None, None]) ** 2 + (column - paths[:, 1, 1, None, None]) ** 2 < 36] = 60, 90, 220
    noisy = rng.random(x.shape[:3]) < 0.1
    x[noisy] = np.clip(x[noisy] + rng.normal(scale=4, size=(noisy.sum(), 1)), 0, 255)
    return x


def size_of(folder: Path) -> float:
    """Return the size of a folder in MiB."""
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 2**20


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--folder", type=Path, required=True)
args = parser.parse_args()
rng, work = np.random.default_rng(args.seed), Path(tempfile.mkdtemp(dir=args.folder))
try:
    for k in range(EPISODES):
        with new_replica(work / "raw", f"{k:03d}", dt=100, dt_unit="ms") as replica:
            group = replica.create_group("camera")
            write_array(group, "rgb", frames(rng))
            write_array(group, "state", rng.normal(size=(STEPS, 5)).astype("f4"))
    print(
        f"{EPISODES} episodes of {STEPS} frames, {SIDE} x {SIDE} x 3: {EPISODES * STEPS * SIDE**2 * 3 / 2**20:.0f} MiB of pixels"
    )
    print(f"raw store: {size_of(work / 'raw'):.0f} MiB")
    for name, dtype in (("bytes", {"camera/rgb": "|u1"}), ("FP32", "<f4")):
        pack = build_pack(work / "raw", work / name, ["camera/rgb", "camera/state"], dtype=dtype)
        print(f"pack in {name}: {size_of(work / name):.0f} MiB; batches of 64 windows of 4 frames")
        time_pack(pack, int(rng.integers(2**63)), n=4, lag=1, batch=64, batches=20, repeats=2)
finally:
    shutil.rmtree(work)
