"""Many short, independent trajectories: as one replica each, and as copies along an axis of one replica.

Usage: python checks/copies.py --seed 1 > checks/results/copies.txt
"""

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from malleate import build_pack
from malleate import new_replica
from malleate import Windows
from malleate import write_array

AXES = ("time", "copy", "atom", "xyz")


def timed(run) -> tuple[float, object]:
    """Return the seconds that a call took, and its result."""
    start = time.perf_counter()
    result = run()
    return time.perf_counter() - start, result


def write(raw: Path, name: str, x: np.ndarray, axes: tuple[str, ...], ok: np.ndarray | None = None) -> None:
    """Write positions as one replica."""
    with new_replica(raw, name, dt=1, dt_unit="ps") as replica:
        group = replica.create_group("particles")
        write_array(group, "positions", x, dimensions=axes, units="nm")
        if ok is not None:
            write_array(group, "positions_ok", ok, dimensions=axes[: ok.ndim])


def files(folder: Path) -> int:
    """Count the files below a folder."""
    return sum(path.is_file() for path in folder.rglob("*"))


def batches(windows: Windows, rng: np.random.Generator) -> str:
    """Time random batches of 256 windows from memory: the median of 300, after 300 to warm up."""
    index = rng.integers(len(windows), size=(600, 256))
    times = [timed(lambda i=i: windows[i])[0] for i in index][300:]
    return f"{statistics.median(times) * 1e3:.2f} ms per batch of 256"


def main() -> None:
    """Print files and times for both ways, then for many copies, whole and with gaps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    seeds = np.random.SeedSequence(parser.parse_args().seed).spawn(2)
    data, order = map(np.random.default_rng, seeds)
    with tempfile.TemporaryDirectory() as folder:
        folder, x = Path(folder), data.normal(size=(20, 500, 8, 3)).astype("f4")
        print("500 trajectories of 20 frames of 8 atoms")
        ways = {
            "one replica each": lambda raw: [write(raw, f"r{k:03d}", x[:, k], AXES[:1] + AXES[2:]) for k in range(500)],
            "copies of one": lambda raw: write(raw, "run", x, AXES),
        }
        for n, (way, fill) in enumerate(ways.items()):
            raw, packs = folder / f"raw{n}", folder / f"packs{n}"
            wrote, _ = timed(lambda raw=raw, fill=fill: fill(raw))
            built, pack = timed(lambda raw=raw, packs=packs: build_pack(raw, packs, ["particles/positions"]))
            replicas = sorted(path.name for path in raw.iterdir() if path.is_dir())
            windows = Windows(pack, replicas, n=2, lag=1, over="copy" if n else None)
            print(
                f"  {way:17s} {files(raw):5d} files in raw, {files(packs):5d} in packs; written in {wrote:.2f} s, "
                f"packed in {built:.2f} s; {len(windows)} windows, {batches(windows, order)}"
            )
        x, ok = data.normal(size=(20, 7000, 8, 3)).astype("f4"), data.random((20, 7000, 8)) > 0.001
        print("7000 copies of 20 frames of 8 atoms")
        for name, mask in (("whole", None), ("gappy", ok)):
            write(folder / "many", name, x, AXES, mask)
        pack = build_pack(folder / "many", folder / "many_packs", ["particles/positions"])
        for name, about in (("whole", "none missing"), ("gappy", "0.1% of the atoms missing")):
            made, windows = min(
                (timed(lambda name=name: Windows(pack, [name], n=2, lag=1, over="copy")) for _ in range(5)),
                key=lambda pair: pair[0],
            )
            print(f"  {about:26s} {len(windows)} windows, indexed in {made * 1e3:.1f} ms, {batches(windows, order)}")


if __name__ == "__main__":
    main()
