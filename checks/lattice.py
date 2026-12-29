"""Check the search for the nearest periodic image against brute force, in the boxes that simulations use.

Moves are drawn over several box lengths. The reference tries every box vector up to 3 steps from the
rounded one. Rounding alone, which is right in a rectangular box only, is counted for comparison.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from malleate.trajectory import nearest_images

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--moves", type=int, default=20_000)
args = parser.parse_args()
rng = np.random.default_rng(args.seed)
far = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3), -1).reshape(-1, 3)


def reduced(rng) -> np.ndarray:
    """Draw a box as GROMACS allows it: no off-diagonal beyond half of the diagonal above it."""
    a, b, c = rng.uniform(2, 6, 3)
    return np.array([[a, 0, 0], [rng.uniform(-a, a) / 2, b, 0], [rng.uniform(-a, a) / 2, rng.uniform(-b, b) / 2, c]])


boxes = {
    "cube": np.eye(3),
    "rhombic dodecahedron": np.array([[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0.5**0.5]]),
    "truncated octahedron": np.array([[1, 0, 0], [1 / 3, 8**0.5 / 3, 0], [-1 / 3, 2**0.5 / 3, 6**0.5 / 3]]),
}
boxes |= {f"random {k}": reduced(rng) for k in range(40)}
print(f"{args.moves} moves per box; images that are not the nearest")
worst = 0
for name, box in boxes.items():
    moves = rng.uniform(-2, 2, (args.moves, 3))
    images, _ = nearest_images(moves, box)
    base = np.rint(moves)
    apart = np.stack([np.linalg.norm((moves - base - f) @ box, axis=1) for f in far], 1).min(1)
    wrong, rounded = (
        int((np.linalg.norm((moves - i) @ box, axis=1) > apart + 1e-9).sum()) for i in (images, base)
    )
    worst = max(worst, wrong)
    if not name.startswith("random") or wrong:
        print(f"  {name:22s} this search {wrong:6d}   rounding alone {rounded:6d}")
print(f"  40 random boxes: at most {worst} by this search")
raise SystemExit(bool(worst))
