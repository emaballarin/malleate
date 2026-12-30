"""How often does the nearest image pick the wrong one, and can the moves that were followed tell?

Run: `python checks/wandering.py --seed 1`. Molecules move at random between two frames, by known moves, and only their
place in the box is shown to the search that `trajectory` uses.
"""

import argparse

import numpy as np

from malleate.trajectory import expected_wrong_moves
from malleate.trajectory import nearest_images

BOXES = {"cube": np.eye(3), "dodecahedron": np.array([[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0.5**0.5]])}
COUNT, REPEATS = 200_000, 20

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, required=True)
rng = np.random.default_rng(parser.parse_args().seed)
print("rms move per axis, in shortest box vectors; wrong moves in a million, found and expected; furthest_move")
for name, box in BOXES.items():
    for spread in (0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.35):
        wrong, squares, furthest = 0, 0.0, 0.0
        for _ in range(REPEATS):
            moves = rng.normal(scale=spread, size=(COUNT, 3))
            fractions = rng.random((COUNT, 3)) + moves @ np.linalg.inv(box)
            seen = moves @ np.linalg.inv(box) - np.floor(fractions)
            images, far = nearest_images(seen, box)
            taken = (seen - images) @ box
            wrong += int((np.abs(taken - moves).max(1) > 1e-6).sum())
            squares, furthest = squares + float(np.square(taken).sum()), max(furthest, far)
        total = COUNT * REPEATS
        expected = expected_wrong_moves(np.array([squares]), np.array([1]), total, box)
        print(f"  {name:12s} {spread:.2f}  {wrong / total * 1e6:9.1f}  {expected / total * 1e6:9.1f}   {furthest:.2f}")
