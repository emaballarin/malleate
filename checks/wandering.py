"""How often does the nearest image pick the wrong one, and can the moves that were followed tell?

Run: `python checks/wandering.py --seed 1`. Molecules move at random between two frames, by known moves, and only their
place in the box is shown to the search that `trajectory` uses.
"""

import argparse

import numpy as np

from malleate.trajectory import expected_wrong_moves
from malleate.trajectory import nearest_images

SPREADS = 0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.25, 0.35
CUBE, DODECAHEDRON = np.eye(3), np.array([[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0.5**0.5]])
FRAMES, MOLECULES, REPEATS = 400, 1000, 5
FREE = [(name, box, s, [1, 1, 1], 0) for name, box in (("cube", CUBE), ("dodecahedron", DODECAHEDRON)) for s in SPREADS]
CASES = [
    *FREE,
    ("in a membrane", CUBE, 0.15, [1, 1, 0.05], 0),
    ("in a pore", CUBE, 0.17, [0.05, 0.05, 1], 0),
    ("half of them bound", CUBE, 0.15, [1, 1, 1], 0.5),
    ("nine in ten bound", CUBE, 0.15, [1, 1, 1], 0.9),
]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, required=True)
rng = np.random.default_rng(parser.parse_args().seed)
total = REPEATS * FRAMES * MOLECULES
print(f"rms move per axis, in shortest box vectors; wrong moves of {total}, found and expected; furthest_move")
for name, box, spread, axes, bound in CASES:
    wrong, expected, furthest = 0, 0.0, 0.0
    for _ in range(REPEATS):
        steps = rng.normal(scale=spread, size=(FRAMES, MOLECULES, 3)) * axes
        steps[:, : int(bound * MOLECULES)] *= 0.05
        moves, outer = 0.0, 0.0
        for step in steps:
            fractions = step @ np.linalg.inv(box)
            seen = fractions - np.floor(rng.random((MOLECULES, 3)) + fractions)
            images, far = nearest_images(seen, box)
            taken = (seen - images) @ box
            wrong += int((np.abs(taken - step).max(1) > 1e-6).sum())
            moves, outer, furthest = moves + taken, outer + taken[:, :, None] * taken[:, None], max(furthest, far)
        expected += expected_wrong_moves(moves, outer, np.ones(MOLECULES), FRAMES, box[None])
    print(f"  {name:20s} {spread:.2f}  {wrong:8d}  {expected:10.1f}   {furthest:.2f}")
