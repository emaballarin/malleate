"""How far off is the operator from triplets of averages if the mean of the data is left in?

Run: `python checks/centring.py --seed 1`. A 3-D system with a known, non-normal operator is
simulated and averaged over blocks, with a mean of 5 standard deviations added.
"""

import argparse

import numpy as np

K, REPLICAS, STEPS, BURN = 40, 500, 24_000, 2_000
A = np.array([[0.985, 0.05, 0.0], [-0.01, 0.98, 0.03], [0.0, 0.0, 0.97]])
L = np.array([[1, 0, 0], [0.5, 1, 0], [-0.3, 0.2, 0.7]])


def error(blocks: np.ndarray) -> float:
    """Return the relative error of C2 C1^-1 against the operator over one block."""
    c2, c1 = (np.einsum("tir,tjr->ij", blocks[2 - k : len(blocks) - k], blocks[:-2]) for k in (0, 1))
    true = np.linalg.matrix_power(A, K)
    return float(np.linalg.norm(c2 @ np.linalg.inv(c1) - true) / np.linalg.norm(true))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, required=True)
rng = np.random.default_rng(parser.parse_args().seed)
x = np.zeros((STEPS, 3, REPLICAS))
for t in range(1, STEPS):
    x[t] = A @ x[t - 1] + L @ rng.normal(size=(3, REPLICAS))
x = x[BURN:]
y = (x + 5 * x.std((0, 2), keepdims=True)).reshape(-1, K, 3, REPLICAS).mean(1)
print(f"{REPLICAS} replicas of {STEPS - BURN} steps, averaged over {K}, with a mean of 5 standard deviations")
print(
    f"  relative error of C2 C1^-1: {error(y):.1%} as they are, {error(y - y.mean((0, 2), keepdims=True)):.1%} centred"
)
