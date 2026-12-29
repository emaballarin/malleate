"""Compare skipping with block averaging as ways to reach a longer time step."""

import numpy as np

rng = np.random.default_rng(np.random.SeedSequence(20261228))
K = 100


def blocks(x):
    return x[: len(x) // K * K].reshape(-1, K, *x.shape[1:]).mean(1)


def pairs(y):
    return (y[1:] * y[:-1]).sum() / (y[:-1] ** 2).sum()


def triplets(y):
    return (y[2:] * y[:-2]).sum() / (y[1:-1] * y[:-2]).sum()


def rollout(y):
    """Minimise E|y1 - a y0|^2 + E|y2 - a^2 y0|^2 over a."""
    c0, c1, c2 = ((y[i:] * y[: len(y) - i]).sum() / (len(y) - i) for i in range(3))
    a = np.linspace(0, 1, 100_001)
    return a[np.argmin(-2 * a * c1 + a**2 * c0 - 2 * a**2 * c2 + a**4 * c0)]


STEPS, REPLICAS, WIDTHS = 200_000, 200, (1, 5, 10, 20, 50, 100)
crossings = []
print(f"scalar AR(1), {REPLICAS} replicas x {STEPS} steps, one kept every k = {K}")
print("theta = k / correlation time; noise = its variance / signal variance")
print("each step kept is the mean of the first m base steps")
head = "  ".join(f"m={m:<3d}" for m in WIDTHS)
print(f"theta noise  true | pairs: {head} | m=100 rollout | triplets (SD per replica):")
for theta in (0.1, 0.5, 1.0, 2.0):
    a = np.exp(-theta / K)
    x = np.empty((STEPS, REPLICAS))
    x[0] = rng.normal(size=REPLICAS)
    w = rng.normal(size=x.shape) * np.sqrt(1 - a * a)
    for t in range(1, STEPS):
        x[t] = a * x[t - 1] + w[t]
    e = rng.normal(size=x.shape)
    for noise in (0.0, 0.1, 1.0):
        z = (x + np.sqrt(noise) * e).reshape(-1, K, REPLICAS)
        y = {m: z[:, :m].mean(1) for m in WIDTHS}
        if noise:
            found = np.interp(np.exp(-theta), [pairs(y[m]) for m in WIDTHS], WIDTHS)
            crossings.append((theta, noise, np.sqrt(3 * noise * K / theta), found))
        sd = {m: np.std([triplets(r) for r in y[m].T]) for m in (1, 20, 100)}
        print(
            f" {theta:3.1f}  {noise:3.1f}  {np.exp(-theta):.3f} |        "
            + "  ".join(f"{pairs(y[m]):.3f}" for m in WIDTHS)
            + f" |     {rollout(y[100]):.3f}     | "
            + ", ".join(f"m={m} {triplets(y[m]):.3f} ({sd[m]:.3f})" for m in sd)
        )

A = np.array([[0.995, -0.02], [0.012, 0.993]])
x = np.zeros((100_000, 2, 200))
w = rng.normal(size=x.shape) * 0.1
for t in range(1, len(x)):
    x[t] = A @ x[t - 1] + w[t]
x, power = x[1000:], np.linalg.matrix_power(A, K)


def moment(y, late, early):
    n = len(y) - max(late, early)
    return np.einsum("tir,tjr->ij", y[late : late + n], y[early : early + n])


def error(m):
    return np.linalg.norm(m - power) / np.linalg.norm(power)


y = blocks(x)
skip = moment(x[::K], 1, 0) @ np.linalg.inv(moment(x[::K], 0, 0))
mean = moment(y, 1, 0) @ np.linalg.inv(moment(y, 0, 0))
trip = moment(y, 2, 0) @ np.linalg.inv(moment(y, 1, 0))
print("2-D linear system, relative error of the fitted A^k (Frobenius norm)")
print(f"  skip {error(skip):.1%}, average {error(mean):.1%}, ", end="")
print(f"average+triplets {error(trip):.1%}")

first, second, third = (y[i : len(y) - 2 + i] for i in range(3))
flat = [np.moveaxis(b, 1, 2).reshape(-1, 2) for b in (first, second, third)]
print("  the triplet fit as a mini-batch loss |C2 - F C1|^2, relative error of its F")
for size in (16, 64, 256):
    order = rng.permutation(len(flat[0]))
    order = order[: len(order) // (2 * size) * 2 * size].reshape(-1, 2, size)
    c1, c2 = (
        np.einsum("nsbi,nsbj->nsij", b[order], flat[0][order]) / size for b in flat[1:]
    )
    one = np.einsum("nsij,nskj->ik", c2, c1) @ np.linalg.inv(
        np.einsum("nsij,nskj->ik", c1, c1)
    )
    top = np.einsum("nsij,nskj->ik", c2, c1[:, ::-1])
    two = top @ np.linalg.inv(np.einsum("nsij,nskj->ik", c1, c1[:, ::-1]))
    print(
        f"    batch {size:3d}: one batch {error(one):.1%}, two halves {error(two):.1%}"
    )

path = 9.9 + 0.004 * np.arange(100)
wrapped = np.mod(path, 10.0)
print("atom drifting from 9.900 to 10.296 in a periodic box of length 10")
print(
    f"  mean of wrapped coordinates {wrapped.mean():.3f}, true {path.mean() % 10:.3f}"
)

p = 50 + np.cumsum(rng.normal(size=200_000) * 1e-4)
exact = np.diff(p)
late = np.sqrt(np.mean((np.diff(p.astype("f4")) - exact) ** 2)) / exact.std()
early = np.sqrt(np.mean((exact.astype("f4") - exact) ** 2)) / exact.std()
print("differences of 1e-4 around a coordinate of 50, relative RMS error")
print(f"  FP32 then difference {late:.1%}, difference then FP32 {early:.1e}")

print("angle turning 0.02 rad per step with noise 0.05 rad, factor of exp(i angle)")
print(f"over k = {K} steps, from the triplet fit on block means")
angle = np.cumsum(0.02 + 0.05 * rng.normal(size=(200_000, 100)), 0)
mean = np.exp(1j * angle).reshape(-1, K, 100).mean(1)


def factor(q):
    first = np.conj(q[:-2])
    return (q[2:] * first).sum() / (q[1:-1] * first).sum()


print(f"  true {np.exp(K * (0.02j - 0.05**2 / 2)):.3f}")
print(f"  from the mean of (cos, sin) {factor(mean):.3f}")
print(f"  from the circular mean {factor(mean / np.abs(mean)):.3f}")
for size in (100, 1000):
    free = np.abs(np.exp(2j * np.pi * rng.random((20_000, size))).mean(1))
    middle, high = np.percentile(free, (50, 99))
    print(
        f"resultant of {size} unrelated angles: median {middle:.3f}, "
        f"99th percentile {high:.3f}"
    )

print(
    "m at which a pairs fit is right: sqrt(3 noise tau) against the scalar runs above"
)
for theta, noise, formula, found in crossings:
    print(f"  theta {theta} noise {noise}: {formula:4.1f} against {found:4.1f}")
