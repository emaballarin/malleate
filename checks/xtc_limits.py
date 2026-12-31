"""Where MDAnalysis writes garbled .xtc frames without an error, and where it ends the process.

Its library, which `raw_to_xtc` uses, writes and reads frames. If GROMACS is named, both then write the
same ions, and read what the other wrote.

Usage: python checks/xtc_limits.py --seed 1 [--gmx gmx] > checks/results/xtc_limits.txt
"""

import argparse
import itertools
import multiprocessing
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import XTCFile

BOX = np.eye(3, dtype="f4")
KINDS = "random", "chain"
SPANS = range(18, 32)


def write(path: Path, x: np.ndarray, precision: float, box: np.ndarray = BOX) -> np.ndarray:
    """Write one frame, and return it as it is read back."""
    with XTCFile(str(path), "w") as f:
        f.write(x, box, 0, 0.0, precision)
    with XTCFile(str(path)) as f:
        return f.read().x


def frame(kind: str, far: float, rng: np.random.Generator) -> np.ndarray:
    """Return 22 atoms within `far` nm of the origin: anywhere, or bonded one to the next."""
    if kind == "random":
        return rng.uniform(-far, far, (22, 3)).astype("f4")
    x = np.cumsum(rng.normal(size=(22, 3)) * 0.09, 0)
    return np.clip(x - x.mean(0) + rng.uniform(-far, far, 3), -far, far).astype("f4")


def judge(kind: str, precision: float, far: float, seed: int, answer) -> None:
    """Say whether 8 frames come back within the rounding."""
    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
    rng, allowed = np.random.default_rng(seed), 0.5 / precision + 2 * np.spacing(np.float32(far))
    with tempfile.TemporaryDirectory() as folder:
        frames = [frame(kind, far, rng) for _ in range(8)]
        worst = max(np.abs(write(Path(folder) / "a.xtc", x, precision).astype("f8") - x).max() for x in frames)
    answer.put("right" if worst <= 1.01 * allowed else "WRONG")


def in_a_process(*case) -> str:
    """Judge one case in a process of its own, since some end it."""
    fork = multiprocessing.get_context("fork")
    answer = fork.Queue()
    process = fork.Process(target=judge, args=(*case, answer))
    process.start()
    process.join()
    return f"killed {-process.exitcode}" if process.exitcode else answer.get()


def exact_limit(rng: np.random.Generator) -> str:
    """Find the least distance between neighbours in the file, |x| + |y| + |z| in units, at which frames go wrong."""
    first, counts = np.inf, [0, 0]
    with tempfile.TemporaryDirectory() as folder:
        for _ in range(40000):
            n, least = int(rng.integers(10, 60)), 2_642_245 * np.exp(rng.uniform(-0.25, 0.6))
            steps = rng.dirichlet(np.ones(3), n) * rng.choice([-1, 1], (n, 3)) * least
            x = np.cumsum(steps * (1 + rng.exponential(0.3, n))[:, None], 0) / 1e6
            x = (x - x.mean(0)).astype("f4")
            units = np.trunc(x * np.float32(1e6) + np.copysign(np.float32(0.5), x))
            nearest = np.abs(np.diff(units, axis=0)).sum(1).min()
            wrong = bool(np.abs(write(Path(folder) / "a.xtc", x, 1e6) - x).max() > 1e-4)
            counts[wrong] += 1
            first = min(first, nearest) if wrong else first
    return (
        f"{counts[0]} frames right, {counts[1]} wrong; the nearest neighbours in a wrong one: {first:.0f} units or more"
    )


def largest_error(x: np.ndarray, want: np.ndarray) -> str:
    """Say how far positions are off, in nm."""
    return f"{np.abs(x - want).max():9.2g}" if x.shape == want.shape else " not read"


def with_gromacs(gmx: str, rng: np.random.Generator) -> None:
    """Let GROMACS and MDAnalysis write ions, and read the files of both."""
    print(" atoms  within  precision  neighbours    by GROMACS, read by      by MDAnalysis, read by")
    print("            nm              nearest, nm   GROMACS  MDAnalysis       GROMACS  MDAnalysis    same file")
    for n, far, digits in itertools.product((27, 300), (12.0, 85.0), (3, 5, 6)):
        x = rng.uniform(1, far, (n, 3)).astype("f4")
        rows = [f"{k + 1:5d}{'NA':<5}{'NA':>5}{k + 1:5d}" + "".join(f"{v:12.7f}" for v in r) for k, r in enumerate(x)]
        with tempfile.TemporaryDirectory() as folder:
            theirs, ours = Path(folder) / "theirs.xtc", Path(folder) / "ours.xtc"
            (Path(folder) / "ions.gro").write_text("\n".join(["ions", f"{n:5d}", *rows, "  90.00000" * 3, ""]))
            command = [gmx, "trjconv", "-f", "ions.gro", "-s", "ions.gro", "-ndec", str(digits), "-o", theirs]
            subprocess.run(command, cwd=folder, input="0\n", capture_output=True, text=True, check=True)
            write(ours, x, 10.0**digits, 90 * BOX)
            found = []
            for path in (theirs, ours):
                dump = subprocess.run([gmx, "dump", "-f", path], capture_output=True, text=True).stdout
                seen = [row.split(",") for row in re.findall(r"\bx\[ *\d+\]=\{(.*)\}", dump)]
                found.append(largest_error(np.array(seen, "f8"), x))
                with XTCFile(str(path)) as f:
                    found.append(largest_error(f.read().x, x))
            same = theirs.read_bytes() == ours.read_bytes()
        nearest = np.abs(np.diff(x, axis=0)).sum(1).min()
        print(f"{n:6d} {far:7.0f} {10**digits:10d} {nearest:11.2f} ", *found[:2], "    ", *found[2:], "   ", same)


def main() -> None:
    """Print a table by the largest coordinate in units, then the exact limit, then what GROMACS does."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gmx")
    args = parser.parse_args()
    print("22 atoms, by the largest coordinate times the precision, as a power of 2")
    print(f"{'':25s}", *(f"{k:>9d}" for k in SPANS))
    for kind in KINDS:
        for precision in (1e3, 1e5, 1e6):
            found = [in_a_process(kind, precision, 2**k / precision * (1 - 1e-6), args.seed) for k in SPANS]
            print(f"{kind:7s} precision {precision:7.0f}", *(f"{f:>9s}" for f in found))
    print("10 to 59 atoms at a precision of 1,000,000, near the limit")
    print(f"  {exact_limit(np.random.default_rng(args.seed))}")
    if args.gmx:
        print("ions anywhere, largest error in nm; `gmx dump` prints 6 digits")
        with_gromacs(args.gmx, np.random.default_rng([args.seed, 1]))


if __name__ == "__main__":
    main()
