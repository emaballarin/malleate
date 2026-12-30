"""What becomes of positions when a molecule goes more than half a box between two frames.

Run: `python checks/crossings.py --gmx gmx --seed 1`. GROMACS runs a gas, and the water of
`reference/`, and saves them often enough to know every path. How many moves over a longer
time leave the nearest image is then counted, and compared with what `trajectory` expects.
The file of the gas is also thinned, and read by `trajectory_to_raw` and by GROMACS's own
`trjconv -pbc nojump`.
"""

import argparse
import re
import subprocess
import tempfile
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import zarr
from scipy.special import erfc

from malleate.rawstore import new_replica
from malleate.trajectory import expected_wrong_moves
from malleate.trajectory import nearest_images
from malleate.trajectory import trajectory_to_raw

L, ATOMS, EVERY, FRAMES = 4.0, 240, 0.1, 6001  # nm, atoms, ps between frames of the full file, frames
MDP = f"""integrator = md
dt = 0.002
nsteps = {round((FRAMES - 1) * EVERY / 0.002)}
nstxout = {round(EVERY / 0.002)}
nstxout-compressed = {round(EVERY / 0.002)}
rvdw = 1.0
rcoulomb = 1.0
tcoupl = v-rescale
tc-grps = System
tau-t = 1.0
ref-t = 300
gen-vel = yes
gen-temp = 300
gen-seed = SEED
ld-seed = SEED
"""
TOP = f"""[ defaults ]
1 2 no 1.0 1.0
[ atomtypes ]
AR 39.948 0.0 A 0.34 0.996
[ moleculetype ]
AR 1
[ atoms ]
1 AR 1 AR AR 1 0.0 39.948
[ system ]
Argon
[ molecules ]
AR {ATOMS}
"""

WATER, THREADS = Path(__file__).parents[1] / "reference", "6"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gmx", default="gmx")
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()
warnings.simplefilter("ignore")


def gmx(folder: Path, *words: str, answer: str = "") -> None:
    """Run a GROMACS program in a folder, and show what it said if it fails."""
    done = subprocess.run([args.gmx, "-nobackup", *words], cwd=folder, input=answer, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])


def load(folder: Path, file: str, dt: float) -> tuple[np.ndarray, dict]:
    """Import a trajectory into memory, and return positions and what was noted."""
    with new_replica(zarr.storage.MemoryStore(), "a", dt=dt, dt_unit="ps") as replica:
        trajectory_to_raw(
            folder / ("water.tpr" if file == "water.xtc" else "gas.tpr"), folder / file, replica, selection="all"
        )
    return replica["particles/positions"][:], dict(replica["particles"].attrs)


def tally(true: np.ndarray, side: float, skip: int) -> str:
    """Count the moves over `skip` frames, from every frame on, that leave the nearest image."""
    way, box = (true[skip:] - true[:-skip]).astype("f8"), side * np.eye(3)
    images, furthest = nearest_images(way.reshape(-1, 3) / side, box)
    taken = way - images.reshape(way.shape) * side
    outer = np.einsum("tmi,tmj->mij", taken, taken)
    told = expected_wrong_moves(taken.sum(0), outer, np.ones(way.shape[1]), len(way), box[None])
    spread = np.sqrt(np.square(way).mean())
    bell, tails = 3 * way[..., 0].size * erfc(side / 2 / spread / 2**0.5), (way**4).mean() / spread**4
    return (
        f"rms move per axis {spread / side:.3f} box lengths, fourth moment {tails:.2f}: {images.any(1).sum()} of "
        f"{len(images)} moves wrong, {told:.0f} expected, {bell:.0f} by a bell curve; furthest_move {furthest:.2f}"
    )


def stored(folder: Path, file: str) -> np.ndarray:
    """Read positions as they are in a file."""
    universe = mda.Universe(str(folder / "gas.tpr"), str(folder / file), convert_units=False)
    return np.stack([frame.positions.copy() for frame in universe.trajectory])


def slope(file: Path) -> str:
    """Return the diffusion coefficient that `gmx msd` wrote."""
    return re.search(r"D\[.*\] = (.*)\"?", file.read_text())[1].strip('" ')


with tempfile.TemporaryDirectory() as name:
    here = Path(name)
    grid = np.stack(np.meshgrid(*[np.arange(7)] * 3, indexing="ij"), -1).reshape(-1, 3)[:ATOMS] * L / 7 + 0.1
    rows = [f"{i + 1:5d}{'AR':<5s}{'AR':>5s}{i + 1:5d}{x:8.3f}{y:8.3f}{z:8.3f}" for i, (x, y, z) in enumerate(grid)]
    (here / "in.gro").write_text("\n".join(["gas", str(ATOMS), *rows, f"{L} {L} {L}"]) + "\n")
    (here / "in.mdp").write_text(MDP.replace("SEED", str(args.seed)))
    (here / "topol.top").write_text(TOP)
    gmx(here, "grompp", "-f", "in.mdp", "-c", "in.gro", "-p", "topol.top", "-o", "gas.tpr", "-maxwarn", "2")
    gmx(here, "mdrun", "-s", "gas.tpr", "-x", "gas.xtc", "-o", "gas.trr", "-ntomp", THREADS, "-pin", "off")
    true, notes = load(here, "gas.xtc", EVERY)
    print(f"{ATOMS} atoms of argon in a cube of {L} nm, {FRAMES} frames, one every {EVERY} ps")
    print(f"  paths of the full file: furthest_move {notes['furthest_move']:.2f}, so none is in doubt")
    print(f"  furthest from its start: {np.abs(true - true[0]).max():.0f} nm")
    for file in ("gas.xtc", "gas.trr"):
        x = stored(here, file)
        print(f"  {file}: all positions between {x.min():.2f} and {x.max():.2f} nm")
    for skip in (10, 20, 30, 40, 60):
        gmx(here, "trjconv", "-s", "gas.tpr", "-f", "gas.xtc", "-o", "thin.xtc", "-skip", str(skip), answer="0\n")
        gmx(here, "trjconv", "-s", "gas.tpr", "-f", "thin.xtc", "-o", "jump.xtc", "-pbc", "nojump", answer="0\n")
        gmx(here, "msd", "-s", "gas.tpr", "-f", "thin.xtc", "-o", "msd.xvg", "-sel", "all", "-trestart", "12")
        x, notes = load(here, "thin.xtc", EVERY * skip)
        images = (x - true[::skip]) / L
        off = np.rint(images)
        wrong = (np.diff(off, axis=0) != 0).any(2)
        theirs = stored(here, "jump.xtc")
        moved = [np.square(np.diff(y, axis=0)).sum(2).mean() for y in (true[::skip], x)]
        same = np.mean(np.rint((theirs - x) / L) == 0)
        print(f"every {EVERY * skip:.0f} ps: {tally(true, L, skip)}")
        print(
            f"  in the thinned file: {wrong.sum()} of {wrong.size} moves wrong, {notes['expected_wrong_moves']:.1f} expected"
        )
        print(
            f"  atoms displaced at the end: {(off[-1] != 0).any(1).sum()}, by up to {np.abs(off).max():.0f} box vectors"
        )
        print(f"  mistaken or not, positions are off by whole box vectors, to {np.abs(images - off).max() * L:.1e} nm")
        print(f"  trjconv -pbc nojump: the same images in {same:.2%} of the values")
        print(f"  mean squared move, true and stored: {moved[0]:.2f} and {moved[1]:.2f} nm^2")
        print(f"  gmx msd: D = {slope(here / 'msd.xvg')}")

    text = (WATER / "md.mdp").read_text()
    for key, value in {
        "nsteps": 250000,
        "nstxout-compressed": 250,
        "nstxout": 0,
        "nstvout": 0,
        "nstfout": 0,
        "pcoupl": "no",
    }.items():
        text = re.sub(rf"(?m)^{key} .*$", f"{key} = {value}", text)
    (here / "water.mdp").write_text(text + f"gen-seed = {args.seed}\nld-seed = {args.seed}\n")
    gmx(
        here,
        "grompp",
        "-f",
        "water.mdp",
        "-c",
        str(WATER / "conf.gro"),
        "-p",
        str(WATER / "topol.top"),
        "-o",
        "water.tpr",
        "-maxwarn",
        "3",
    )
    gmx(here, "mdrun", "-s", "water.tpr", "-x", "water.xtc", "-o", "water.trr", "-ntomp", THREADS, "-pin", "off")
    x, notes = load(here, "water.xtc", 0.5)
    x = x.reshape(len(x), -1, 3, 3).mean(2)
    print(f"{x.shape[1]} molecules of SPC/E water at 330 K in a cube of 2 nm, {len(x)} frames, one every 0.5 ps")
    print(f"  paths of the full file: furthest_move {notes['furthest_move']:.2f}")
    for skip in (6, 8, 10, 14, 20, 30):
        print(f"every {skip / 2:.0f} ps: {tally(x, 2.0, skip)}")
