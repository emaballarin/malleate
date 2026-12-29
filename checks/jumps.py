"""Follow molecules across the box, and compare ways to do it with MDAnalysis's own."""

import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import zarr
from MDAnalysis.transformations import unwrap
from MDAnalysis.transformations.nojump import NoJump
from MDAnalysisTests.datafiles import TPR
from MDAnalysisTests.datafiles import XTC

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from malleate.colvar import colvar_to_raw
from malleate.rawstore import new_replica, write_array
from malleate.trajectory import raw_to_xtc, trajectory_to_raw

warnings.simplefilter("ignore")
tmp = Path(tempfile.mkdtemp())
u = mda.Universe(TPR, XTC)
box = u.trajectory[0].triclinic_dimensions[0]
with mda.Writer(str(tmp / "drift.xtc"), len(u.atoms)) as writer:
    for k, _ in enumerate(u.trajectory):
        u.atoms.positions = u.atoms.positions + (k / 6 * box).astype("f4")
        u.atoms.wrap(compound="atoms")
        writer.write(u.atoms)


def read(topology, trajectory, selection, steps, **options):
    v = mda.Universe(topology, str(trajectory), **options)
    atoms = v.select_atoms(selection)
    v.trajectory.add_transformations(*(f(atoms) for f in steps))
    return np.stack([atoms.positions.copy() for _ in v.trajectory])


def ours(topology, trajectory, selection, dt):
    with new_replica(tmp / f"raw{time.time_ns()}", "a", dt=dt, dt_unit="ps") as run:
        trajectory_to_raw(topology, trajectory, run, selection=selection)
        return run["particles/positions"][:]


def size(x):
    root = zarr.open_group(tmp / f"z{time.time_ns()}", mode="w")
    write_array(root, "x", x)
    files = Path(root.store.root).rglob("*")
    return sum(f.stat().st_size for f in files if f.is_file()) / x[..., 0].size


print("adenylate kinase, shifted by a sixth of a box length per frame and wrapped again")
print(f"box {np.linalg.norm(box) / 10:.2f} nm, shift {np.linalg.norm(box) / 60:.2f} nm")
whole = read(TPR, tmp / "drift.xtc", "protein", [unwrap], convert_units=False)
for name, x in (
    ("whole in each frame only", whole),
    ("trajectory.py", ours(TPR, tmp / "drift.xtc", "protein", 100)),
):
    moves = np.linalg.norm(np.diff(x.mean(1), axis=0), axis=1)
    print(f"  {name}: centre moves by {' '.join(f'{m:.2f}' for m in moves)} nm per frame")

run = ROOT / "reference"
args = run / "md.tpr", run / "md.xtc", "all"
native = {"convert_units": False}
stored = read(*args, [], **native)
print(f"reference run: {stored.shape[1]} atoms of water, {len(stored)} frames")
print("  largest step, values altered by less than a box, bytes per atom per frame")
for name, x in (
    ("as stored in the .xtc", stored),
    ("the same, read in Angstrom", (read(*args, []) / 10).astype("f4")),
    ("whole in each frame", read(*args, [unwrap], **native)),
    ("the same, then NoJump", read(*args, [unwrap, lambda _: NoJump()], **native)),
    ("trajectory.py", ours(*args, 0.1)),
):
    altered = (x != stored) & (np.abs(x - stored) < 0.5)
    step = np.abs(np.diff(x, axis=0)).max()
    print(f"  {name:27s} {step:5.2f} nm  {altered.mean():6.1%}  {size(x):5.2f}")
print("  distance between two atoms: from the stored positions, against PLUMED's column")
for name in ("md.xtc", "md.trr"):
    with new_replica(tmp / name, "a", dt=0.02, dt_unit="ps") as replica:
        source = run / name
        trajectory_to_raw(run / "md.tpr", source, replica, selection="all")
        colvar_to_raw(run / "COLVAR", replica)
    every = replica["particles"].attrs["every"]
    x, cell = (replica[f"particles/{k}"][:].astype("f8") for k in ("positions", "box"))
    apart = np.einsum("ti,tij->tj", x[:, 3] - x[:, 0], np.linalg.inv(cell))
    apart = np.einsum("ti,tij->tj", apart - np.rint(apart), cell)
    length, column = np.linalg.norm(apart, axis=1), replica["colvar/d1"][:]
    same = np.abs(length - column[::every]).max()
    late = np.abs(length[1:] - column[:-1:every]).max()
    print(f"    {name}: differ by at most {same:.6f} nm; one frame off, {late:.3f} nm")
print("  written as .xtc again")
for name in ("md.xtc", "md.trr"):
    source, out = run / name, tmp / f"back-{name}.xtc"
    with new_replica(tmp / f"out-{name}", "a", dt=0.1, dt_unit="ps") as replica:
        trajectory_to_raw(run / "md.tpr", source, replica, selection="all")
    raw_to_xtc(replica, out)
    x = replica["particles/positions"][:]
    with new_replica(tmp / f"again-{name}", "a", dt=0.1, dt_unit="ps") as replica:
        trajectory_to_raw(run / "md.tpr", out, replica, selection="all")
    worst = np.abs(replica["particles/positions"][:] - x).max()
    print(f"    from {name}: positions differ by at most {worst:.6f} nm")
size_in, size_out = (run / "md.xtc").stat().st_size, (tmp / "back-md.xtc.xtc").stat()
print(f"    size against the original .xtc: {size_out.st_size / size_in:.3f}")
with new_replica(tmp / "speed", "a", dt=0.1, dt_unit="ps") as replica:
    trajectory_to_raw(*args[:2], replica, selection="all")
start = time.perf_counter()
raw_to_xtc(replica, tmp / "speed.xtc")
print(f"  export: {len(stored) / (time.perf_counter() - start):.0f} frames per second")
start = time.perf_counter()
ours(*args, 0.1)
print(f"  import: {len(stored) / (time.perf_counter() - start):.0f} frames per second")
shutil.rmtree(tmp)
