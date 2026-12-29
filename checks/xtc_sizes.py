"""Describe a GROMACS run and compare its XTC size with Zarr codecs.

Give a topology and a trajectory to use your own; by default it reads the adenylate
kinase run shipped with MDAnalysisTests. At most `--frames` frames are loaded.
"""

import argparse
import gzip
import shutil
import tempfile
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import zarr
from zarr.codecs import BloscCodec, Crc32cCodec
from zarr.codecs.numcodecs import PCodec

warnings.simplefilter("ignore")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("topology", nargs="?")
parser.add_argument("trajectory", nargs="?")
parser.add_argument("--frames", type=int, default=200)
args = parser.parse_args()
trr = None
if args.trajectory is None:
    from MDAnalysisTests.datafiles import TPR, TRR, XTC

    args.topology, args.trajectory, trr = TPR, XTC, TRR

u = mda.Universe(args.topology, args.trajectory)
frames = u.trajectory[: args.frames]
water = u.select_atoms("resname SOL HOH WAT TIP3 TIP4")
print(f"{len(u.atoms)} atoms, {len(water) / len(u.atoms):.0%} water")
print(
    f"{len(u.trajectory)} frames, one every {u.trajectory.dt:.1f} ps, "
    f"{len(frames)} used"
)
data = Path(args.trajectory).read_bytes() if len(u.trajectory) <= args.frames else b""
if data:
    print(
        f"gzip keeps {len(gzip.compress(data)) / len(data):.1%} of the trajectory file"
    )
protein = u.select_atoms("protein")
if len(protein.bonds):
    longest = [protein.bonds.values().max() / 10 for _ in frames]
    print(
        f"longest protein bond as stored: {min(longest):.2f} to {max(longest):.2f} nm"
    )
if trr is not None:
    t = mda.Universe(args.topology, trr)
    size = Path(trr).stat().st_size / len(u.atoms) / len(t.trajectory)
    pairs = zip(u.trajectory, t.trajectory, strict=True)
    gap = [(a.positions.astype("f8") - b.positions) / 10 for a, b in pairs]
    rms = np.sqrt(np.mean(np.square(gap)))
    print(f"XTC minus TRR: {rms:.6f} nm RMS; 0.001/sqrt(12) = {0.001 / 12**0.5:.6f} nm")
    print(
        f"TRR {size:.1f} bytes per atom per frame, "
        f"velocities {t.trajectory.ts.has_velocities}"
    )

tmp = Path(tempfile.mkdtemp())
shuffle = BloscCodec(cname="zstd", clevel=9, shuffle="shuffle", typesize=4)
pco = {"serializer": PCodec(level=8), "compressors": Crc32cCodec()}
print("bytes per atom per frame (uncompressed FP32 is 12)")
for name, atoms in (("whole system", u.atoms), ("protein", protein)):
    if not len(atoms):
        continue
    with mda.Writer(str(tmp / "x.xtc"), len(atoms)) as writer:
        for _ in frames:
            writer.write(atoms)
    x = np.stack([atoms.positions / 10 for _ in frames]).astype("f4")
    pm = np.round(x.astype("f8") * 1000).astype("i4")
    cells = len(atoms) * len(x)
    xtc = (tmp / "x.xtc").stat().st_size / cells
    print(f"  {name}: {len(atoms)} atoms\n    {xtc:5.2f}        XTC")
    for label, values, options in (
        ("Zarr FP32, default codec", x, {}),
        ("Zarr FP32, shuffle + zstd", x, {"compressors": shuffle}),
        ("Zarr FP32, PCodec", x, pco),
        ("Zarr int32 pm, shuffle + zstd", pm, {"compressors": shuffle}),
        ("Zarr int32 pm, PCodec", pm, pco),
    ):
        shutil.rmtree(tmp / "z", ignore_errors=True)
        chunks = (min(len(x), max(1, (4 << 20) // x[0].nbytes)), *x.shape[1:])
        z = zarr.create_array(
            tmp / "z", shape=x.shape, dtype=values.dtype, chunks=chunks, **options
        )
        z[:] = values
        assert np.array_equal(z[:], values)
        size = (
            sum(f.stat().st_size for f in (tmp / "z").rglob("*") if f.is_file()) / cells
        )
        print(f"    {size:5.2f} {size / xtc:4.2f}x  {label}")
shutil.rmtree(tmp)
