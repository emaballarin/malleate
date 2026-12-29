"""Convert GROMACS trajectories to raw stores and back.

To raw, a trajectory becomes continuous in time, with whole molecules. Positions differ
from the file by whole box vectors only, in the two steps below, and are otherwise
bit-identical to it:

- in the first frame, each molecule is made whole along its bonds;
- after that, each atom takes the periodic image nearest to where it was in the frame
  before, which keeps molecules whole. Every bond is checked in every frame.

The box is stored too, so wrapping the positions again gives the file's back. Atoms
that really move by more than half a box between two frames cannot be followed. A
trajectory without a box is taken as it is.

From raw, an .xtc file holds positions, box and time only. It rounds positions to 0.001
nm and times to FP32, and leaves out velocities, forces and every other variable.
"""

import argparse
import os
import tempfile
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import zarr
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
from MDAnalysis.transformations import unwrap

from rawstore import (
    PICOSECONDS,
    ArrayWriter,
    new_replica,
    place_on_clock,
    read_blocks,
    shard_cuts,
    write_array,
)

UNITS = {"positions": "nm", "velocities": "nm/ps", "forces": "kJ/(mol nm)"}
FAR = 8192  # nm. Beyond, FP32 is too coarse for the 0.001 nm of an .xtc


def trajectory_to_raw(
    topology: str | Path,
    trajectory: str | Path,
    replica: zarr.Group,
    *,
    selection: str = "protein",
    timestep: float | None = None,
) -> None:
    """Add an .xtc or .trr file to an open replica, on the replica's clock.

    Writes `particles/positions`, `box` if there is one, `velocities` and `forces` if
    every frame has them, and a static `topology`. Long runs store times too coarsely
    for a fine clock: `timestep`, the MD step in ps, then gives exact times from step
    numbers.
    """
    universe = mda.Universe(str(topology), str(trajectory), convert_units=False)
    units = universe.trajectory.units
    if (units["length"], units["time"]) != ("nm", "ps"):
        raise ValueError(f"{trajectory}: expected nm and ps, as in .xtc and .trr files")
    atoms = universe.select_atoms(selection)
    if not len(atoms):
        raise ValueError(f"{trajectory}: no atom matches {selection!r}")
    write_topology(replica.create_group("topology"), atoms, selection)
    group = replica.create_group("particles")
    times, resolution = clock_of(*write_frames(group, universe, atoms), timestep)
    group.update_attributes(place_on_clock(replica, times, "ps", resolution))


def clock_of(
    times: np.ndarray, steps: np.ndarray, timestep: float | None
) -> tuple[np.ndarray, float]:
    """Return times and their resolution, from the FP32 times or from step numbers.

    Files hold times that are off by up to a few units in the last FP32 place.
    """
    coarse = 2 * float(np.spacing(np.float32(np.abs(times).max())))
    if timestep is None:
        return times, coarse
    whole = steps[0] % 2**32 + np.cumsum(
        [0, *(np.diff(steps) % 2**32)]
    )  # 32-bit counts
    exact = whole * timestep
    if (np.abs(exact - times) > coarse + 1e-6 * timestep).any():
        raise ValueError(
            f"step numbers times {timestep} ps do not give the file's times"
        )
    return exact, 1e-6 * timestep


def inner_bonds(atoms: mda.AtomGroup) -> np.ndarray:
    """Return the bonds within the selection as pairs of positions in it."""
    bonds = atoms.bonds.indices
    return np.searchsorted(atoms.indices, bonds[np.isin(bonds, atoms.indices).all(1)])


def write_topology(group: zarr.Group, atoms: mda.AtomGroup, selection: str) -> None:
    """Write what does not change in time; bonds index the selected atoms."""
    if len(bonds := inner_bonds(atoms)):
        write_array(group, "bonds", bonds, dimensions=("bond", "pair"))
    for name in ("masses", "charges", "resids"):
        if hasattr(atoms, name):
            values = np.asarray(getattr(atoms, name))
            write_array(group, name, values, dimensions=("atom",))
    names = {"names": atoms.names.tolist(), "resnames": atoms.resnames.tolist()}
    group.attrs.update(names | {"selection": selection})


def follow(
    x: np.ndarray, box: np.ndarray, before: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Shift atoms by box vectors to the images nearest to `before`, in box fractions.

    Return the positions, and their fractions for the next frame. An atom that needs no
    shift keeps its bits.
    """
    fractions = x @ np.linalg.inv(box)
    if before is None:
        return x, fractions
    images = np.rint(fractions - before)
    moved = images.any(1)
    x = x.copy()
    x[moved] = x[moved] - images[moved] @ box
    return x, fractions - images


def write_frames(
    group: zarr.Group, universe: mda.Universe, atoms: mda.AtomGroup
) -> tuple[np.ndarray, np.ndarray]:
    """Stream the frames, checking the bonds; return the times and step numbers."""
    count, frame = len(universe.trajectory), universe.trajectory[0]
    kept = ["positions"]
    kept += [k for k in ("velocities", "forces") if getattr(frame, f"has_{k}")]
    writers = {
        k: ArrayWriter(
            group,
            k,
            (count, len(atoms), 3),
            "f4",
            {"units": UNITS[k]},
            ("time", "atom", "xyz"),
        )
        for k in kept
    }
    boxes = None if frame.dimensions is None else np.empty((count, 3, 3), "f4")
    times, steps = np.empty(count), np.empty(count, "i8")
    before, furthest = None, 0.0
    i, j = inner_bonds(atoms).T
    for n, frame in enumerate(universe.trajectory):
        has = [k for k in UNITS if getattr(frame, f"has_{k}")]
        if has != kept or (frame.dimensions is None) != (boxes is None):
            raise ValueError(f"frame {n} holds {has}, not {kept}: saved at other steps")
        times[n], steps[n] = frame.time, frame.data.get("step", 0)
        if n == 0 and boxes is not None:
            unwrap(atoms)(frame)
        x = atoms.positions
        if boxes is not None:
            boxes[n] = box = frame.triclinic_dimensions
            x, fractions = follow(x, box.astype("f8"), before)
            if before is not None:
                furthest = max(furthest, float(np.abs(fractions - before).max()))
            before = fractions
            longest = np.linalg.norm(x[i] - x[j], axis=1).max(initial=0)
            if longest > min(np.diag(box)) / 2:
                raise ValueError(f"frame {n}: a molecule is still split across the box")
        writers["positions"].append(x[None])
        for k in kept[1:]:
            writers[k].append(getattr(atoms, k)[None])
    for writer in writers.values():
        writer.close()
    if boxes is not None:
        write_array(group, "box", boxes, units="nm")
        group.attrs["furthest_move"] = furthest
    return times, steps


def raw_to_xtc(
    replica: zarr.Group,
    target: str | Path,
    *,
    positions: str = "particles/positions",
    timestep: float | None = None,
) -> list[Path]:
    """Write positions as an .xtc file, and the first frame as a .gro file beside it.

    The .gro file names the atoms, which an .xtc cannot, and viewers need it. It is left
    out if the replica has no topology for these atoms. Molecules stay whole and
    continuous, so they may leave the box. Frames are numbered in steps of the replica,
    or of `timestep`, the MD step in ps. Returns the files written, and overwrites none.
    """
    target, x = Path(target), replica[positions]
    if target.suffix != ".xtc":
        raise ValueError(f"{target} must end in .xtc")
    if x.shape[2:] != (3,) or x.attrs.get("units") != "nm":
        raise ValueError(f"{x.path}: expected (time, atom, 3) in nm")
    if f"{positions}_ok" in replica:
        raise ValueError(f"{x.path} has gaps, which an .xtc cannot mark")
    group = replica[positions.rpartition("/")[0]]
    times, steps = frame_labels(replica, group, x.shape[0], timestep)
    sources = [x] + ([group["box"]] if "box" in group else [])
    if sources[-1].shape[0] != x.shape[0]:
        raise ValueError(f"{x.path}: the box has another length")
    outputs = [target]
    if "topology" in replica and len(replica["topology"].attrs["names"]) == x.shape[1]:
        outputs.insert(0, target.with_suffix(".gro"))
    if taken := [str(p) for p in outputs if p.exists()]:
        raise FileExistsError(f"not overwritten: {taken}")

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".xtc-") as folder:
        drafts, cuts, n = [Path(folder) / p.name for p in outputs], shard_cuts(x), 0
        with XTCFile(str(drafts[-1]), "w") as f:
            for block, *rest in zip(
                *(read_blocks(a, cuts) for a in sources), strict=True
            ):
                if not all((np.abs(b) < FAR).all() for b in (block, *rest)):
                    raise ValueError(
                        f"{x.path}: positions or box not finite, or beyond {FAR} nm"
                    )
                boxes = rest[0] if rest else np.zeros((len(block), 3, 3), "f4")
                if n == 0 and len(drafts) > 1:
                    drafts[0].write_text(gro(replica["topology"], block[0], boxes[0]))
                for frame, box in zip(block.astype("f4"), boxes, strict=True):
                    f.write(frame, box, int(steps[n]), float(times[n]), 1000.0)
                    n += 1
        for draft, output in zip(drafts, outputs, strict=True):
            os.link(draft, output)
    return outputs


def frame_labels(
    replica: zarr.Group, group: zarr.Group, count: int, timestep: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the time in ps and the 32-bit step number of each frame."""
    index = group.attrs.get("offset", 0) + group.attrs.get("every", 1) * np.arange(
        count
    )
    unit = PICOSECONDS[replica.attrs["dt_unit"]]
    times = (replica.attrs.get("t0", 0.0) + index * replica.attrs["dt"]) * unit
    if timestep is not None:
        index = np.rint(times / timestep).astype("i8")
        if (np.abs(index * timestep - times) > 1e-6 * timestep + 1e-12 * times).any():
            raise ValueError(f"the frames do not fall on steps of {timestep} ps")
    return times, (index + 2**31) % 2**32 - 2**31


def gro(topology: zarr.Group, x: np.ndarray, box: np.ndarray) -> str:
    """Return one frame as .gro text: fixed columns, names cut to 5 letters."""
    if np.abs(x).max() >= 1000:
        raise ValueError("a .gro file has no room for positions beyond 1000 nm")
    names, resnames = (topology.attrs[k] for k in ("names", "resnames"))
    lines = [f"first frame, {topology.attrs['selection']}", f"{len(x):5d}"]
    rows = zip(topology["resids"][:], resnames, names, x.tolist(), strict=True)
    for n, (resid, resname, name, xyz) in enumerate(rows, 1):
        lines.append(
            f"{resid % 100000:5d}{resname[:5]:<5}{name[:5]:>5}{n % 100000:5d}"
            + "".join(f"{v:8.3f}" for v in xyz)
        )
    order = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    cell = [float(box[i, j]) for i, j in order]
    lines.append("".join(f"{v:10.5f}" for v in (cell if any(cell[3:]) else cell[:3])))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    for name in ("raw", "replica", "topology", "trajectory"):
        parser.add_argument(name)
    parser.add_argument(
        "--dt", type=float, required=True, help="step of the replica, ps"
    )
    parser.add_argument("--selection", default="protein")
    parser.add_argument("--timestep", type=float, help="MD step, ps, for exact times")
    args = parser.parse_args()
    with new_replica(args.raw, args.replica, dt=args.dt, dt_unit="ps") as run:
        trajectory_to_raw(
            args.topology,
            args.trajectory,
            run,
            selection=args.selection,
            timestep=args.timestep,
        )
