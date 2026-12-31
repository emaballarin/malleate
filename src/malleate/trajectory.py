"""Convert GROMACS trajectories to raw stores and back.

To raw, a trajectory becomes continuous in time, with whole molecules. Positions differ
from the file by whole box vectors only, in the two steps below, and are otherwise
bit-identical to it:

- in every frame, each molecule is made whole, bond by bond;
- it then takes the periodic image nearest to where it was in the frame before, by the
  mean of its atoms, also of those that are not selected.

Every bond is checked in every frame. A molecule that really moves by more than half a
box vector between two frames is followed wrongly, which no file can show: the attribute
`expected_wrong_moves` estimates how many did. A trajectory without a box is taken as it
is.

From raw, an .xtc file holds positions, box and time only. It rounds positions, to 0.001
nm unless told otherwise, and times to FP32, and leaves out velocities, forces and every
other variable.
"""

import os
import tempfile
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import zarr
from MDAnalysis.exceptions import NoDataError
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
from scipy.sparse import coo_array
from scipy.sparse.csgraph import breadth_first_order
from scipy.sparse.csgraph import connected_components
from scipy.special import erfc

from .rawstore import ArrayWriter
from .rawstore import mask_of
from .rawstore import PICOSECONDS
from .rawstore import place_on_clock
from .rawstore import read_blocks
from .rawstore import shard_cuts
from .rawstore import write_array
from .topology import write_atoms

UNITS = {"positions": "nm", "velocities": "nm/ps", "forces": "kJ/(mol nm)"}
LONG = 400  # moves of one molecule that tell how far it goes: with 100, the estimate is half too high
FAR = 999  # nm. A .gro has no room beyond
FINEST = 1e6  # units per nm: a frame of 2 * FAR at a finer one overflows 32 bits, which ends the process
APART = 2.6e6  # units, |x| + |y| + |z|, between atoms that follow one another: see `check_neighbours`
NEIGHBOURS = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)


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
    every frame has them, and a static `topology`. The attribute `precision` of positions
    from an .xtc says in how many parts of a nm they came. Long runs store times too coarsely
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
    write_topology(replica, atoms, selection)
    group = replica.create_group("particles")
    t0 = replica.attrs.get("t0", 0.0) * PICOSECONDS.get(replica.attrs["dt_unit"], 1)
    times, resolution = clock_of(*write_frames(group, universe, atoms, topology), timestep, t0)
    group.update_attributes(place_on_clock(replica, times, "ps", resolution))
    if universe.trajectory.format == "XTC" and (precision := precision_of(trajectory)) is not None:
        group["positions"].update_attributes({"precision": precision})


def precision_of(trajectory: str | Path) -> float | None:
    """Return the units per nm that an .xtc file rounds to, those of its coarsest frame, or None if it does not.

    Every frame has its own. Frames of up to 9 atoms hold FP32, and none.
    """
    with XTCFile(str(trajectory)) as f:
        starts, few = f.offsets, f.n_atoms <= 9
    if few:
        return None
    # a frame begins with 4 numbers, 9 of the box, and the number of atoms again, in 4 bytes each
    data = np.memmap(trajectory, "u1", "r")
    return float(data[np.asarray(starts, "i8")[:, None] + np.arange(56, 60)].view(">f4").min())


def clock_of(times: np.ndarray, steps: np.ndarray, timestep: float | None, t0: float = 0.0) -> tuple[np.ndarray, float]:
    """Return times and their resolution, from the FP32 times or from step numbers.

    Files hold times that are off by up to a few units in the last FP32 place. Step 0 need
    not be at time 0: its time is `t0`, the start of the replica, if that agrees with the
    first frame, or else a whole number of steps, if the file resolves them.
    """
    coarse = 2 * float(np.spacing(np.float32(np.abs(times).max())))
    if timestep is None:
        return times, coarse
    whole = steps[0] % 2**32 + np.cumsum([0, *(np.diff(steps) % 2**32)])  # 32-bit counts
    exact = whole * timestep
    known, start = 2 * float(np.spacing(np.float32(abs(times[0])))), times[0] - exact[0]
    lap = 2**32 * timestep  # what the counter forgot
    told = [t0 + np.rint((start - t0) / lap) * lap, np.rint(start / lap) * lap]
    if known <= timestep / 4:
        told.append(np.rint(start / timestep) * timestep)
    start = next((s for s in told if abs(s - start) <= known), 0)
    exact = exact + start
    if (np.abs(exact - times) > coarse + 1e-6 * timestep).any():
        raise ValueError(
            f"step numbers times {timestep} ps do not give the file's times: the first differs by "
            f"{times[0] - whole[0] * timestep:.7g} ps. If step 0 was at that time, pass it as `t0` of the replica"
        )
    return exact, 1e-6 * timestep


def bonds_of(atoms: mda.AtomGroup) -> np.ndarray:
    """Return the bonds of some atoms, none if the topology does not speak of bonds."""
    return atoms.bonds.indices.reshape(-1, 2) if hasattr(atoms, "bonds") else np.empty((0, 2), "i8")


def inner_bonds(atoms: mda.AtomGroup) -> np.ndarray:
    """Return the bonds within the selection as pairs of positions in it."""
    bonds = bonds_of(atoms)
    return np.searchsorted(atoms.indices, bonds[np.isin(bonds, atoms.indices).all(1)])


def write_topology(replica: zarr.Group, atoms: mda.AtomGroup, selection: str) -> None:
    """Write what does not change in time; bonds index the selected atoms."""
    write_atoms(
        replica,
        names=atoms.names.tolist(),
        resnames=atoms.resnames.tolist(),
        selection=selection,
        bonds=inner_bonds(atoms),
        per_atom={k: getattr(atoms, k) for k in ("masses", "charges", "resids") if hasattr(atoms, k)},
    )


def links(universe: mda.Universe, atoms: mda.AtomGroup, topology: str | Path) -> np.ndarray:
    """Return the bonds of all atoms, and one for each atom that lacks any but has a bonded neighbour.

    Virtual sites, such as the fourth of a TIP4P water, have no bond in a .tpr file. They
    follow the first bonded atom of their residue.
    """
    bonds, residue = bonds_of(universe.atoms), universe.atoms.resindices
    bonded = np.unique(bonds)
    first = np.full(len(universe.residues), -1)
    first[residue[bonded][::-1]] = bonded[::-1]
    alone = np.setdiff1d(np.arange(len(residue)), bonded)
    if Path(topology).suffix.lower() != ".tpr":
        chosen = np.unique(atoms.resindices)
        if len(bare := chosen[(first[chosen] < 0) & (np.bincount(residue)[chosen] > 1)]):
            raise NoDataError(
                f"{topology} gives no bonds for {len(bare)} residues, such as "
                f"{universe.residues[bare[0]].resname} {universe.residues[bare[0]].resid}, so molecules cannot be made "
                "whole: use the .tpr file"
            )
    alone = alone[first[residue[alone]] >= 0]
    return np.concatenate([bonds, np.stack([first[residue[alone]], alone], 1)])


def molecules(pairs: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the molecule of each atom, and the atom that links it to the first atom of its molecule."""
    graph = coo_array((np.ones(len(pairs), "i1"), pairs.T), (count, count))
    _, molecule = connected_components(graph, directed=False)
    _, first = np.unique(molecule, return_index=True)
    hub = np.stack([np.full(len(first), count), first])  # one node more, tied to all molecules
    rows, columns = np.concatenate([pairs.T, hub], 1)
    joined = coo_array((np.ones(len(rows), "i1"), (rows, columns)), (count + 1, count + 1)).tocsr()
    _, towards = breadth_first_order(joined, count, directed=False)
    towards = towards[:count].copy()
    towards[first] = first
    return molecule, towards


def doublings(towards: np.ndarray) -> list[np.ndarray]:
    """Return, for each atom, the atom 1, 2, 4 and so on links further towards the first of its molecule."""
    ways = []
    while (towards != towards[towards]).any():
        ways.append(towards)
        towards = towards[towards]
    return ways


def whole_images(fractions: np.ndarray, towards: np.ndarray, ways: list[np.ndarray]) -> np.ndarray:
    """Return the box vectors to subtract from each atom, in units of them, to make molecules whole.

    Bonds are short, so each atom belongs next to the one that links it to the first. The
    steps add up along the way there, by `doublings`.
    """
    images = np.rint(fractions - fractions[towards])
    for way in ways:
        images = images + images[way]
    return images


def nearest_images(moves: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the box vectors nearest to each move, both in units of them, and the largest rest.

    Rounding finds them only in a rectangular box. In a skewed one, a neighbour of the
    rounded vector may be nearer. The rest is in lengths of the shortest box vector.
    """
    images = np.rint(moves)
    rest = np.linalg.norm((moves - images) @ box, axis=1)
    shortest = np.linalg.norm(np.delete(NEIGHBOURS, 13, 0) @ box, axis=1).min()
    if len(far := np.flatnonzero(rest > shortest / 2)):
        apart = np.linalg.norm(((moves - images)[far, None] - NEIGHBOURS) @ box, axis=2)
        best = apart.argmin(1)
        images[far] += NEIGHBOURS[best]
        rest[far] = apart[np.arange(len(far)), best]
    return images, float(rest.max() / shortest)


def follow(
    whole: np.ndarray, before: np.ndarray, molecule: np.ndarray, box: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return the images that bring whole molecules nearest to where they were, the furthest move, and all moves.

    Positions are in units of the box vectors, and `molecule` numbers the molecule of each
    atom from 0. Molecules move as one, however much they turn or change shape.
    """
    mean = np.stack([np.bincount(molecule, m) for m in (whole - before).T], 1)
    mean /= np.bincount(molecule)[:, None]
    shifts, furthest = nearest_images(mean, box)
    return shifts[molecule], furthest, (mean - shifts) @ box


def expected_wrong_moves(
    moves: np.ndarray, outer: np.ndarray, sizes: np.ndarray, count: int, boxes: np.ndarray
) -> float:
    """Estimate how many moves were given a wrong image, from how molecules moved.

    `moves` sums the `count` moves of each molecule, `outer` their products with themselves,
    axis by axis, and `sizes` tells its number of atoms. A molecule whose moves have the mean
    m and the spread s along the way to a neighbouring image at distance d ends beyond the
    plane half way there in Q((d / 2 - m) / s) of them, if they are normally distributed.
    Those of real molecules have fatter tails, so the number is a lower bound, and it misses
    molecules that are bound for a part of the time. Molecules of one size are taken for one
    kind, and in long runs each also by itself, since some may be bound: the larger counts.
    """
    kind = np.unique(sizes, return_inverse=True)[1]
    kinds = np.zeros((kind.max() + 1, 3)), np.zeros((kind.max() + 1, 3, 3))
    np.add.at(kinds[0], kind, moves)
    np.add.at(kinds[1], kind, outer)
    groups = [(np.bincount(kind) * count, *kinds)]
    if count >= LONG:
        groups.append((np.full(len(sizes), count), moves, outer))
    some = boxes[np.unique(np.linspace(0, len(boxes) - 1, 64).round().astype(int))].astype("f8")
    return max(float(np.mean([wrong_in(box, *group) for box in some])) for group in groups)


def wrong_in(box: np.ndarray, number: np.ndarray, moves: np.ndarray, outer: np.ndarray) -> float:
    """Return how many of their moves molecules of some kinds would end beyond a plane, in one box."""
    mean = moves / number[:, None]
    spread = outer / number[:, None, None] - mean[:, :, None] * mean[:, None]
    neighbours = np.delete(NEIGHBOURS, 13, 0) @ box
    far = np.linalg.norm(neighbours, axis=1)
    towards = neighbours / far[:, None]
    along = np.sqrt(np.maximum(np.einsum("ni,kij,nj->kn", towards, spread, towards), 0))
    with np.errstate(divide="ignore"):  # molecules at rest
        beyond = erfc((far / 2 - mean @ towards.T) / along / 2**0.5) / 2
    return float((number * np.minimum(beyond.sum(1), 1)).sum())


def same_lattice(former: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Return the former box vectors in units of the new ones, if both describe one lattice.

    A box that is deformed may be told by other vectors from one frame to the next. One that
    only changed its size is told by the same.
    """
    change = np.rint(former @ np.linalg.inv(box))
    return change if abs(round(np.linalg.det(change))) == 1 else np.eye(3)


def write_frames(
    group: zarr.Group, universe: mda.Universe, atoms: mda.AtomGroup, topology: str | Path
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
    i, j = inner_bonds(atoms).T
    if boxes is not None:
        molecule, towards = molecules(links(universe, atoms, topology), len(universe.atoms))
        # all atoms of the molecules that hold a selected one, which has its place among them
        members = np.flatnonzero(np.isin(molecule, molecule[atoms.indices]))
        towards, own = np.searchsorted(members, towards[members]), np.searchsorted(members, atoms.indices)
        molecule, ways = np.unique(molecule[members], return_inverse=True)[1], doublings(towards)
    before, former, furthest, moves, outer = None, None, 0.0, 0.0, 0.0
    for n, frame in enumerate(universe.trajectory):
        has = [k for k in UNITS if getattr(frame, f"has_{k}")]
        if has != kept or (frame.dimensions is None) != (boxes is None):
            raise ValueError(f"frame {n} holds {has}, not {kept}: saved at other steps")
        times[n], steps[n] = frame.time, frame.data.get("step", 0)
        x = atoms.positions
        if boxes is not None:
            boxes[n] = box = frame.triclinic_dimensions
            box = box.astype("f8")
            inverse = np.linalg.inv(box)
            fractions = universe.atoms.positions[members] @ inverse
            images = whole_images(fractions, towards, ways)
            if n:
                shifts, far, moved = follow(fractions - images, before @ same_lattice(former, box), molecule, box)
                images, furthest = images + shifts, max(furthest, far)
                moves, outer = moves + moved, outer + moved[:, :, None] * moved[:, None]
            before, former = fractions - images, box
            images = images[own]
            moved = images.any(1)
            x[moved] = x[moved] - images[moved] @ box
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
        sizes = np.bincount(molecule)
        wrong = expected_wrong_moves(moves, outer, sizes, count - 1, boxes) if count > 1 else 0.0
        group.attrs["expected_wrong_moves"] = wrong
        if wrong >= 1:
            warnings.warn(
                f"{wrong:.0f} of {len(sizes) * (count - 1)} moves of molecules are expected to have taken a wrong "
                "image: the frames are too far apart for them. Distances within molecules are not affected",
                stacklevel=3,
            )
    return times, steps


def raw_to_xtc(
    replica: zarr.Group,
    target: str | Path,
    *,
    positions: str = "particles/positions",
    timestep: float | None = None,
    precision: float = 1000,
) -> list[Path]:
    """Write positions as an .xtc file, and the first frame as a .gro file beside it.

    The .gro file names the atoms, which an .xtc cannot, and viewers need it. It is left
    out if the replica has no topology for these atoms. Molecules stay whole and
    continuous, so they may leave the box. Frames are numbered in steps of the replica,
    or of `timestep`, the MD step in ps. Positions are rounded to 1 / `precision` nm; that of
    GROMACS is 1000 by default. The .gro file always has 0.001 nm. Returns the files written,
    and overwrites none.
    """
    target, x = Path(target), replica[positions]
    if not 0 < precision <= FINEST:
        raise ValueError(f"precision must be positive and at most {FINEST:.0f} units per nm, got {precision}")
    if target.suffix != ".xtc":
        raise ValueError(f"{target} must end in .xtc")
    if x.shape[2:] != (3,) or x.attrs.get("units") != "nm":
        raise ValueError(f"{x.path}: expected (time, atom, 3) in nm")
    if mask_of(replica, positions) is not None:
        raise ValueError(f"{x.path} has gaps, which an .xtc cannot mark")
    group = replica[positions.rpartition("/")[0]]
    times, steps = frame_labels(replica, group, x.shape[0], timestep)
    sources = [x] + ([group["box"]] if "box" in group else [])
    if sources[-1].attrs.get("units") != "nm":
        raise ValueError(f"{sources[-1].path}: expected a box in nm")
    if sources[-1].shape[0] != x.shape[0]:
        raise ValueError(f"{x.path}: the box has another length")
    outputs = [target]
    if "topology" in replica and len(replica["topology"].attrs.get("names", [])) == x.shape[1]:
        outputs.insert(0, target.with_suffix(".gro"))
    if taken := [str(p) for p in outputs if p.exists()]:
        raise FileExistsError(f"not overwritten: {taken}")

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".xtc-") as folder:
        drafts, cuts, n = [Path(folder) / p.name for p in outputs], shard_cuts(x), 0
        with XTCFile(str(drafts[-1]), "w") as f:
            for block, *rest in zip(*(read_blocks(a, cuts) for a in sources), strict=True):
                if not all((np.abs(b) < FAR).all() for b in (block, *rest)):
                    raise ValueError(f"{x.path}: positions or box not finite, or beyond {FAR} nm")
                boxes = rest[0] if rest else np.zeros((len(block), 3, 3), "f4")
                if n == 0 and len(drafts) > 1:
                    drafts[0].write_text(gro(replica["topology"], block[0], boxes[0]))
                for frame, box in zip(block.astype("f4"), boxes, strict=True):
                    check_neighbours(frame, precision, f"{x.path}, frame {n}")
                    f.write(frame, box, int(steps[n]), float(times[n]), precision)
                    n += 1
        for draft, output in zip(drafts, outputs, strict=True):
            os.link(draft, output)
    return outputs


def check_neighbours(frame: np.ndarray, precision: float, name: str) -> None:
    """Refuse a frame that the writer of MDAnalysis garbles, because each atom is far from the one before it.

    It looks the least distance between such neighbours up in a table, and beyond 2,642,245 units
    reads past the end of it. Atoms of a molecule are close enough. Ions, or one atom per
    residue, may not be. GROMACS writes such frames rightly, and those are also read rightly.
    """
    if len(frame) <= 9:  # stored as they are
        return
    if np.abs(np.diff(frame, axis=0)).sum(1).min() * precision > APART:
        raise ValueError(
            f"{name}: no atom is within {APART / precision:.3g} nm of the one before it, and "
            f"MDAnalysis would garble it at a precision of {precision:g}: choose a lower precision"
        )


def frame_labels(
    replica: zarr.Group, group: zarr.Group, count: int, timestep: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the time in ps and the 32-bit step number of each frame."""
    index = group.attrs.get("offset", 0) + group.attrs.get("every", 1) * np.arange(count)
    unit = PICOSECONDS[replica.attrs["dt_unit"]]
    times = (replica.attrs.get("t0", 0.0) + index * replica.attrs["dt"]) * unit
    if timestep is not None:
        index = np.rint(times / timestep).astype("i8")
        if (np.abs(index * timestep - times) > 1e-6 * timestep + 1e-12 * times).any():
            raise ValueError(f"the frames do not fall on steps of {timestep} ps")
    return times, (index + 2**31) % 2**32 - 2**31


def gro(topology: zarr.Group, x: np.ndarray, box: np.ndarray) -> str:
    """Return one frame as .gro text: fixed columns, names cut to 5 letters."""
    names, resnames = (topology.attrs[k] for k in ("names", "resnames"))
    (resids,) = read_blocks(topology["resids"], [0, len(x)])
    lines = [f"first frame, {topology.attrs['selection']}", f"{len(x):5d}"]
    rows = zip(resids, resnames, names, x.tolist(), strict=True)
    for n, (resid, resname, name, xyz) in enumerate(rows, 1):
        lines.append(
            f"{resid % 100000:5d}{resname[:5]:<5}{name[:5]:>5}{n % 100000:5d}" + "".join(f"{v:8.3f}" for v in xyz)
        )
    order = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    cell = [float(box[i, j]) for i, j in order]
    lines.append("".join(f"{v:10.5f}" for v in (cell if any(cell[3:]) else cell[:3])))
    return "\n".join(lines) + "\n"
