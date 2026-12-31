"""Check the trajectory importer on a run from MDAnalysisTests and on our own."""

import math
import warnings
from contextlib import nullcontext
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
import zarr
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
from MDAnalysis.transformations import unwrap
from MDAnalysis.transformations.nojump import NoJump
from MDAnalysisTests.datafiles import GRO
from MDAnalysisTests.datafiles import TPR
from MDAnalysisTests.datafiles import XTC

from malleate.colvar import colvar_to_raw
from malleate.rawstore import arrays
from malleate.rawstore import new_replica
from malleate.rawstore import write_array
from malleate.trajectory import clock_of
from malleate.trajectory import expected_wrong_moves
from malleate.trajectory import follow
from malleate.trajectory import precision_of
from malleate.trajectory import raw_to_xtc
from malleate.trajectory import trajectory_to_raw
from malleate.windowpack import build_pack
from malleate.windowpack import Windows

RUN = Path(__file__).parents[1] / "reference"


def add_run(raw, name, topology, trajectory, selection="protein", **attributes) -> None:
    """Import one run into its own replica, one step per 100 ps."""
    with new_replica(raw, name, dt=100, dt_unit="ps", **attributes) as replica:
        trajectory_to_raw(topology, trajectory, replica, selection=selection)


def test_positions_are_whole_and_unchanged(tmp_path: Path) -> None:
    """Atoms move only by whole box vectors, and no bond spans the box."""
    add_run(tmp_path / "raw", "adk", TPR, XTC, system="adk")
    root = zarr.open_group(tmp_path / "raw", mode="r")
    x, box = root["adk/particles/positions"][:], root["adk/particles/box"][:]
    universe = mda.Universe(TPR, XTC)
    atoms = universe.select_atoms("protein")
    original = np.stack([atoms.positions.copy() for _ in universe.trajectory]) / 10
    shift = np.einsum("tai,tij->taj", x - original, np.linalg.inv(box))
    np.testing.assert_allclose(shift, np.round(shift), atol=1e-4)
    assert np.abs(shift).max() > 0.5

    i, j = root["adk/topology/bonds"][:].T
    assert np.linalg.norm(x[:, i] - x[:, j], axis=2).max() < 0.25
    split = np.linalg.norm(original[:, i] - original[:, j], axis=2).max(1)
    assert (split > 5).all()
    assert root["adk"].attrs["dt"] == pytest.approx(100)
    assert root["adk"].attrs["dt_unit"] == "ps"
    assert root["adk/topology"].attrs["names"] == atoms.names.tolist()


def test_store_feeds_windows(tmp_path: Path) -> None:
    """Two converted runs pack and sample; averaging undeclared positions is refused."""
    for replica in ("run1", "run2"):
        add_run(tmp_path / "raw", replica, TPR, XTC, selection="name CA")
    pack = build_pack(tmp_path / "raw", tmp_path, ["particles/positions"])
    windows = Windows(pack, ["run1", "run2"], n=3, lag=2)
    assert len(windows) == 2 * (10 - 4)
    assert windows[[0, 11]].x["particles/positions"].shape == (2, 3, 214, 3)
    with pytest.raises(ValueError, match="cannot average"):
        build_pack(tmp_path / "raw", tmp_path, ["particles/positions"], every=2, average=2)


def test_irregular_clock_is_refused_and_cleaned_up(tmp_path: Path) -> None:
    """A repeated frame stops the run and leaves no replica behind."""
    universe = mda.Universe(TPR, XTC)
    with mda.Writer(str(tmp_path / "twice.xtc"), len(universe.atoms)) as writer:
        for step in (0, 1, 2, 2, 3):
            universe.trajectory[step]
            writer.write(universe.atoms)
    with pytest.raises(ValueError, match="time 3 is 0 ps after"):
        add_run(tmp_path / "raw", "a", TPR, tmp_path / "twice.xtc")
    assert "a" not in zarr.open_group(tmp_path / "raw", mode="r")


def test_wrong_topology_and_duplicates_are_refused(tmp_path: Path) -> None:
    """Atom counts must match, bonds must be known, and names are used once."""
    universe = mda.Universe(TPR, XTC)
    protein = universe.select_atoms("protein")
    protein.write(str(tmp_path / "protein.xtc"), frames="all")
    with pytest.raises(ValueError, match="number of atoms"):
        add_run(tmp_path / "raw", "a", TPR, tmp_path / "protein.xtc")
    with pytest.raises(AttributeError, match="bonds"):
        add_run(tmp_path / "raw", "a", GRO, XTC)
    add_run(tmp_path / "raw", "a", TPR, XTC, selection="name CA")
    with pytest.raises(FileExistsError):
        add_run(tmp_path / "raw", "a", TPR, XTC, selection="name CA")


def test_failed_first_run_does_not_block_the_store(tmp_path: Path) -> None:
    """A first run with a repeated first frame leaves nothing that stops a good one."""
    universe = mda.Universe(TPR, XTC)
    with mda.Writer(str(tmp_path / "twice.xtc"), len(universe.atoms)) as writer:
        for step in (0, 0, 1):
            universe.trajectory[step]
            writer.write(universe.atoms)
    with pytest.raises(ValueError, match="time 1 is 0 ps after"):
        add_run(tmp_path / "raw", "bad", TPR, tmp_path / "twice.xtc")
    add_run(tmp_path / "raw", "good", TPR, XTC, selection="name CA")
    assert list(zarr.open_group(tmp_path / "raw", mode="r").group_keys()) == ["good"]


def test_every_array_is_checksummed_and_sealed(tmp_path: Path) -> None:
    """Box and topology get the same protection as positions."""
    add_run(tmp_path / "raw", "a", TPR, XTC, selection="name CA")
    found = arrays(zarr.open_group(tmp_path / "raw", mode="r"))
    assert len(found) == 5
    assert all("crc32c" in str(a.metadata.codecs).lower() for a in found)
    assert all("sha256" in a.attrs for a in found)


@pytest.fixture(scope="module")
def drifting(tmp_path_factory) -> Path:
    """Shift the sample run along all three vectors of its skewed box, to cross it."""
    path = tmp_path_factory.mktemp("drift") / "drift.xtc"
    universe = mda.Universe(TPR, XTC)
    shift = np.array([1 / 6, 1 / 8, -1 / 7]) @ universe.trajectory[0].triclinic_dimensions
    with mda.Writer(str(path), len(universe.atoms)) as writer:
        for k, _ in enumerate(universe.trajectory):
            universe.atoms.positions = universe.atoms.positions + k * shift
            universe.atoms.wrap(compound="atoms")
            writer.write(universe.atoms)
    return path


def test_molecules_do_not_jump(tmp_path: Path, drifting: Path) -> None:
    """A molecule that crosses the box moves on, as MDAnalysis's NoJump has it."""
    add_run(tmp_path / "raw", "a", TPR, drifting)
    group = zarr.open_group(tmp_path / "raw", mode="r")["a/particles"]
    x = group["positions"][:]
    box = group["box"][0]
    assert np.abs(box - np.diag(np.diag(box))).max() > 1  # the box is not rectangular
    centre = np.diff(x.mean(1), axis=0) - np.array([1 / 6, 1 / 8, -1 / 7]) @ box
    assert np.abs(centre).max() < 0.3
    assert 0.1 < group.attrs["furthest_move"] < 0.4

    universe = mda.Universe(TPR, str(drifting), convert_units=False)
    protein = universe.select_atoms("protein")
    universe.trajectory.add_transformations(unwrap(protein), NoJump())
    reference = np.stack([protein.positions.copy() for _ in universe.trajectory])
    np.testing.assert_allclose(x, reference, atol=1e-5)


def test_values_that_need_no_shift_keep_their_bits(tmp_path: Path) -> None:
    """Positions differ from the file by whole box vectors or not at all."""
    add_run(tmp_path / "raw", "a", TPR, XTC)
    x = zarr.open_group(tmp_path / "raw", mode="r")["a/particles/positions"][:]
    universe = mda.Universe(TPR, XTC, convert_units=False)
    protein = universe.select_atoms("protein")
    stored = np.stack([protein.positions.copy() for _ in universe.trajectory])
    still = np.abs(x - stored).max(2) < 0.5
    assert 0.1 < still.mean() < 0.99
    np.testing.assert_array_equal(x[still], stored[still])


def reference_run(raw: Path, trajectory: str, **options) -> zarr.Group:
    """Import a trajectory and the PLUMED output of the reference run together."""
    with new_replica(raw, "w", dt=0.02, dt_unit="ps") as replica:
        source = RUN / trajectory
        trajectory_to_raw(RUN / "md.tpr", source, replica, selection="all", **options)
        colvar_to_raw(RUN / "COLVAR", replica)
    return zarr.open_group(raw, mode="r")["w"]


@pytest.mark.parametrize(("trajectory", "every", "error"), [("md.xtc", 5, 2e-3), ("md.trr", 50, 2e-6)])
def test_positions_agree_with_plumed_step_by_step(tmp_path: Path, trajectory: str, every: int, error: float) -> None:
    """A distance from the positions equals the one PLUMED printed at the same step."""
    run = reference_run(tmp_path / "raw", trajectory, timestep=0.002)
    assert dict(run["particles"].attrs)["every"] == every
    x, box = (run[f"particles/{k}"][:].astype("f8") for k in ("positions", "box"))
    apart = np.einsum("ti,tij->tj", x[:, 3] - x[:, 0], np.linalg.inv(box))
    apart = np.einsum("ti,tij->tj", apart - np.rint(apart), box)
    distance, printed = np.linalg.norm(apart, axis=1), run["colvar/d1"][:]
    np.testing.assert_allclose(distance, printed[::every], atol=error)
    assert np.abs(distance[1:] - printed[:-1:every]).max() > 0.05


def test_velocities_and_forces(tmp_path: Path) -> None:
    """A .trr keeps velocities in nm/ps and forces in kJ/(mol nm)."""
    run = reference_run(tmp_path / "raw", "md.trr")
    universe = mda.Universe(RUN / "md.tpr", RUN / "md.trr")  # in Angstrom
    for name, factor in (("velocities", 0.1), ("forces", 10)):
        want = np.stack([getattr(f, name).copy() for f in universe.trajectory]) * factor
        got = run[f"particles/{name}"]
        np.testing.assert_allclose(got[:], want, rtol=1e-6)
        assert got.attrs["units"] == {"velocities": "nm/ps"}.get(name, "kJ/(mol nm)")
    x = run["particles/positions"][:]
    v = run["particles/velocities"][:]
    assert np.abs(v).max() < 10 and np.abs(np.diff(x, axis=0)).max() < 1


def test_frames_with_other_contents_are_refused(tmp_path: Path) -> None:
    """Velocities saved at another interval than positions stop the run."""
    universe = mda.Universe(RUN / "md.tpr", RUN / "md.trr")
    with mda.Writer(str(tmp_path / "x.trr"), len(universe.atoms)) as writer:
        for frame in universe.trajectory[:4]:
            frame.has_velocities = frame.frame % 2 == 0
            writer.write(universe.atoms)
    with (
        pytest.raises(ValueError, match="saved at other steps"),
        new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ps") as replica,
    ):
        trajectory_to_raw(RUN / "md.tpr", tmp_path / "x.trr", replica, selection="all")


def test_step_numbers_give_exact_times() -> None:
    """Long runs need step numbers, which are unwrapped from 32 bits and checked."""
    steps = 2**31 - 1500 + 500 * np.arange(8)  # passes the largest 32-bit integer
    exact = steps * 0.002
    times = exact.astype("f4").astype("f8")
    stored = (steps + 2**31) % 2**32 - 2**31
    got, resolution = clock_of(times, stored, 0.002)
    np.testing.assert_allclose(got, exact, rtol=1e-15)
    assert resolution < 1e-8 and clock_of(times, stored, None)[1] == 1
    with pytest.raises(ValueError, match="do not give the file's times"):
        clock_of(times, stored, 0.0021)


def test_one_clock_serves_the_whole_run(tmp_path: Path) -> None:
    """Positions and collective variables of one run meet in the same windows."""
    run = reference_run(tmp_path / "raw", "md.xtc")
    names = ["particles/positions", "colvar/phi"]
    pack = build_pack(tmp_path / "raw", tmp_path, names, every=5)
    batch = Windows(pack, ["w"], n=3, lag=10)[[0, 7]]
    assert batch.x["particles/positions"].shape == (2, 3, 663, 3)
    np.testing.assert_array_equal(batch.start, [0, 35])
    want = run["colvar/phi"][:][[[0, 10, 20], [35, 45, 55]]]
    np.testing.assert_array_equal(batch.x["colvar/phi"], want.astype("f4"))


@pytest.mark.parametrize("trajectory", ["md.xtc", "md.trr"])
def test_xtc_there_and_back(tmp_path: Path, trajectory: str) -> None:
    """One export rounds to 0.001 nm; after that, nothing changes any more."""
    source, runs = RUN / trajectory, []
    for i in range(3):
        with new_replica(tmp_path / f"raw{i}", "r", dt=0.02, dt_unit="ps") as replica:
            trajectory_to_raw(RUN / "md.tpr", source, replica, selection="all")
        runs.append(replica["particles"])
        source = tmp_path / f"{i}.xtc"
        written = raw_to_xtc(replica, source)
        assert written == [source.with_suffix(".gro"), source]
    x = [run["positions"][:] for run in runs]
    assert 0 < np.abs(x[1] - x[0]).max() < 0.0005 + 1e-6
    for name in ("positions", "box"):
        assert runs[1][name].attrs["sha256"] == runs[2][name].attrs["sha256"]
    np.testing.assert_array_equal(runs[1]["box"][:], runs[0]["box"][:])
    for key in ("every", "offset"):
        assert len({run.attrs[key] for run in runs}) == 1
    assert (tmp_path / "1.xtc").read_bytes() == (tmp_path / "2.xtc").read_bytes()
    assert (tmp_path / "1.gro").read_text() == (tmp_path / "2.gro").read_text()


def test_xtc_of_a_selection_in_a_skewed_box(tmp_path: Path, drifting: Path) -> None:
    """The pair of files opens together, with the right atoms, box and times."""
    add_run(tmp_path / "raw", "a", TPR, drifting)
    replica = zarr.open_group(tmp_path / "raw", mode="r")["a"]
    structure, trajectory = raw_to_xtc(replica, tmp_path / "a.xtc")
    both = mda.Universe(str(structure), str(trajectory), convert_units=False)
    want = mda.Universe(TPR, str(drifting), convert_units=False)
    protein = want.select_atoms("protein")
    assert both.atoms.names.tolist() == protein.names.tolist()
    assert both.atoms.resids.tolist() == protein.resids.tolist()
    x = replica["particles/positions"][:]
    for i, (got, ref) in enumerate(zip(both.trajectory, want.trajectory, strict=True)):
        np.testing.assert_allclose(got.positions, x[i], atol=0.00051)
        np.testing.assert_array_equal(got.dimensions, ref.dimensions)
        assert got.time == pytest.approx(ref.time, rel=1e-6)
    alone = mda.Universe(str(structure), convert_units=False)
    np.testing.assert_allclose(alone.atoms.positions, x[0], atol=0.00051)
    want.trajectory[0]
    np.testing.assert_allclose(alone.dimensions, want.dimensions, atol=1e-3)


def test_runs_without_a_box(tmp_path: Path) -> None:
    """A molecule in vacuum has no box to be whole in, and goes both ways."""
    x = np.random.default_rng(0).normal(size=(6, 663, 3)).round(3).astype("f4") * 9
    with XTCFile(str(tmp_path / "vacuum.xtc"), "w") as f:
        for i in range(6):
            f.write(x[i], np.zeros((3, 3), "f4"), i, 0.5 * i, 1000)
    source, seen = tmp_path / "vacuum.xtc", []
    for i in range(2):
        with new_replica(tmp_path / f"raw{i}", "r", dt=0.5, dt_unit="ps") as replica:
            trajectory_to_raw(RUN / "md.tpr", source, replica, selection="all")
        group = replica["particles"]
        assert sorted(group.array_keys()) == ["positions"]
        assert "furthest_move" not in group.attrs
        seen.append(group["positions"].attrs["sha256"])
        source = raw_to_xtc(replica, tmp_path / f"{i}.xtc")[1]
    np.testing.assert_allclose(group["positions"][:], x, atol=0.00051)
    assert seen[0] == seen[1]


def predicted(raw: Path, x: np.ndarray, *, units="nm", clock=(5, 10), **attributes):
    """Write positions that no simulation gave, without a topology."""
    with new_replica(raw, "r", **attributes) as replica:
        every, offset = clock
        group = replica.create_group("m", attributes={"every": every, "offset": offset})
        write_array(group, "x", x.astype("f4"), units=units)
    return replica


def labels(path: Path) -> list[tuple[int, float]]:
    """Return the step number and time of each frame of an .xtc file."""
    with XTCFile(str(path)) as f:
        return [(frame.step, frame.time) for frame in f]


def test_times_and_step_numbers_of_an_xtc(tmp_path: Path) -> None:
    """Frames carry ps and 32-bit steps, which the importer reads back."""
    x = np.zeros((3, 4, 3))
    replica = predicted(tmp_path / "a", x, dt=2, dt_unit="ns", t0=1)
    assert raw_to_xtc(replica, tmp_path / "a.xtc", positions="m/x") == [tmp_path / "a.xtc"]
    assert labels(tmp_path / "a.xtc") == [(10, 21e3), (15, 31e3), (20, 41e3)]
    raw_to_xtc(replica, tmp_path / "b.xtc", positions="m/x", timestep=0.5)
    assert [step for step, _ in labels(tmp_path / "b.xtc")] == [42000, 62000, 82000]
    with pytest.raises(ValueError, match="do not fall on steps of 0.299 ps"):
        raw_to_xtc(replica, tmp_path / "c.xtc", positions="m/x", timestep=0.299)

    replica = predicted(tmp_path / "b", x, dt=1, dt_unit="ps", clock=(2**29, 2**30))
    raw_to_xtc(replica, tmp_path / "d.xtc", positions="m/x")
    steps, times = map(np.array, zip(*labels(tmp_path / "d.xtc"), strict=True))
    assert steps.tolist() == [2**30, 2**30 + 2**29, -(2**31)]
    np.testing.assert_array_equal(clock_of(times, steps, 1.0)[0], times)


def test_bad_xtc_exports_leave_nothing(tmp_path: Path) -> None:
    """What an .xtc cannot hold, damage and existing files raise."""
    clock = {"dt": 1, "dt_unit": "ps"}
    x = np.zeros((3, 4, 3))
    good = predicted(tmp_path / "a", x, **clock)
    folder = tmp_path / "out"
    folder.mkdir()
    cases = [
        (good, "a.trr", "must end in .xtc"),
        (predicted(tmp_path / "b", x, units="A", **clock), "a.xtc", "in nm"),
        (predicted(tmp_path / "c", x[..., :2], **clock), "a.xtc", "in nm"),
        (predicted(tmp_path / "d", x * np.nan, **clock), "a.xtc", "not finite"),
        (predicted(tmp_path / "g", x - 3e6, **clock), "a.xtc", "or beyond 999 nm"),
    ]
    boxed = predicted(tmp_path / "h", x, **clock)
    write_array(boxed["m"], "box", np.full((3, 3, 3), np.nan, "f4"), units="nm")
    cases.append((boxed, "a.xtc", "box not finite"))
    named = predicted(tmp_path / "i", x - 1500, **clock)
    write_array(named.create_group("topology"), "resids", np.ones(4, "i8"))
    named["topology"].attrs.update(dict.fromkeys(("names", "resnames"), ["C"] * 4))
    named["topology"].attrs["selection"] = "all"
    cases.append((named, "a.xtc", "or beyond 999 nm"))
    gappy = predicted(tmp_path / "e", x, **clock)
    write_array(gappy["m"], "x_ok", np.ones((3, 4), bool))
    cases.append((gappy, "a.xtc", "has gaps"))
    edited = predicted(tmp_path / "f", x, **clock)
    edited["m/x"][1, 1, 1] = 5
    cases.append((edited, "a.xtc", "differ from what was sealed"))
    for replica, name, error in cases:
        with pytest.raises(ValueError, match=error):
            raw_to_xtc(replica, folder / name, positions="m/x")
        assert not list(folder.iterdir())
    raw_to_xtc(good, folder / "a.xtc", positions="m/x")
    with pytest.raises(FileExistsError, match="a.xtc"):
        raw_to_xtc(good, folder / "a.xtc", positions="m/x")


SKEWED = {
    "cube": np.eye(3),
    "dodecahedron": np.array([[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0.5**0.5]]),
    "octahedron": np.array([[1, 0, 0], [1 / 3, 8**0.5 / 3, 0], [-1 / 3, 2**0.5 / 3, 6**0.5 / 3]]),
}


def write_run(folder: Path, x: np.ndarray, boxes: np.ndarray, size: int) -> tuple[Path, Path]:
    """Write true positions as GROMACS might: each atom wrapped by itself. Chains of `size` atoms are bonded."""
    count = x.shape[1]
    u = mda.Universe.empty(count, count // size, atom_resindex=np.arange(count) // size, trajectory=True)
    for name, values in (("name", ["C"] * count), ("resname", ["MOL"] * (count // size)), ("masses", np.ones(count))):
        u.add_TopologyAttr(name, values)
    u.add_TopologyAttr("resid", np.arange(count // size) + 1)
    u.add_TopologyAttr("bonds", [(i, i + 1) for i in range(count) if (i + 1) % size])
    with warnings.catch_warnings(action="ignore"):  # about fields of a PDB file that nothing here needs
        u.atoms.write(str(folder / "run.pdb"), bonds="all")
    with XTCFile(str(folder / "run.xtc"), "w") as f:
        for k, (frame, box) in enumerate(zip(x, boxes, strict=True)):
            inside = frame - np.floor(frame @ np.linalg.inv(box)) @ box
            f.write(inside.astype("f4"), box.astype("f4"), k, float(k), 1000)
    return folder / "run.pdb", folder / "run.xtc"


def import_run(folder: Path, x: np.ndarray, boxes: np.ndarray, size: int, selection: str = "all") -> zarr.Group:
    """Write such a run, and import it."""
    files = write_run(folder, x, boxes, size)
    with new_replica(folder / "raw", "a", dt=1, dt_unit="ps") as replica:
        trajectory_to_raw(*files, replica, selection=selection)
    return replica["particles"]


@pytest.mark.parametrize("shape", SKEWED)
def test_molecules_are_followed_in_boxes_of_every_shape(tmp_path: Path, shape: str) -> None:
    """Any move by less than half the shortest box vector comes back as it was, and molecules stay whole."""
    rng, box = np.random.default_rng(0), 5 * SKEWED[shape]
    steps = rng.normal(size=(20, 60, 1, 3))
    steps *= 2.4 * rng.random((20, 60, 1, 1)) / np.linalg.norm(steps, axis=3, keepdims=True)  # nm, of 2.5
    start = (rng.random((60, 1, 3)) @ box) + rng.normal(size=(60, 4, 3)) * 0.05
    x = (start + np.concatenate([np.zeros((1, 60, 1, 3)), steps.cumsum(0)])).reshape(21, 240, 3)
    group = import_run(tmp_path, x, np.repeat(box[None], 21, 0), 4)
    got = group["positions"][:].astype("f8")
    images = (x - got)[0] @ np.linalg.inv(box)  # each molecule may start in another image
    np.testing.assert_allclose(images, np.rint(images), atol=1e-3)
    np.testing.assert_allclose(got + np.rint(images) @ box, x, atol=0.002)
    assert 0.45 < group.attrs["furthest_move"] < 0.5


def test_a_box_told_by_other_vectors_moves_nothing(tmp_path: Path) -> None:
    """A deformed box is described anew once it leans too far: the atoms stay where they are."""
    box, rng = np.array([[4.0, 0, 0], [2, 4, 0], [0, 0, 4]]), np.random.default_rng(1)
    x = (rng.random((40, 1, 3)) * 12 + rng.normal(size=(40, 2, 3)) * 0.05).reshape(80, 3)
    other = box - [[0, 0, 0], [4, 0, 0], [0, 0, 0]]  # the second vector less the first spans the same lattice
    group = import_run(tmp_path, np.repeat(x[None], 4, 0), np.array([box, box, other, other]), 2)
    np.testing.assert_allclose(group["positions"][:], group["positions"][:1].repeat(4, 0), atol=0.0021)


def test_molecules_longer_than_the_box_are_made_whole(tmp_path: Path) -> None:
    """A stretched chain of 18 nm in a skewed box of 4 nm is whole in every frame."""
    way = np.cumsum(np.tile([0.1, 0.08, 0.075], (120, 1)), 0)
    x = way + np.arange(5)[:, None, None] * np.array([0.3, -0.2, 0.4])
    group = import_run(tmp_path, x, np.repeat(4 * SKEWED["dodecahedron"][None], 5, 0), 120)
    got = group["positions"][:].astype("f8")
    np.testing.assert_allclose(got - got[:, :1], x - x[:, :1], atol=0.002)


def test_every_molecule_of_a_solvated_protein_stays_whole(tmp_path: Path) -> None:
    """Water that moves far in 100 ps chooses one image per molecule, not one per atom."""
    add_run(tmp_path / "raw", "a", TPR, XTC, selection="all")
    replica = zarr.open_group(tmp_path / "raw", mode="r")["a"]
    x, box = (replica[f"particles/{k}"][:].astype("f8") for k in ("positions", "box"))
    names = np.array(replica["topology"].attrs["resnames"])
    water = x[:, names == "SOL"].reshape(10, -1, 4, 3)
    assert np.linalg.norm(water - water[:, :, :1], axis=3).max() < 0.11
    moves = np.diff(water.mean(2), axis=0)
    nearer = np.stack([np.linalg.norm(moves - k @ box[0], axis=2) for k in np.array([*np.ndindex(3, 3, 3)]) - 1])
    assert (np.linalg.norm(moves, axis=2) < nearer.min(0) + 0.01).all()


def test_virtual_sites_and_a_late_start(tmp_path: Path) -> None:
    """The fourth site of TIP4P water has no bond, yet stays in its molecule; the run starts at 100 ps."""
    with new_replica(tmp_path / "raw", "a", dt=0.1, dt_unit="ps", t0=100) as replica:
        trajectory_to_raw(RUN / "tip4p.tpr", RUN / "tip4p.xtc", replica, selection="all", timestep=0.002)
    water = replica["particles/positions"][:].reshape(21, 221, 4, 3)
    assert replica["topology"].attrs["names"][3] == "MW"
    assert np.linalg.norm(water - water[:, :, :1], axis=3).max() < 0.11
    assert replica["particles"].attrs["offset"] == 0
    assert replica["topology/bonds"].shape == (2 * 221, 2)


def test_a_topology_without_all_bonds_is_refused(tmp_path: Path) -> None:
    """A PDB file lists some bonds only, and what is not listed cannot be made whole."""
    box = np.repeat(4 * np.eye(3)[None], 3, 0)
    topology, trajectory = write_run(tmp_path, np.random.default_rng(0).random((3, 12, 3)), box, 4)
    lines = topology.read_text().splitlines(keepends=True)
    bonds = [k for k, line in enumerate(lines) if line.startswith("CONECT")]
    topology.write_text("".join(line for k, line in enumerate(lines) if k not in bonds[4:]))
    with (
        pytest.raises(ValueError, match="no bonds for 2 residues, such as MOL 2"),
        new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ps") as replica,
    ):
        trajectory_to_raw(topology, trajectory, replica, selection="all")
    topology.write_text("".join(line for line in topology.read_text().splitlines(True) if "CRYST1" not in line))
    x = np.random.default_rng(1).random((3, 12, 3)).astype("f4")
    with XTCFile(str(tmp_path / "vacuum.xtc"), "w") as f:
        for k in range(3):
            f.write(x[k], np.zeros((3, 3), "f4"), k, float(k), 1000)
    with new_replica(tmp_path / "raw", "b", dt=1, dt_unit="ps") as replica:  # nothing to be whole in
        trajectory_to_raw(topology, tmp_path / "vacuum.xtc", replica, selection="all")
    np.testing.assert_allclose(replica["particles/positions"][:], x, atol=0.0006)


def test_step_0_need_not_be_at_time_0() -> None:
    """A start time, or laps of the 32-bit counter, come from the first frame if it can tell them."""
    steps = 50 * np.arange(5)
    late = (100 + steps * 0.002).astype("f4").astype("f8")
    np.testing.assert_allclose(clock_of(late, steps, 0.002)[0], 100 + steps * 0.002, rtol=1e-14)
    laps = (2**33 + steps * 1000) * 0.002  # 17 us, where FP32 resolves 2 ps
    got, _ = clock_of(laps.astype("f4").astype("f8"), steps * 1000, 0.002)
    np.testing.assert_allclose(got, laps, rtol=1e-14)
    with pytest.raises(ValueError, match="do not give the file's times"):
        clock_of(late + 0.001, steps, 0.002)
    later = (50_000 + steps * 0.002).astype("f4").astype("f8")  # FP32 resolves two steps here
    np.testing.assert_allclose(clock_of(later, steps, 0.002, 50_000)[0], 50_000 + steps * 0.002, rtol=1e-14)
    with pytest.raises(ValueError, match="the first differs by 50000 ps. If step 0 was at that time, pass it as `t0`"):
        clock_of(later, steps, 0.002)


def test_exports_check_all_that_they_write(tmp_path: Path) -> None:
    """The box has units too, residue numbers have a seal, and a topology may lack names."""
    clock, x = {"dt": 1, "dt_unit": "ps"}, np.zeros((3, 4, 3))
    boxed = predicted(tmp_path / "a", x, **clock)
    write_array(boxed["m"], "box", np.full((3, 3, 3), 50, "f4"), units="A")
    with pytest.raises(ValueError, match="a box in nm"):
        raw_to_xtc(boxed, tmp_path / "a.xtc", positions="m/x")
    named = predicted(tmp_path / "b", x, **clock)
    resids = write_array(named.create_group("topology"), "resids", np.ones(4, "i8"), dimensions=["atom"])
    assert raw_to_xtc(named, tmp_path / "b.xtc", positions="m/x") == [tmp_path / "b.xtc"]
    named["topology"].attrs.update({"names": ["C"] * 4, "resnames": ["M"] * 4, "selection": "all"})
    resids[1] = 7
    with pytest.raises(ValueError, match="differ from what was sealed"):
        raw_to_xtc(named, tmp_path / "c.xtc", positions="m/x")
    assert {p.name for p in tmp_path.iterdir()} == {"a", "b", "b.xtc"}


@pytest.mark.parametrize("selection", ["all", "index 0 11 12 30"])
def test_molecules_may_turn(tmp_path: Path, selection: str) -> None:
    """A rod of 3.3 nm that turns end over end about its centre stays in place, also if only its ends are selected."""
    rng, box = np.random.default_rng(3), 6 * SKEWED["dodecahedron"]
    ways = rng.normal(size=(15, 20, 1, 3))
    ways /= np.linalg.norm(ways, axis=3, keepdims=True)
    x = (rng.random((20, 1, 3)) @ box + 0.3 * (np.arange(12) - 5.5)[:, None] * ways).reshape(15, 240, 3)
    group = import_run(tmp_path, x, np.repeat(box[None], 15, 0), 12, selection)
    x = x if selection == "all" else x[:, [0, 11, 12, 30]]
    images = (x - group["positions"][:])[0] @ np.linalg.inv(box)
    np.testing.assert_allclose(group["positions"][:] + np.rint(images) @ box, x, atol=0.002)
    assert group.attrs["furthest_move"] < 0.001


@pytest.mark.parametrize("ratio", [0.6, 2.1])
def test_a_box_may_change_its_size_at_once(tmp_path: Path, ratio: float) -> None:
    """Molecules go with a box that shrinks to 0.6 or grows to 2.1 of its size from one frame to the next."""
    rng, box = np.random.default_rng(4), 12 * SKEWED["dodecahedron"]
    boxes, inner = np.array([box, ratio * box, ratio * box]), rng.normal(size=(50, 3, 3)) * 0.05
    centres = 0.1 + 0.8 * rng.random((50, 1, 3))  # clear of the walls, so that no molecule starts split
    x = np.stack([(centres @ b + inner).reshape(-1, 3) for b in boxes])
    got = import_run(tmp_path, x, boxes, 3)["positions"][:]
    np.testing.assert_allclose(got, x, atol=0.002)


def test_bonds_are_needed_for_what_is_selected(tmp_path: Path) -> None:
    """Water without bonds does not stand in the way of a peptide that has all of its own."""
    box = np.repeat(4 * np.eye(3)[None], 3, 0)
    topology, trajectory = write_run(tmp_path, np.random.default_rng(0).random((3, 12, 3)), box, 4)
    lines = topology.read_text().splitlines(keepends=True)
    bonds = [k for k, line in enumerate(lines) if line.startswith("CONECT")]
    topology.write_text("".join(line for k, line in enumerate(lines) if k not in bonds[4:]))
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ps") as replica:
        trajectory_to_raw(topology, trajectory, replica, selection="resid 1")
    assert replica["particles/positions"].shape == (3, 4, 3)


def test_a_small_start_is_kept_in_a_long_run() -> None:
    """A run that starts at 0.01 ps and is read from 100 ns on, where FP32 resolves 0.008 ps."""
    steps = 50_000_000 + 5000 * np.arange(5)
    times = (0.01 + steps * 0.002).astype("f4").astype("f8")
    np.testing.assert_allclose(clock_of(times, steps, 0.002, 0.01)[0], 0.01 + steps * 0.002, rtol=1e-14)
    whole = 2**32 + steps  # the counter has 32 bits, and starts again after 8.6 us
    for t0 in (0.01, 1000):
        times = (t0 + whole * 0.002).astype("f4").astype("f8")
        np.testing.assert_allclose(clock_of(times, steps, 0.002, t0)[0], t0 + whole * 0.002, rtol=1e-14)


def test_ions_need_no_bonds(tmp_path: Path) -> None:
    """A topology without a word on bonds serves for residues of one atom each."""
    box = np.repeat(5 * np.eye(3)[None], 4, 0)
    x = np.random.default_rng(0).random((1, 9, 3)) * 5 + 0.4 * np.arange(4)[:, None, None]
    topology, trajectory = write_run(tmp_path, x, box, 1)
    assert "CONECT" not in topology.read_text()
    with new_replica(tmp_path / "raw", "a", dt=1, dt_unit="ps") as replica:
        trajectory_to_raw(topology, trajectory, replica, selection="all")
    np.testing.assert_allclose(replica["particles/positions"][:], x, atol=0.002)


@pytest.mark.parametrize(("spread", "tolerance"), [(0.09, None), (0.14, 0.35), (0.18, 0.2)])
def test_wrong_moves_can_be_expected(tmp_path: Path, spread: float, tolerance: float | None) -> None:
    """Molecules that wander at random: how many were followed wrongly can be told from the moves that were stored."""
    rng, box = np.random.default_rng(11), 5 * SKEWED["dodecahedron"]
    steps = rng.normal(scale=5 * spread, size=(40, 400, 1, 3))
    x = rng.random((400, 1, 3)) @ box + np.concatenate([np.zeros((1, 400, 1, 3)), steps.cumsum(0)])
    x = (x + [[-0.05, 0, 0], [0.05, 0, 0]]).reshape(41, 800, 3)
    few = pytest.warns(UserWarning, match="moves of molecules are expected") if tolerance else nullcontext()
    with few:
        group = import_run(tmp_path, x, np.repeat(box[None], 41, 0), 2)
    moves = np.diff(group["positions"][:].astype("f8")[:, ::2], axis=0)
    wrong = (np.abs(moves - np.diff(x[:, ::2], axis=0)) > 0.01).any(2).sum()
    if tolerance is None:
        assert wrong == 0 and group.attrs["expected_wrong_moves"] < 0.1
    else:
        assert wrong > 20 and abs(group.attrs["expected_wrong_moves"] / wrong - 1) < tolerance


def wander(steps: np.ndarray, boxes: np.ndarray) -> tuple[int, float]:
    """Follow molecules on known paths; return how many moves went wrong, and how many were expected to."""
    x = np.random.default_rng(0).random((steps.shape[1], 3)) @ boxes[0] + steps.cumsum(0)
    paths = np.concatenate([x[:1] - steps[0], x])
    molecule, before, wrong, moves, outer = np.arange(steps.shape[1]), None, 0, 0.0, 0.0
    for k, (here, box) in enumerate(zip(paths, boxes, strict=True)):
        inside = here @ np.linalg.inv(box)
        inside -= np.floor(inside)
        if k:
            images, _, moved = follow(inside, before, molecule, box)
            inside = inside - images
            wrong += int((np.abs(moved - (here - paths[k - 1])) > 1e-6).any(1).sum())
            moves, outer = moves + moved, outer + moved[:, :, None] * moved[:, None]
        before = inside
    return wrong, expected_wrong_moves(moves, outer, np.ones(len(molecule)), len(steps), boxes)


@pytest.mark.parametrize("case", ["free", "plane", "pore", "half bound", "drift", "few frames"])
def test_wrong_moves_are_expected_where_they_happen(case: str) -> None:
    """In a membrane, in a pore, beside molecules that are bound, and in a stream."""
    rng, frames = np.random.default_rng(13), 5 if case == "few frames" else 500
    steps = rng.normal(scale=0.16, size=(frames, 60_000 // frames, 3))
    if case == "plane":
        steps[:, :, 2] *= 0.05
    if case == "pore":
        steps[:, :, :2] *= 0.05
        steps *= 1.1
    if case == "half bound":
        steps[:, ::2] *= 0.1
    if case == "drift":
        steps = steps * 0.2 + [0.35, 0, 0]
    wrong, expected = wander(5 * steps, np.repeat(5 * np.eye(3)[None], frames + 1, 0))
    if case == "drift":
        assert wrong == 0 and expected < 1
    else:
        assert wrong > 50 and 0.7 < expected / wrong < 1.6


def test_wrong_moves_in_a_box_that_shrinks() -> None:
    """The later frames of a box that halves are the dangerous ones."""
    steps = np.random.default_rng(14).normal(scale=1.0, size=(200, 300, 3))
    boxes = np.linspace(12, 6, 201)[:, None, None] * np.eye(3)
    kind, count = np.zeros((300, 3)), len(steps)
    outer = np.repeat(count * np.eye(3)[None], 300, 0)
    told = expected_wrong_moves(kind, outer, np.ones(300), count, boxes)
    true = sum(300 * 6 * math.erfc(box[0, 0] / 2 / 2**0.5) / 2 for box in boxes[1:])
    assert told == pytest.approx(true, rel=0.15)


def test_few_that_run_do_not_hide_among_many_that_rest() -> None:
    """Molecules of each size are judged by themselves."""
    sizes = np.array([3] + [1] * 1000)  # one moves by 0.9 nm per axis and frame in a cube of 5 nm
    outer = 59 * np.where(sizes == 3, 0.9, 0.01)[:, None, None] ** 2 * np.eye(3)
    beyond = sum(
        count * math.erfc(d / 2 / 0.9 / 2**0.5) / 2 for count, d in ((6, 5), (12, 5 * 2**0.5), (8, 5 * 3**0.5))
    )
    told = expected_wrong_moves(np.zeros((1001, 3)), outer, sizes, 59, np.repeat(5 * np.eye(3)[None], 60, 0))
    assert told == pytest.approx(59 * beyond, rel=1e-9)


@pytest.mark.parametrize("precision", [100, 1000, 123_456, 1e6])
def test_a_precision_of_ones_choice(tmp_path: Path, precision: float) -> None:
    """Positions are rounded to it, whole and in a skewed box, and an import notes it, also of the coarsest frame."""
    with new_replica(tmp_path / "raw", "r", dt=0.02, dt_unit="ps") as replica:
        trajectory_to_raw(RUN / "md.tpr", RUN / "md.trr", replica, selection="all")
    assert "precision" not in replica["particles/positions"].attrs  # FP32, as they come
    raw_to_xtc(replica, tmp_path / "a.xtc", precision=precision)
    with new_replica(tmp_path / "raw", "again", dt=0.02, dt_unit="ps") as again:
        trajectory_to_raw(RUN / "md.tpr", tmp_path / "a.xtc", again, selection="all")
    x, y = (r["particles/positions"] for r in (replica, again))
    assert y.attrs["precision"] == precision
    error = np.abs(y[:].astype("f8") - x[:]).max()
    assert 0.4 / precision < error < 0.5 / precision + 2 * np.spacing(np.abs(x[:]).max())
    if precision == 1000:
        raw_to_xtc(replica, tmp_path / "b.xtc")
        assert (tmp_path / "a.xtc").read_bytes() == (tmp_path / "b.xtc").read_bytes()


def test_the_coarsest_frame_tells_the_precision(tmp_path: Path) -> None:
    """Files can be joined from frames of any; up to 9 atoms are not rounded, and have none."""
    x = np.random.default_rng(0).normal(size=(4, 663, 3)).astype("f4")
    for name, precision in (("a", 1e5), ("b", 1e3), ("c", 1e4)):
        with XTCFile(str(tmp_path / f"{name}.xtc"), "w") as f:
            f.write(x[0], np.zeros((3, 3), "f4"), "abc".index(name), "abc".index(name), precision)
    (tmp_path / "all.xtc").write_bytes(b"".join((tmp_path / f"{name}.xtc").read_bytes() for name in "abc"))
    with new_replica(tmp_path / "raw", "r", dt=1, dt_unit="ps") as replica:
        trajectory_to_raw(RUN / "md.tpr", tmp_path / "all.xtc", replica, selection="all")
    assert replica["particles/positions"].attrs["precision"] == 1e3
    few = predicted(tmp_path / "few", x[:, :9], dt=1, dt_unit="ps")
    raw_to_xtc(few, tmp_path / "few.xtc", positions="m/x", precision=10)
    with XTCFile(str(tmp_path / "few.xtc")) as f:
        np.testing.assert_array_equal(np.stack([frame.x for frame in f]), x[:, :9])
    assert precision_of(tmp_path / "few.xtc") is None


def test_frames_that_an_xtc_would_garble_are_refused(tmp_path: Path) -> None:
    """Where no atom is near the one before it, the writer reads past the end of a table, and nothing says so."""
    ions = np.random.default_rng(0).permutation(np.stack(np.meshgrid(*[np.arange(3.0) * 4] * 3), -1).reshape(-1, 3))
    replica = predicted(tmp_path / "a", np.stack([ions] * 3), dt=1, dt_unit="ps")
    for precision, fine in ((1e3, True), (6e5, True), (1e6, False)):
        target = tmp_path / f"{precision:.0f}.xtc"
        if fine:
            raw_to_xtc(replica, target, positions="m/x", precision=precision)
            with XTCFile(str(target)) as f:
                assert all(np.abs(frame.x - ions).max() < 1 / precision for frame in f)
        else:
            with pytest.raises(ValueError, match="frame 0: .* would garble .* lower precision"):
                raw_to_xtc(replica, target, positions="m/x", precision=precision)
            assert not target.exists()
    for precision in (0, -1000, np.nan, np.inf, 1_000_001):
        with pytest.raises(ValueError, match="precision must be"):
            raw_to_xtc(replica, tmp_path / "bad.xtc", positions="m/x", precision=precision)
    far = np.full((3, 12, 3), 998.0)
    far[:, ::2] *= -1  # neighbours further apart than the format can tell, at the usual precision as well
    with pytest.raises(ValueError, match="would garble"):
        raw_to_xtc(predicted(tmp_path / "b", far, dt=1, dt_unit="ps"), tmp_path / "far.xtc", positions="m/x")
    far[:, 1] = far[:, 0]  # two neighbours close to each other are enough, up to the end of what is allowed
    raw_to_xtc(predicted(tmp_path / "c", far, dt=1, dt_unit="ps"), tmp_path / "x.xtc", positions="m/x", precision=1e6)
    with XTCFile(str(tmp_path / "x.xtc")) as f:
        np.testing.assert_allclose(f.read().x, far[0], atol=1e-4)
