"""Check frames taken from a running OpenMM simulation against the run itself."""

from pathlib import Path

import numpy as np
import pytest
import zarr

from malleate.rawstore import new_replica
from malleate.rawstore import verify
from malleate.trajectory import raw_to_xtc
from malleate.trajectory import trajectory_to_raw

mm = pytest.importorskip("openmm")
from openmm import app
from openmm import unit

from malleate.dynamics import openmm_to_raw

STEP = 0.002  # ps
BOX = np.array([[2.4, 0, 0], [0.4, 2.4, 0], [-0.3, 0.5, 2.4]])  # nm, a skewed cell
MASSES = (15.0, 14.0, 14.0, 15.0)
CHARGES = (0.1, -0.1, -0.2, 0.2)


def chains(*, periodic: bool = True, integrator=None) -> app.Simulation:
    """Build 27 chains of four beads, moving fast enough to cross the box."""
    topology, system = app.Topology(), mm.System()
    nonbonded, springs, angles = mm.NonbondedForce(), mm.HarmonicBondForce(), mm.HarmonicAngleForce()
    chain, x = topology.addChain(), []
    corners = np.stack(np.meshgrid(*[np.arange(3) / 3] * 3), -1).reshape(-1, 3) @ BOX
    bead = np.array([[0, 0, 0], [0.12, 0.09, 0], [0.27, 0.09, 0.02], [0.39, 0.0, 0.05]])
    for k, corner in enumerate(corners if periodic else corners[:1]):
        residue = topology.addResidue("BUT", chain)
        atoms = [topology.addAtom(f"C{i + 1}", app.element.carbon, residue) for i in range(4)]
        for mass, charge in zip(MASSES, CHARGES, strict=True):
            system.addParticle(mass)
            nonbonded.addParticle(charge, 0.35, 0.5)
        for i in range(3):
            topology.addBond(atoms[i], atoms[i + 1])
            springs.addBond(4 * k + i, 4 * k + i + 1, 0.153, 2e4)
        for i in range(2):
            angles.addAngle(4 * k + i, 4 * k + i + 1, 4 * k + i + 2, 1.95, 500)
        x.append(corner + bead)
    nonbonded.createExceptionsFromBonds([(b[0].index, b[1].index) for b in topology.bonds()], 0, 0)
    nonbonded.setNonbondedMethod(nonbonded.CutoffPeriodic if periodic else nonbonded.NoCutoff)
    if periodic:
        nonbonded.setCutoffDistance(1.0)
        system.setDefaultPeriodicBoxVectors(*BOX)
        topology.setPeriodicBoxVectors(BOX * unit.nanometer)
    for force in (nonbonded, springs, angles):
        system.addForce(force)
    integrator = integrator or mm.VerletIntegrator(STEP)
    run = app.Simulation(topology, system, integrator, mm.Platform.getPlatform("Reference"))
    run.context.setPositions(np.concatenate(x))
    drift = np.repeat(np.random.default_rng(0).normal(size=(len(x), 3)) * 3, 4, 0)
    run.context.setVelocities(drift)  # nm/ps, one velocity per chain
    return run


def test_frames_are_those_of_the_run(tmp_path: Path) -> None:
    """Positions, forces, energies and velocities equal those of the same run taken step by step."""
    with new_replica(tmp_path / "raw", "a", dt=5 * STEP, dt_unit="ps") as replica:
        openmm_to_raw(chains(), replica, frames=30, every=10, velocities=True, forces=True)
    run, x, v, f, energy = chains(), [], [], [], []
    for _ in range(291):
        state = run.context.getState(positions=True, velocities=True, forces=True, energy=True)
        x.append(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        v.append(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond))
        f.append(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
        energy.append((state.getPotentialEnergy()._value, state.getKineticEnergy()._value))
        run.step(1)
    x, energy = np.array(x), np.array(energy)
    particles, energies = replica["particles"], replica["energies"]
    assert particles.attrs.asdict() == energies.attrs.asdict() == {"every": 2, "offset": 0}
    assert energies["potential"].attrs["units"] == energies["kinetic"].attrs["units"] == "kJ/mol"
    np.testing.assert_array_equal(particles["positions"][:], x[::10].astype("f4"))
    np.testing.assert_array_equal(particles["velocities"][:], np.array(v)[::10].astype("f4"))
    np.testing.assert_array_equal(particles["forces"][:], np.array(f)[::10].astype("f4"))
    np.testing.assert_array_equal(energies["potential"][:], energy[::10, 0])
    np.testing.assert_array_equal(energies["kinetic"][:], energy[::10, 1])
    # the velocities belong to a moment `behind` the frame: between it and the step before
    behind = particles["velocities"].attrs["behind"]
    assert behind == STEP / 2
    between = (x[10::10] - x[9:-1:10]) / (2 * behind)
    np.testing.assert_allclose(particles["velocities"][1:], between, atol=1e-4)
    assert verify(replica) == {}


def test_a_trajectory_file_of_the_same_run_agrees(tmp_path: Path) -> None:
    """What OpenMM writes to an .xtc meanwhile holds the same frames, rounded; molecules cross the box whole."""
    run = chains(integrator=mm.LangevinMiddleIntegrator(300, 1, STEP))
    with open(tmp_path / "top.pdb", "w", encoding="utf-8") as f:
        start = run.context.getState(positions=True).getPositions()
        app.PDBFile.writeFile(run.topology, start, f)
        bonds = [(a.index + 1, b.index + 1) for a, b in run.topology.bonds()]
    text = (tmp_path / "top.pdb").read_text().replace("END\n", "")
    (tmp_path / "top.pdb").write_text(text + "".join(f"CONECT{a:5d}{b:5d}\n" for a, b in bonds) + "END\n")
    run.reporters.append(app.XTCReporter(str(tmp_path / "run.xtc"), 50, enforcePeriodicBox=True))
    with new_replica(tmp_path / "raw", "ours", dt=50 * STEP, dt_unit="ps") as ours:
        openmm_to_raw(run, ours, frames=41, every=50)
    with new_replica(tmp_path / "raw", "theirs", dt=50 * STEP, dt_unit="ps") as theirs:
        trajectory_to_raw(tmp_path / "top.pdb", tmp_path / "run.xtc", theirs, selection="all")
    assert theirs["particles"].attrs["offset"] == 1  # OpenMM reports no frame at the start
    x, y = ours["particles/positions"][1:], theirs["particles/positions"][:]
    images = np.rint((x - y)[0] @ np.linalg.inv(BOX))  # the first frame of each may sit in another image
    np.testing.assert_allclose(y + images @ BOX, x, atol=0.0012)
    assert np.abs(x[-1] - x[0]).max() > BOX[0, 0]
    np.testing.assert_allclose(ours["particles/box"][1:], theirs["particles/box"][:], atol=1e-6)
    np.testing.assert_array_equal(ours["topology/bonds"][:], theirs["topology/bonds"][:])
    structure, _ = raw_to_xtc(ours, tmp_path / "back.xtc", timestep=STEP)
    assert structure.read_text().splitlines()[2].split()[:2] == ["1BUT", "C1"]


def test_runs_can_go_on_in_another_replica(tmp_path: Path) -> None:
    """Two replicas of 10 frames hold what one of 20 does, and tell when each frame was."""
    chosen = [1, 2, 3]
    with new_replica(tmp_path / "raw", "all", dt=0.02, dt_unit="ps") as whole:
        openmm_to_raw(chains(periodic=False), whole, frames=20, every=10, atoms=chosen)
    run, parts = chains(periodic=False), []
    for k in range(2):
        with new_replica(tmp_path / "raw", f"part{k}", dt=0.02, dt_unit="ps", t0=0.2 * k) as part:
            openmm_to_raw(run, part, frames=10, every=10, atoms=chosen)
        run.step(10)
        parts.append(part)
    joined = np.concatenate([p["particles/positions"][:] for p in parts])
    np.testing.assert_array_equal(joined, whole["particles/positions"][:])
    assert "box" not in whole["particles"]
    np.testing.assert_array_equal(whole["topology/bonds"][:], [[0, 1], [1, 2]])
    np.testing.assert_array_equal(whole["topology/masses"][:], MASSES[1:])
    np.testing.assert_array_equal(whole["topology/charges"][:], CHARGES[1:])


@pytest.mark.parametrize(
    ("clock", "options", "reason"),
    [
        ({"dt": 0.02}, {"every": 15}, "is not a step of"),
        ({"dt": 0.02, "t0": 1.0}, {"every": 10}, "is not a step of"),
        ({"dt": 0.02, "t0": -0.2}, {"every": 10}, "pass that as `t0`"),
        ({"dt": 0.02}, {"every": 10, "atoms": [3, 1]}, "increasing order"),
        ({"dt": 0.02}, {"every": 10, "atoms": [3, 4]}, "increasing order"),
        ({"dt": 0.02}, {"every": 10, "frames": 1}, "at least 2 frames"),
    ],
)
def test_a_wrong_request_costs_no_run(tmp_path: Path, clock: dict, options: dict, reason: str) -> None:
    """What cannot be stored is refused before the first step."""
    run = chains(periodic=False)
    with pytest.raises(ValueError, match=reason), new_replica(tmp_path / "raw", "a", dt_unit="ps", **clock) as replica:
        openmm_to_raw(run, replica, **{"frames": 5} | options)
    assert run.currentStep == 0 and "a" not in zarr.open_group(tmp_path / "raw")


def test_a_diverged_run_stops(tmp_path: Path) -> None:
    """The first frame that is not finite ends the run, and leaves no replica."""
    run = chains(periodic=False, integrator=mm.VerletIntegrator(0.2))
    with pytest.raises((ValueError, mm.OpenMMException), match=r"not finite|NaN"):  # ruff: ignore[multiple-with-statements]
        with new_replica(tmp_path / "raw", "a", dt=2, dt_unit="ps") as replica:
            openmm_to_raw(run, replica, frames=1000, every=10)
    assert run.currentStep < 9000 and "a" not in zarr.open_group(tmp_path / "raw")


def test_a_change_of_step_size_is_noticed(tmp_path: Path) -> None:
    """Frames at other times than announced end the run."""

    class Meddler:
        """Halve the step size on the way, as a schedule would."""

        def describeNextReport(self, simulation: app.Simulation) -> dict:
            """Ask to be called every 20 steps."""
            return {"steps": 20 - simulation.currentStep % 20, "periodic": None, "include": []}

        def report(self, simulation: app.Simulation, state: mm.State) -> None:
            """Change the integrator."""
            simulation.integrator.setStepSize(STEP / 2)

    run = chains(periodic=False)
    run.reporters.append(Meddler())
    with (
        pytest.raises(ValueError, match="frame 3 is at"),
        new_replica(tmp_path / "raw", "a", dt=10 * STEP, dt_unit="ps") as replica,
    ):
        openmm_to_raw(run, replica, frames=9, every=10)


def test_long_runs_outlast_the_rounding_of_their_clock(tmp_path: Path) -> None:
    """OpenMM adds its step up, and after 1,500,000 of them is some 1e-8 ps off: that is no change of step size."""
    system, topology = mm.System(), app.Topology()
    system.addParticle(1.0)
    topology.addAtom("X", None, topology.addResidue("X", topology.addChain()))
    run = app.Simulation(topology, system, mm.VerletIntegrator(0.002), mm.Platform.getPlatform("Reference"))
    run.context.setPositions([[0, 0, 0]])
    for part in range(3):  # the second starts at a round time, and the third at what the clock says
        t0 = 1500.0 * part if part < 2 else run.context.getTime().value_in_unit(mm.unit.picosecond)
        with new_replica(tmp_path / "raw", f"{part}", dt=100, dt_unit="ps", t0=t0) as replica:
            openmm_to_raw(run, replica, frames=5, every=150_000)
        run.step(150_000)
    assert run.context.getTime()._value != run.currentStep * 0.002
    assert replica["particles"].attrs.asdict() == {"every": 3, "offset": 0}


def test_a_leapfrog_inside_a_compound_is_one(tmp_path: Path) -> None:
    """Its velocities lag as well."""
    compound = mm.CompoundIntegrator()
    compound.addIntegrator(mm.VerletIntegrator(STEP))
    with new_replica(tmp_path / "raw", "a", dt=0.02, dt_unit="ps") as replica:
        openmm_to_raw(chains(periodic=False, integrator=compound), replica, frames=2, every=10, velocities=True)
    assert replica["particles/velocities"].attrs["behind"] == STEP / 2
