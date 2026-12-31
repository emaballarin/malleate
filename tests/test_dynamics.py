"""Check frames taken from a running OpenMM simulation against the run itself."""

import warnings
from pathlib import Path

import numpy as np
import pytest
import zarr

from malleate.edit import derive
from malleate.edit import families
from malleate.rawstore import new_replica
from malleate.rawstore import read_file
from malleate.rawstore import verify
from malleate.rawstore import write_array
from malleate.rawstore import write_file
from malleate.trajectory import raw_to_xtc
from malleate.trajectory import trajectory_to_raw
from malleate.windowpack import build_pack
from malleate.windowpack import Windows

mm = pytest.importorskip("openmm")
from openmm import app
from openmm import unit

from malleate.dynamics import agree
from malleate.dynamics import check_copies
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


def test_a_run_can_be_set_up_again_from_its_replica(tmp_path: Path) -> None:
    """System, integrator and first state come back from the kept files, and give the same forces and path."""
    integrator = mm.LangevinMiddleIntegrator(310, 2, STEP)
    integrator.setRandomNumberSeed(7)
    run = chains(integrator=integrator)
    run.step(3)
    with warnings.catch_warnings(), new_replica(tmp_path / "raw", "a", dt=0.02, dt_unit="ps", t0=0.006) as replica:
        warnings.simplefilter("error")
        openmm_to_raw(run, replica, frames=3, every=10, velocities=True)
        run.saveState(str(tmp_path / "state.xml"))  # as the documents of 0.0.1 have it: that must not fail after a run
        write_file(replica.create_group("inputs"), tmp_path / "state.xml")
    kept = replica["openmm"]
    assert sorted(kept.array_keys()) == ["integrator.xml", "state.xml", "system.xml"]
    assert kept.attrs.asdict() == {"version": mm.Platform.getOpenMMVersion(), "platform": "Reference"}
    text = {name: read_file(kept[f"{name}.xml"]).decode() for name in ("system", "integrator", "state")}
    parts = {name: mm.XmlSerializer.deserialize(x) for name, x in text.items()}
    assert mm.XmlSerializer.serialize(parts["system"]) == text["system"] == mm.XmlSerializer.serialize(run.system)
    assert parts["integrator"].getTemperature()._value == 310 and parts["integrator"].getRandomNumberSeed() == 7
    context = mm.Context(parts["system"], parts["integrator"], mm.Platform.getPlatform("Reference"))
    context.setState(parts["state"])
    state = context.getState(positions=True, velocities=True)
    assert state.getTime()._value == pytest.approx(0.006)
    for name in ("Positions", "Velocities"):
        first = getattr(state, f"get{name}")(asNumpy=True)._value.astype("f4")
        np.testing.assert_array_equal(first, replica[f"particles/{name.lower()}"][0])
    np.testing.assert_allclose(state.getPeriodicBoxVectors(asNumpy=True)._value, BOX, atol=1e-12)
    assert verify(replica) == {}


def test_what_cannot_be_kept_is_told(tmp_path: Path) -> None:
    """A force made of a function that has no name cannot be written; the run is none the worse for it."""
    run = chains(periodic=False)
    run.system.addForce(mm.PythonForce(lambda state: (0.0, np.zeros((4, 3)))))
    run.context.reinitialize(preserveState=True)
    with (
        pytest.warns(UserWarning, match="the system is not kept"),
        new_replica(tmp_path / "raw", "a", dt=0.02, dt_unit="ps") as replica,
    ):
        openmm_to_raw(run, replica, frames=2, every=10)
    assert sorted(replica["openmm"].array_keys()) == ["integrator.xml", "state.xml"] and run.currentStep == 10
    with warnings.catch_warnings(), new_replica(tmp_path / "raw", "b", dt=0.02, dt_unit="ps", t0=0.02) as replica:
        warnings.simplefilter("error")
        openmm_to_raw(run, replica, frames=2, every=10, inputs=False)
    assert not [*replica["openmm"].array_keys()] and replica["openmm"].attrs["platform"] == "Reference"


def noisy(*, uses: str = "gaussian", seed: int = 0) -> mm.CustomIntegrator:
    """Return an integrator of our own, that draws numbers or does not."""
    integrator = mm.CustomIntegrator(STEP)
    integrator.addComputePerDof("x", f"x+dt*v+0*{uses}")
    integrator.setRandomNumberSeed(seed)
    return integrator


def summing() -> mm.CustomIntegrator:
    """Return an integrator that knows the kinetic energy of all particles, as thermostats do that rescale it."""
    integrator = mm.CustomIntegrator(STEP)
    integrator.addGlobalVariable("twice", 0)
    integrator.addComputeSum("twice", "m*v*v")
    integrator.addComputePerDof("x", "x+dt*v")
    return integrator


def compound(*parts: mm.Integrator) -> mm.CompoundIntegrator:
    """Return an integrator made of others."""
    whole = mm.CompoundIntegrator()
    for part in parts:
        whole.addIntegrator(part)
    return whole


@pytest.mark.parametrize(
    ("integrator", "force", "told"),
    [
        (lambda: mm.LangevinMiddleIntegrator(300, 1, STEP), None, ["LangevinMiddleIntegrator"]),
        (lambda: mm.VerletIntegrator(STEP), None, []),
        (lambda: mm.VerletIntegrator(STEP), lambda: mm.AndersenThermostat(300, 1), ["AndersenThermostat"]),
        (noisy, None, ["CustomIntegrator"]),
        (lambda: noisy(uses="uniform"), None, ["CustomIntegrator"]),
        (lambda: noisy(uses="m"), None, []),
        (lambda: noisy(seed=3), None, []),
        (
            lambda: compound(mm.VerletIntegrator(STEP), mm.LangevinMiddleIntegrator(300, 1, STEP)),
            None,
            ["LangevinMiddleIntegrator"],
        ),
        (lambda: mm.BrownianIntegrator(300, 1, STEP), lambda: mm.AndersenThermostat(300, 1), ["Brown", "Andersen"]),
    ],
)
def test_a_seed_that_openmm_draws_is_told(tmp_path: Path, integrator, force, told: list[str]) -> None:
    """A seed of 0 stays 0 in what is kept, and the one drawn in its place is known to nobody."""
    run = chains(periodic=False, integrator=integrator())
    if force:
        run.system.addForce(force())
        run.context.reinitialize(preserveState=True)
    with warnings.catch_warnings(record=True) as seen, new_replica(tmp_path, "a", dt=0.02, dt_unit="ps") as replica:
        warnings.simplefilter("always")
        openmm_to_raw(run, replica, frames=2, every=10)
    seeds = [str(w.message) for w in seen if "seed" in str(w.message)]
    assert len(seeds) == bool(told) and all(name in seeds[0] for name in told)
    assert all(w.filename == __file__ for w in seen)


def test_parts_of_a_run_follow_one_another(tmp_path: Path) -> None:
    """A part starts after the last frame of the one before; it is one family with it."""
    run, raw = chains(periodic=False), zarr.open_group(tmp_path / "raw", mode="a")
    clock = {"dt": 20, "dt_unit": "fs"}
    with new_replica(raw, "p0", **clock) as part:
        openmm_to_raw(run, part, frames=10, every=10)
    with (
        pytest.raises(ValueError, match=r"starts at 0\.18 ps, and p0 has frames until 0\.18 ps"),
        new_replica(raw, "p1", t0=180, continues="p0", **clock) as part,
    ):
        openmm_to_raw(run, part, frames=10, every=10)
    run.step(10)
    with warnings.catch_warnings(), new_replica(raw, "p1", t0=200, continues="p0", **clock) as part:
        warnings.simplefilter("error")
        openmm_to_raw(run, part, frames=10, every=10)
    run.step(30)
    with (
        pytest.warns(UserWarning, match=r"starts 0\.06 ps after the last frame of p1, not 0\.02"),
        new_replica(raw, "p2", t0=440, continues="p1", **clock) as part,
    ):
        openmm_to_raw(run, part, frames=2, every=10)
    with new_replica(raw, "other", dt=1, dt_unit="ps") as other:  # without frames of particles, there is nothing to say
        write_array(other, "x", np.arange(3.0))
    with new_replica(raw, "p3", t0=460, continues="other", **clock) as part:
        openmm_to_raw(run, part, frames=2, every=10)
    assert {families(raw)(k) for k in ("p0", "p1", "p2")} == {"p0"}
    run.step(10)
    for name, before in (("set/a", {}), ("set/b", {"continues": "set/a"})):  # names may hold a slash
        with new_replica(raw, name, t0=run.context.getTime()._value * 1000, **clock, **before) as part:
            openmm_to_raw(run, part, frames=2, every=10)
        run.step(10)
    with (
        pytest.raises(ValueError, match="set/b has frames until"),
        new_replica(raw, "set/c", t0=0, continues="set/b", **clock) as part,
    ):
        run.context.setTime(0)
        openmm_to_raw(run, part, frames=2, every=10)


def copies(
    n: int,
    *,
    spoil: str = "",
    odd: int = 1,
    together: bool = False,
    integrator=None,
    platform: str = "Reference",
    extra=None,
) -> app.Simulation:
    """Build equal chains of four beads that do not feel one another, or that do, or of which one is `odd`.

    They start anywhere, or all in one place.
    """
    topology, system = app.Topology(), mm.System()
    springs, angles = mm.HarmonicBondForce(), mm.HarmonicAngleForce()
    pairs = mm.CustomNonbondedForce("50*exp(-(r/0.2)^2)")
    chain, x, rng = topology.addChain(), [], np.random.default_rng(0)
    for k in range(n):
        odd = k == n - 1
        residue = topology.addResidue("ALA" if odd and spoil == "name" else "BUT", chain)
        atoms = [topology.addAtom(f"C{i + 1}", app.element.carbon, residue) for i in range(4)]
        for mass in MASSES:
            system.addParticle(mass + (odd and spoil == "mass"))
            pairs.addParticle([])
        for i in range(3):
            if not (odd and spoil == "bond" and i == 2):
                topology.addBond(atoms[i], atoms[i + 1])
            if i < 2 or spoil != "constraint" or not odd:
                springs.addBond(4 * k + i, 4 * k + i + 1, 0.153, 2.1e4 if odd and spoil == "spring" else 2e4)
            else:
                system.addConstraint(4 * k + i, 4 * k + i + 1, 0.153)
        for i in range(2):
            angles.addAngle(4 * k + i, 4 * k + i + 1, 4 * k + i + 2, 1.95, 500)
        place = 0 if together else rng.normal(size=3) * 5
        x.append(place + np.array([[0, 0, 0], [0.12, 0.09, 0], [0.27, 0.09, 0.02], [0.39, 0.0, 0.05]]))
    if spoil == "at rest":  # one copy with a spring of its own, which nothing pulls at the start
        for k in range(n):
            springs.addBond(4 * k, 4 * k + 3, float(np.linalg.norm(x[0][3] - x[0][0])), 1000 + 50 * (k == odd))
    # each tied to the next, as in a chain of images: whichever way they are exchanged, all look alike
    wide = mm.CustomBondForce("500*step(r-15)*(r-15)^2")
    for k in range(n):
        if spoil == "ring":
            springs.addBond(4 * k, 4 * ((k + 1) % n), 0.0, 100)
        if spoil == "wide ring":
            wide.addBond(4 * k, 4 * ((k + 1) % n), [])
    if spoil.startswith("tie"):  # two copies held together, neither of which is the first, or one is
        springs.addBond(*(4 * int(k) for k in spoil[3:].split("-")), 0.0, 100)
    walls = mm.CustomExternalForce("500*step(r-3)*(r-3)^2; r=sqrt(x*x+y*y+z*z+1e-6)")  # further away than any starts
    ropes = mm.CustomBondForce("500*step(r-3)*(r-3)^2")
    if spoil == "wall":
        walls.addParticle(4 * odd, [])
    touch = mm.CustomNonbondedForce("50*exp(-r/0.0005)")  # felt by copies in one place only
    folds = mm.CustomBondForce("2000*step(0.3-r)*(r-0.3)^2")  # not felt by the shape at the start, of 0.39 nm
    pulls = mm.CustomExternalForce("-0.6*z")
    levels = mm.CustomExternalForce("20*(sqrt(z+1)-1)^2")  # not defined everywhere, for all copies alike
    for i in range(4 * n):
        touch.addParticle([])
        levels.addParticle(i, [])
    if spoil == "fold":
        folds.addBond(4 * odd, 4 * odd + 3, [])
    if spoil == "pull":
        pulls.addParticle(4 * odd, [])
    if spoil == "rope":
        ropes.addBond(4, 8, [])
    for force in (
        (springs, angles) + (pairs,) * (spoil == "pairs") + (walls,) * (spoil == "wall") + (ropes,) * (spoil == "rope")
    ):
        system.addForce(force)
    if spoil == "drift":
        system.addForce(mm.CMMotionRemover())
    for name, force in {"touch": touch, "fold": folds, "pull": pulls, "levels": levels, "wide ring": wide}.items():
        if spoil == name:
            system.addForce(force)
    if spoil == "watched":  # a force that is looked at, and moves nothing
        ropes.addBond(4, 8, [])
        ropes.setForceGroup(7)
        system.addForce(ropes)
    if isinstance(extra, mm.MonteCarloBarostat):  # it needs a box, which the springs must know
        system.setDefaultPeriodicBoxVectors(*np.eye(3) * 30)
        springs.setUsesPeriodicBoundaryConditions(True)
        angles.setUsesPeriodicBoundaryConditions(True)
    if extra is not None:
        system.addForce(extra)
    if integrator is None:
        integrator = mm.LangevinMiddleIntegrator(300, 1, STEP)
        integrator.setRandomNumberSeed(1)
    run = app.Simulation(topology, system, integrator, mm.Platform.getPlatform(platform))
    run.context.setPositions(np.concatenate(x))
    run.context.setVelocitiesToTemperature(300, 5)
    return run


def test_copies_have_an_axis_of_their_own(tmp_path: Path) -> None:
    """The frames are those of the run, taken apart by copy, with the topology of one."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with new_replica(tmp_path / "raw", "flat", dt=0.02, dt_unit="ps") as flat:
            openmm_to_raw(copies(6), flat, frames=12, every=10, velocities=True, forces=True)
        with new_replica(tmp_path / "raw", "a", dt=0.02, dt_unit="ps") as replica:
            openmm_to_raw(copies(6), replica, frames=12, every=10, copies=6, velocities=True, forces=True)
        with new_replica(tmp_path / "raw", "some", dt=0.02, dt_unit="ps") as some:
            openmm_to_raw(copies(6), some, frames=12, every=10, copies=6, atoms=[1, 2, 3])
    for name in ("positions", "velocities", "forces"):
        x = replica[f"particles/{name}"]
        assert x.shape == (12, 6, 4, 3) and x.metadata.dimension_names == ("time", "copy", "atom", "xyz")
        np.testing.assert_array_equal(x[:], flat[f"particles/{name}"][:].reshape(12, 6, 4, 3))
    np.testing.assert_array_equal(some["particles/positions"][:], replica["particles/positions"][:][:, :, 1:])
    np.testing.assert_array_equal(replica["energies/potential"][:], flat["energies/potential"][:])
    assert replica["topology"].attrs["names"] == ["C1", "C2", "C3", "C4"]
    np.testing.assert_array_equal(replica["topology/bonds"][:], [[0, 1], [1, 2], [2, 3]])
    np.testing.assert_array_equal(some["topology/bonds"][:], [[0, 1], [1, 2]])
    np.testing.assert_array_equal(some["topology/masses"][:], MASSES[1:])
    w = Windows(
        build_pack(tmp_path / "raw", tmp_path, ["particles/positions"], replicas=["a"]), ["a"], 2, 3, over="copy"
    )
    batch = w[np.arange(len(w))]
    assert len(w) == 6 * 9 and batch.x["particles/positions"].shape == (54, 2, 4, 3)
    x = replica["particles/positions"][:]
    for i, (copy, start) in enumerate(zip(batch.copy, batch.start, strict=True)):
        np.testing.assert_array_equal(batch.x["particles/positions"][i], x[[start, start + 3], copy])
    # one copy for a viewer
    with pytest.raises(ValueError, match="expected"):
        raw_to_xtc(replica, tmp_path / "all.xtc")
    one = {"dimensions": ("time", "atom", "xyz"), "units": "nm"}
    derive(replica, "third/positions", lambda x: x[:, 2], ["particles/positions"], **one)
    assert len(raw_to_xtc(replica, tmp_path / "third.xtc", positions="third/positions")) == 2


@pytest.mark.parametrize(
    ("n", "spoil", "reason"),
    [
        (6, "pairs", "not equal, or act on one another"),
        (6, "spring", "not equal, or act on one another"),
        (6, "at rest", "not equal, or act on one another"),
        (6, "wall", "not equal, or act on one another"),
        (6, "rope", "not equal, or act on one another"),
        *((6, f"tie{a}-{b}", "not equal, or act on one another") for a, b in ((0, 1), (1, 2), (2, 3), (3, 5), (4, 5))),
        (6, "touch", "not equal, or act on one another"),
        (6, "ring", "not equal, or act on one another"),
        (6, "wide ring", "not equal, or act on one another"),
        (6, "mass", "differ in their masses"),
        (6, "name", "differ in their atoms"),
        (6, "bond", "differ in their bonds"),
        (6, "constraint", "differ in their constraints"),
        (5, "", "24 particles are not 5 equal"),
        (0, "", "24 particles are not 0 equal"),
    ],
)
@pytest.mark.parametrize("together", [False, True])
def test_what_is_no_set_of_copies_is_refused(tmp_path: Path, n: int, spoil: str, reason: str, together: bool) -> None:
    """Molecules that feel one another, or that are not alike, are no independent samples of one."""
    run = copies(6, spoil=spoil, together=together)
    with pytest.raises(ValueError, match=reason), new_replica(tmp_path / "raw", "a", dt=0.02, dt_unit="ps") as replica:
        openmm_to_raw(run, replica, frames=2, every=10, copies=n)
    assert run.currentStep == 0


@pytest.mark.parametrize("n", [1, 2, 3, 40])
def test_true_copies_are_taken(tmp_path: Path, n: int) -> None:
    """However many they are, and also if they all start in one place."""
    for together in (False, True):
        with new_replica(tmp_path / "raw", f"{together}", dt=0.02, dt_unit="ps") as replica:
            openmm_to_raw(copies(n, together=together), replica, frames=2, every=10, copies=n)
        assert replica["particles/positions"].shape == (2, n, 4, 3)
        assert replica["topology"].attrs["selection"] == f"4 of 4 atoms, in each of {n} copies"


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
@pytest.mark.parametrize("spoil", ["wall", "at rest", "fold", "pull"])
@pytest.mark.parametrize("n", [2, 3, 5, 6])
def test_the_odd_one_out_is_found_wherever_it_is(n: int, spoil: str, platform: str) -> None:
    """The middle one of an odd number, too, which is its own mirror image."""
    for odd in range(n):
        with pytest.raises(ValueError, match="not equal, or act on one another"):
            check_copies(copies(n, spoil=spoil, odd=odd, together=odd % 2 == 0, platform=platform), n)


def true_copies(n: int, kind: str, platform: str) -> app.Simulation:
    """Build copies as people do: with charges and Lennard-Jones forces within each, and none between two."""
    run = copies(n, platform=platform)
    nonbonded = mm.NonbondedForce()
    for charge in CHARGES * n:
        nonbonded.addParticle(charge, 0.25, 0.5)
    for i in range(4 * n):
        for j in range(i):
            if i // 4 != j // 4 or i - j < 3:
                nonbonded.addException(i, j, 0, 1, 0)
    if "box" in kind:
        nonbonded.setNonbondedMethod(nonbonded.CutoffPeriodic)
        nonbonded.setCutoffDistance(0.9)
        run.system.setDefaultPeriodicBoxVectors(*np.eye(3) * 3)
    run.system.addForce(nonbonded)
    state = run.context.getState(positions=True, velocities=True)
    integrator = mm.LangevinMiddleIntegrator(300, 1, STEP)
    integrator.setRandomNumberSeed(1)
    run = app.Simulation(run.topology, run.system, integrator, mm.Platform.getPlatform(platform))
    run.context.setPositions(state.getPositions())
    run.context.setVelocities(state.getVelocities())
    if "minimum" in kind:  # where the forces cancel, and rounding is all that is left of them
        run.minimizeEnergy()
    return run


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
@pytest.mark.parametrize("kind", ["apart", "minimum", "box", "box, minimum"])
def test_true_copies_are_taken_wherever_they_start(kind: str, platform: str) -> None:
    """Also from a minimum, in a box, and later on; where they run does not matter."""
    for n in (2, 7):
        run = true_copies(n, kind, platform)
        for _ in range(4):
            assert check_copies(run, n) == 4
            run.step(50)


def test_where_a_potential_is_not_defined_a_trial_tells_nothing() -> None:
    """Neither a match nor a difference; the other copies are compared."""
    felt = np.random.default_rng(0).normal(size=(3, 4, 6)) * 100
    for wild in (np.nan, np.inf):
        undefined = felt.copy()
        undefined[1, 2, 0] = wild
        assert agree(undefined, felt) and agree(felt, undefined) and agree(undefined, undefined)
        undefined[2, 0, 0] += 1
        assert not agree(undefined, felt) and not agree(felt, undefined)
    assert agree(felt, felt * (1 + 1e-12)) and not agree(felt, felt * (1 + 1e-6))


def test_virtual_sites_are_compared_by_their_place() -> None:
    """A site that no force acts on would show nowhere else."""
    for weights, fine in (((0.5, 0.5), True), ((0.4, 0.6), False)):
        topology, system, spring = app.Topology(), mm.System(), mm.HarmonicBondForce()
        chain, x = topology.addChain(), []
        for k in range(3):
            residue = topology.addResidue("DIM", chain)
            for name, mass in (("A", 12), ("B", 12), ("M", 0)):
                topology.addAtom(name, None, residue)
                system.addParticle(mass)
            spring.addBond(3 * k, 3 * k + 1, 0.15, 1e4)
            system.setVirtualSite(
                3 * k + 2, mm.TwoParticleAverageSite(3 * k, 3 * k + 1, *(weights if k else (0.5, 0.5)))
            )
            x += [[k, 0, 0], [k + 0.16, 0, 0], [k + 0.08, 0, 0]]
        system.addForce(spring)
        run = app.Simulation(topology, system, mm.VerletIntegrator(STEP), mm.Platform.getPlatform("Reference"))
        run.context.setPositions(x)
        if fine:
            assert check_copies(run, 3) == 3
        else:
            with pytest.raises(ValueError, match="not equal, or act on one another"):
                check_copies(run, 3)


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
def test_forces_that_do_not_count_are_no_objection(platform: str) -> None:
    """A potential that is not defined everywhere, if so for all; and a force that the integrator leaves out."""
    integrator = mm.LangevinMiddleIntegrator(300, 1, STEP)
    integrator.setIntegrationForceGroups({0})
    assert check_copies(copies(5, spoil="watched", integrator=integrator, platform=platform), 5) == 4
    assert check_copies(copies(5, spoil="levels", together=True, platform=platform), 5) == 4
    with pytest.raises(ValueError, match="not equal, or act on one another"):
        check_copies(copies(5, spoil="watched", platform=platform), 5)


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
@pytest.mark.parametrize("draws", [lambda: mm.AndersenThermostat(300, 5), lambda: mm.MonteCarloBarostat(1, 300, 5)])
def test_a_run_goes_on_as_if_its_copies_had_not_been_checked(tmp_path: Path, draws, platform: str) -> None:
    """A second context starts the random numbers of the first anew, and two runs would share their noise."""
    paths = []
    for checked in (False, True):
        force = draws()
        force.setRandomNumberSeed(11)
        run = copies(4, extra=force, integrator=mm.VerletIntegrator(STEP), platform=platform)
        run.step(40)
        if checked:
            check_copies(run, 4)
        run.step(200)
        state = run.context.getState(positions=True, velocities=True)
        paths.append((state.getPositions(asNumpy=True)._value, state.getVelocities(asNumpy=True)._value))
        assert run.currentStep == 240 and state.getTime()._value == pytest.approx(240 * STEP)
    np.testing.assert_array_equal(paths[0], paths[1])


@pytest.mark.parametrize(
    ("spoil", "integrator", "name"),
    [
        ("drift", None, "CMMotionRemover"),
        ("", lambda: mm.NoseHooverIntegrator(300, 1, STEP), "NoseHooverIntegrator"),
        ("", lambda: compound(mm.NoseHooverIntegrator(300, 1, STEP)), "NoseHooverIntegrator"),
        ("", lambda: mm.DPDIntegrator(300, 1, 1, STEP), "DPDIntegrator"),
        ("", lambda: mm.AMDIntegrator(STEP, 1, 1), "AMDIntegrator"),
        ("", summing, "CustomIntegrator"),
    ],
)
def test_what_couples_copies_is_told(tmp_path: Path, spoil: str, integrator, name: str) -> None:
    """Forces do not show it: a remover of drift gives every copy a share of the drift of the others."""
    run = copies(3, spoil=spoil, integrator=integrator and integrator())
    with (
        pytest.warns(UserWarning, match=f"^{name} acts on all copies together"),
        new_replica(tmp_path / "raw", "a", dt=0.02, dt_unit="ps") as replica,
    ):
        openmm_to_raw(run, replica, frames=2, every=10, copies=3)
