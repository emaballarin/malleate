"""Run an OpenMM simulation straight into a raw store.

This saves the way through a trajectory file, and what that would round or drop:
positions keep FP32 precision, and energies, velocities and forces share their clock.
OpenMM hands out positions that are continuous in time, also across a periodic box, so
they are stored as they come. Molecules are whole if they were at the start.

What defined the run is kept beside it, as far as OpenMM can write it: enough to set it up
again, and not to repeat it to the bit, which OpenMM does not promise.
"""

import operator
import re
import warnings
from collections.abc import Sequence
from functools import reduce

import numpy as np
import openmm
import zarr
from openmm import unit
from openmm.app import Simulation

from .rawstore import PICOSECONDS
from .rawstore import place_on_clock
from .rawstore import SeriesWriter
from .rawstore import write_bytes
from .topology import write_atoms

UNITS = {
    "positions": ("nm", unit.nanometer),
    "velocities": ("nm/ps", unit.nanometer / unit.picosecond),
    "forces": ("kJ/(mol nm)", unit.kilojoule_per_mole / unit.nanometer),
}
AXES = ("time", "atom", "xyz")
# endings of what makes copies share their motion, besides integrators of one's own that sum over all particles
JOINT = "CMMotionRemover", "Barostat", "NoseHooverIntegrator", "DPDIntegrator", "QTBIntegrator"
ALIKE = 1e-9  # of the largest force on a copy, and of 1000 kJ/(mol nm) at least: how closely true copies agree, in FP64
TRIALS = 32  # places and shapes drawn for all copies


def openmm_to_raw(
    simulation: Simulation,
    replica: zarr.Group,
    *,
    frames: int,
    every: int,
    atoms: Sequence[int] | None = None,
    velocities: bool = False,
    forces: bool = False,
    copies: int | None = None,
    inputs: bool = True,
) -> None:
    """Advance a simulation, and add `frames` frames, `every` MD steps apart, to a replica.

    The first frame is the state before the first step, so a run takes `(frames - 1) *
    every` steps. The replica's `t0` must be the simulation's time at that moment, to 1% of
    an MD step, because OpenMM's clock is a sum that rounds, and `dt` must divide the interval
    between frames: both are checked before anything runs.
    To continue in another replica, take `every` steps first, and name this one as what the
    other `continues`: then it is checked to start later. `atoms` are the indices to store, all
    by default.

    `copies` says that the system is that many equal molecules, or groups of them, one after
    the other, that do not feel one another. They get an axis of their own, (time, copy, atom,
    xyz), the topology of one, and `atoms` counts within one. That they are equal and apart is
    checked before anything runs, by the forces on them in trial places. See `Windows`.

    Writes `particles/positions`, `box` if the system is periodic, `topology`, and
    `energies/potential` and `kinetic` of the whole system. Velocities are those of the
    integrator: OpenMM's leapfrog integrators hold them half an MD step before the
    positions, and the attribute `behind` says by how many ps. A run that diverges stops.

    The group `openmm` tells its version, the platform and the precision, and holds
    `system.xml`, `integrator.xml` and `state.xml`, the state of the first frame, unless
    `inputs` is false, as for very large systems.
    """
    context, system = simulation.context, simulation.system
    if frames < 2 or every < 1:
        raise ValueError(f"need at least 2 frames and 1 step between them, got {frames} and {every}")
    size = system.getNumParticles() if copies is None else check_copies(simulation, copies)
    chosen = np.arange(size) if atoms is None else np.asarray(atoms, "i8")
    if len(chosen) == 0 or (np.diff(chosen) < 1).any() or chosen[0] < 0 or chosen[-1] >= size:
        raise ValueError("atoms must be distinct indices in increasing order")
    placed, axes = chosen, AXES
    if copies is not None:
        placed, axes = size * np.arange(copies)[:, None] + chosen, (AXES[0], "copy", *AXES[1:])
    step = simulation.integrator.getStepSize().value_in_unit(unit.picosecond)
    before = context.getState().getTime().value_in_unit(unit.picosecond)
    # OpenMM adds the step to its clock over and over, and the rounding of that adds up
    t0 = replica.attrs.get("t0", 0.0) * PICOSECONDS.get(replica.attrs["dt_unit"], 1)
    start = t0 if abs(before - t0) <= 0.01 * step else before
    clock = place_on_clock(replica, start + every * step * np.arange(frames), "ps", 1e-6 * step)
    if clock["offset"]:
        raise ValueError(f"{replica.path}: the simulation is at {start} ps, pass that as `t0`")
    check_part_before(replica, start, every * step, 0.01 * step)

    keep_inputs(replica, simulation, files=inputs)
    write_topology(
        replica, simulation, chosen, f"{size} atoms" + f", in each of {copies} copies" * (copies is not None)
    )
    group = replica.create_group("particles", attributes=clock)
    energies = replica.create_group("energies", attributes=clock)
    kept = ["positions"] + ["velocities"] * velocities + ["forces"] * forces
    notes = {k: {"units": UNITS[k][0]} for k in kept}
    if velocities and is_leapfrog(simulation.integrator):
        notes["velocities"]["behind"] = step / 2
    writers = {k: SeriesWriter(group, k, (frames, *placed.shape, 3), "f4", notes[k], axes) for k in kept}
    scalars = {
        k: SeriesWriter(energies, k, (frames,), "f8", {"units": "kJ/mol", "reduce": "mean"})
        for k in ("potential", "kinetic")
    }
    box = None
    if system.usesPeriodicBoundaryConditions():
        box = SeriesWriter(group, "box", (frames, 3, 3), "f4", {"units": "nm"}, ("time", "box_1", "box_2"))

    wanted = {"positions": True, "velocities": velocities, "forces": forces, "energy": True}
    for n in range(frames):
        if n:
            simulation.step(every)
        state = context.getState(**wanted)
        now = state.getTime().value_in_unit(unit.picosecond)
        due = before + every * step * (n > 0)
        if abs(now - due) > 1e-6 * step + every * np.spacing(now):
            raise ValueError(f"frame {n} is at {now} ps, not {due}: does the step size change?")
        before = now
        for k, writer in writers.items():
            x = getattr(state, f"get{k.title()}")(asNumpy=True).value_in_unit(UNITS[k][1])
            with np.errstate(over="ignore"):  # a diverged run: the writer refuses it
                writer.append(x[None, placed].astype("f4"))
        for k, writer in scalars.items():
            value = getattr(state, f"get{k.title()}Energy")().value_in_unit(unit.kilojoule_per_mole)
            writer.append(np.array([value]))
        if box is not None:
            box.append(np.array(state.getPeriodicBoxVectors().value_in_unit(unit.nanometer), "f4")[None])
    for writer in [*writers.values(), *scalars.values(), *([box] if box is not None else [])]:
        writer.close()


def is_leapfrog(integrator: openmm.Integrator) -> bool:
    """Tell integrators whose velocities lag half a step behind the positions."""
    if isinstance(integrator, openmm.CompoundIntegrator):
        integrator = integrator.getIntegrator(integrator.getCurrentIntegrator())
    return isinstance(
        integrator,
        openmm.VerletIntegrator
        | openmm.LangevinIntegrator
        | openmm.LangevinMiddleIntegrator
        | openmm.NoseHooverIntegrator,
    )


def check_part_before(replica: zarr.Group, start: float, interval: float, allowed: float) -> None:
    """Compare the start of a run, in ps, with the end of the one that its replica continues, if that has frames."""
    before = replica.attrs.get("continues")
    if not isinstance(before, dict) or not replica.path:
        return
    part, place = None, replica.path
    while part is None and place:  # a name may hold a slash
        place = place.rpartition("/")[0]
        part = zarr.open_group(replica.store, path=place, mode="r").get(before["replica"])
    if part is None or "particles/positions" not in part or part.attrs["dt_unit"] not in PICOSECONDS:
        return
    clock, rows = part["particles"].attrs, part["particles/positions"].shape[0]
    steps = clock.get("offset", 0) + (rows - 1) * clock.get("every", 1)
    end = (part.attrs.get("t0", 0.0) + steps * part.attrs["dt"]) * PICOSECONDS[part.attrs["dt_unit"]]
    if start <= end + allowed:
        raise ValueError(
            f"{replica.path}: the run starts at {start:.10g} ps, and {before['replica']} has frames until {end:.10g} ps: "
            "take `every` steps between two parts, and pass the time as `t0`"
        )
    if abs(start - end - interval) > allowed:
        warnings.warn(
            f"{replica.path} starts {start - end:.6g} ps after the last frame of {before['replica']}, "
            f"not {interval:.6g}, the time between its own frames",
            stacklevel=3,
        )


def keep_inputs(replica: zarr.Group, simulation: Simulation, *, files: bool) -> None:
    """Note what ran the simulation, and keep system, integrator and state as OpenMM writes them."""
    context, platform = simulation.context, simulation.context.getPlatform()
    notes = {"version": openmm.Platform.getOpenMMVersion(), "platform": platform.getName()}
    if "Precision" in platform.getPropertyNames():
        notes["precision"] = platform.getPropertyValue(context, "Precision")
    group = replica.create_group("openmm", attributes=notes)
    if not files:
        return
    state = context.getState(positions=True, velocities=True, parameters=True, integratorParameters=True)
    for name, part in (("system", simulation.system), ("integrator", simulation.integrator), ("state", state)):
        try:
            text = openmm.XmlSerializer.serialize(part)
        except openmm.OpenMMException as error:
            warnings.warn(f"the {name} is not kept, because OpenMM cannot write it: {error}", stacklevel=3)
            continue
        write_bytes(group, f"{name}.xml", text.encode())
    if drawn := [
        type(part).__name__ for part in parts_of(simulation) if draws(part) and not part.getRandomNumberSeed()
    ]:
        warnings.warn(
            f"{', '.join(drawn)}: a random seed of 0 lets OpenMM draw one, which it does not tell: "
            "set one to be able to set up the same run again",
            stacklevel=3,
        )


def parts_of(simulation: Simulation) -> list[openmm.Integrator | openmm.Force]:
    """Return the integrators, also those within a compound, and the forces of a simulation."""
    parts = [simulation.integrator]
    if isinstance(parts[0], openmm.CompoundIntegrator):
        parts += [parts[0].getIntegrator(i) for i in range(parts[0].getNumIntegrators())]
    return parts + simulation.system.getForces()


def draws(part: openmm.Integrator | openmm.Force) -> bool:
    """Tell whether a part of a simulation draws random numbers."""
    if isinstance(part, openmm.CustomIntegrator):
        steps = [part.getComputationStep(i)[2] for i in range(part.getNumComputations())]
        return any("gaussian" in step or "uniform" in step for step in steps)
    return hasattr(part, "getRandomNumberSeed")


def acts_on_all(part: openmm.Integrator | openmm.Force) -> bool:
    """Tell parts of a simulation that treat all particles together, which no force shows."""
    if isinstance(part, openmm.CustomIntegrator):
        steps = [part.getComputationStep(i) for i in range(part.getNumComputations())]
        return any(kind == part.ComputeSum or re.search(r"\benergy", step) for kind, _, step in steps)
    return type(part).__name__.endswith(JOINT)


def check_copies(simulation: Simulation, copies: int) -> int:
    """Check that a system is `copies` equal parts that do not act on one another; return the particles of one."""
    system = simulation.system
    size, rest = divmod(system.getNumParticles(), copies) if copies > 0 else (0, 1)
    if rest or not size:
        raise ValueError(f"{system.getNumParticles()} particles are not {copies} equal copies")
    atoms = [(a.name, a.residue.name, a.element and a.element.symbol) for a in simulation.topology.atoms()]
    pairs = [system.getConstraintParameters(i) for i in range(system.getNumConstraints())]
    links = {
        "bonds": [(a.index, b.index, 0) for a, b in simulation.topology.bonds()],
        "constraints": [(i, j, d.value_in_unit(unit.nanometer)) for i, j, d in pairs],
    }
    of_one = {k: sorted((min(i, j), max(i, j), d) for i, j, d in v if max(i, j) < size) for k, v in links.items()}
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(size * copies)]
    alike = {"atoms": atoms == atoms[:size] * copies, "masses": masses == masses[:size] * copies}
    for k, v in links.items():
        want = [(i + size * c, j + size * c, d) for c in range(copies) for i, j, d in of_one[k]]
        alike[k] = sorted((min(i, j), max(i, j), d) for i, j, d in v) == want
    if unlike := [k for k, same in alike.items() if not same]:
        raise ValueError(f"the {copies} copies differ in their {', '.join(unlike)}")
    before = simulation.context.createCheckpoint()  # a second context may restart the random numbers of the first
    try:
        fine = feel_alike_and_alone(simulation, size, copies)
    finally:
        simulation.context.loadCheckpoint(before)
    if not fine:
        raise ValueError(f"the {copies} copies are not equal, or act on one another: the forces on them tell")
    if joint := [type(part).__name__ for part in parts_of(simulation) if acts_on_all(part)]:
        warnings.warn(
            f"{', '.join(joint)} acts on all copies together, so they are not quite independent", stacklevel=3
        )
    return size


def feel_alike_and_alone(simulation: Simulation, size: int, copies: int) -> bool:
    """Tell by the forces in trial places whether copies are equal, and none acts on another.

    Copies apart feel the same when others move: tried with all in the place of the first, where
    others would act most, against the first alone, and then by moving some of them, drawn anew
    each time. Equal copies feel the same in the same place and shape: tried by exchanging both
    among them. The places are 0.1 to 20 nm away from the first copy, and the shapes those that
    the copies have, swollen, shrunk or sheared by 1 to 40%. What acts only in others, or once a
    parameter changes, is not seen.

    All this is a matter of the system, so it is tried on the platform `Reference`, in FP64,
    whichever runs it. In FP32 the forces on a copy depend on where others are, by rounding.
    """
    context, integrators = simulation.context, parts_of(simulation)[: -simulation.system.getNumForces() or None]
    groups = reduce(operator.or_, (part.getIntegrationForceGroups() for part in integrators))
    state = context.getState(positions=True, parameters=True)
    trial = openmm.Context(simulation.system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatform("Reference"))
    trial.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    for name, value in state.getParameters().items():
        trial.setParameter(name, value)

    def feel(x: np.ndarray) -> np.ndarray:
        """Return the forces on copies at these positions, those that move the run, and where virtual sites put atoms."""
        trial.setPositions(x.reshape(-1, 3))
        trial.computeVirtualSites()
        found = trial.getState(forces=True, positions=True, groups=groups)
        force = found.getForces(asNumpy=True).value_in_unit(UNITS["forces"][1])
        place = found.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        return np.concatenate([force, place], 1).reshape(copies, size, 6)

    rng = np.random.default_rng(0)  # any will do, and the same one gives the same verdict
    now = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).reshape(copies, size, 3)
    first, shapes = now[0], now - now.mean(1, keepdims=True)

    def places() -> np.ndarray:
        """Draw a place and a shape for each copy. No distance shrinks by much, or its own atoms would clash."""
        way, far = rng.normal(size=(copies, 1, 3)), 10 ** rng.uniform(-1, 1.3, (copies, 1, 1))
        shear = rng.normal(size=(copies, 3, 3))
        shear /= np.linalg.norm(shear, 2, (1, 2), keepdims=True)
        strains = np.stack([np.tile(np.eye(3), (copies, 1, 1)), np.tile(-np.eye(3), (copies, 1, 1)), shear])
        strain = strains[rng.integers(3, size=copies), np.arange(copies)] * rng.uniform(0.01, 0.4, (copies, 1, 1))
        shape = shapes[rng.integers(copies, size=copies)]
        there = first.mean(0) + far * way / np.linalg.norm(way, axis=2, keepdims=True)
        return there + shape + shape @ strain + 0.01 * rng.normal(size=now.shape)

    alone = places()
    alone[0] = first
    felt, together = feel(alone)[:1], feel(np.broadcast_to(first, now.shape))
    if not (np.isfinite(felt).all() and np.isfinite(together).all() and agree(together, felt)):
        return False
    for _ in range(TRIALS):
        here, there = places(), places()
        order, stays = np.roll(np.arange(copies), rng.integers(1, max(copies, 2))), rng.random(copies) < 0.5
        felt = feel(here)
        if not agree(feel(here[order]), felt[order]):
            return False
        if not agree(feel(np.where(stays[:, None, None], here, there))[stays], felt[stays]):
            return False
    return True


def agree(one: np.ndarray, other: np.ndarray) -> bool:
    """Compare what each copy feels. Where a potential is not defined, a trial tells nothing."""
    known = (np.isfinite(one) & np.isfinite(other)).all((1, 2))
    one, other = (np.where(known[:, None, None], x, 0) for x in (one, other))
    allowed = ALIKE * np.maximum(1e3, np.abs(other).max((1, 2), keepdims=True))
    return bool((np.abs(one - other) <= allowed).all())


def write_topology(replica: zarr.Group, simulation: Simulation, chosen: np.ndarray, among: str) -> None:
    """Write names, residues, masses, bonds, and charges if a `NonbondedForce` has them."""
    system, atoms = simulation.system, list(simulation.topology.atoms())
    if len(atoms) != system.getNumParticles():
        raise ValueError(f"the topology has {len(atoms)} atoms, and the system {system.getNumParticles()} particles")
    per_atom = {
        "masses": np.array([system.getParticleMass(int(i)).value_in_unit(unit.dalton) for i in chosen]),
        "resids": np.array([atoms[i].residue.index + 1 for i in chosen]),
    }
    for force in system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            charges = [force.getParticleParameters(int(i))[0] for i in chosen]
            per_atom["charges"] = np.array([q.value_in_unit(unit.elementary_charge) for q in charges])
    bonds = np.array([(a.index, b.index) for a, b in simulation.topology.bonds()], "i8").reshape(-1, 2)
    write_atoms(
        replica,
        names=[atoms[i].name for i in chosen],
        resnames=[atoms[i].residue.name for i in chosen],
        selection=f"{len(chosen)} of {among}",
        bonds=np.searchsorted(chosen, bonds[np.isin(bonds, chosen).all(1)]),
        per_atom=per_atom,
    )
