"""Run an OpenMM simulation straight into a raw store.

This saves the way through a trajectory file, and what that would round or drop:
positions keep FP32 precision, and energies, velocities and forces share their clock.
OpenMM hands out positions that are continuous in time, also across a periodic box, so
they are stored as they come. Molecules are whole if they were at the start.
"""

from collections.abc import Sequence

import numpy as np
import openmm
import zarr
from openmm import unit
from openmm.app import Simulation

from .rawstore import PICOSECONDS
from .rawstore import place_on_clock
from .rawstore import SeriesWriter
from .topology import write_atoms

UNITS = {
    "positions": ("nm", unit.nanometer),
    "velocities": ("nm/ps", unit.nanometer / unit.picosecond),
    "forces": ("kJ/(mol nm)", unit.kilojoule_per_mole / unit.nanometer),
}
AXES = ("time", "atom", "xyz")


def openmm_to_raw(
    simulation: Simulation,
    replica: zarr.Group,
    *,
    frames: int,
    every: int,
    atoms: Sequence[int] | None = None,
    velocities: bool = False,
    forces: bool = False,
) -> None:
    """Advance a simulation, and add `frames` frames, `every` MD steps apart, to a replica.

    The first frame is the state before the first step, so a run takes `(frames - 1) *
    every` steps. The replica's `t0` must be the simulation's time at that moment, to 1% of
    an MD step, because OpenMM's clock is a sum that rounds, and `dt` must divide the interval
    between frames: both are checked before anything runs.
    To continue in another replica, take `every` steps first. `atoms` are the indices to
    store, all by default.

    Writes `particles/positions`, `box` if the system is periodic, `topology`, and
    `energies/potential` and `kinetic` of the whole system. Velocities are those of the
    integrator: OpenMM's leapfrog integrators hold them half an MD step before the
    positions, and the attribute `behind` says by how many ps. A run that diverges stops.
    """
    context, system = simulation.context, simulation.system
    if frames < 2 or every < 1:
        raise ValueError(f"need at least 2 frames and 1 step between them, got {frames} and {every}")
    chosen = np.arange(system.getNumParticles()) if atoms is None else np.asarray(atoms, "i8")
    if len(chosen) == 0 or (np.diff(chosen) < 1).any() or chosen[0] < 0 or chosen[-1] >= system.getNumParticles():
        raise ValueError("atoms must be distinct indices in increasing order")
    step = simulation.integrator.getStepSize().value_in_unit(unit.picosecond)
    before = context.getState().getTime().value_in_unit(unit.picosecond)
    # OpenMM adds the step to its clock over and over, and the rounding of that adds up
    t0 = replica.attrs.get("t0", 0.0) * PICOSECONDS.get(replica.attrs["dt_unit"], 1)
    start = t0 if abs(before - t0) <= 0.01 * step else before
    clock = place_on_clock(replica, start + every * step * np.arange(frames), "ps", 1e-6 * step)
    if clock["offset"]:
        raise ValueError(f"{replica.path}: the simulation is at {start} ps, pass that as `t0`")

    write_topology(replica, simulation, chosen)
    group = replica.create_group("particles", attributes=clock)
    energies = replica.create_group("energies", attributes=clock)
    kept = ["positions"] + ["velocities"] * velocities + ["forces"] * forces
    notes = {k: {"units": UNITS[k][0]} for k in kept}
    if velocities and is_leapfrog(simulation.integrator):
        notes["velocities"]["behind"] = step / 2
    writers = {k: SeriesWriter(group, k, (frames, len(chosen), 3), "f4", notes[k], AXES) for k in kept}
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
                writer.append(x[None, chosen].astype("f4"))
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


def write_topology(replica: zarr.Group, simulation: Simulation, chosen: np.ndarray) -> None:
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
        selection=f"{len(chosen)} of {len(atoms)} atoms",
        bonds=np.searchsorted(chosen, bonds[np.isin(bonds, chosen).all(1)]),
        per_atom=per_atom,
    )
