# Making and reshaping datasets: record, cut, derive, copy, split

31/12/2026. What happens to a dataset between its source and its packs. `SPECIFICATION.md` defines the stores and packs used here, `SIMULATION.md` and `SENSORS.md` the files that come in.

**In one line:** record or import a run into a replica, derive what the model needs, cut the run into pieces, split the pieces, pack.

Raw is written once, so nothing here changes a sealed array. `cut` writes new replicas, `derive` adds a variable beside its inputs, and both note what they started from.

The examples of this file run in order, as a test (`tests/test_docs.py`).

## 1. Record

### Any simulator, from Python

```python
import mujoco
import numpy as np

from malleate import Recorder, new_replica

ARM = """<mujoco><option timestep="0.002"/><worldbody><body>
  <joint name="shoulder" axis="0 1 0" damping="0.1"/><geom size=".05" pos="0 0 -.5"/>
</body></worldbody><actuator><motor joint="shoulder"/></actuator></mujoco>"""
model = mujoco.MjModel.from_xml_string(ARM)
rng = np.random.default_rng(master_seed)

for episode in range(6):
    data = mujoco.MjData(model)
    with new_replica("robot.zarr", f"arm-{episode:04d}", dt=20, dt_unit="ms") as replica:
        units = {"qpos": {"units": "rad", "fields": ["shoulder"]}}
        with Recorder(replica, "signals", attributes=units) as log:
            for _ in range(200):
                action = rng.normal(size=1)
                log.add(qpos=data.qpos, qvel=data.qvel, action=action)
                data.ctrl[:] = action
                mujoco.mj_step(model, data, nstep=10)
```

- **Values are copied at once.** `data.qpos` is a view of a state that moves on: a plain list of them holds the last state 200 times over.
- **Row $i$** holds a state and the action taken from it. A last state without an action needs a recorder of its own, on another group.
- **Names, shapes and dtypes** are those of the first step. A reward that is `0` first and `0.5` later is refused: write `0.0`.
- **A NaN stops the recording,** as a diverged run. There is no way to mark a gap here: import a file that has gaps through `SENSORS.md`.
- **Slower signals** get a recorder on another group, with `every=10`.
- **Long recordings:** pass `steps=`, the number of steps to come, and they are written as they arrive. Otherwise they stay in memory until the end.
- **Arrays that are ready** need no recorder: `write_array`, section 2 of `SPECIFICATION.md`.

### OpenMM

```python
import openmm
from openmm import app, unit

from malleate.dynamics import openmm_to_raw

topology, system = app.Topology(), openmm.System()  # two beads on a spring
residue = topology.addResidue("DIM", topology.addChain())
beads = [topology.addAtom(name, app.element.carbon, residue) for name in ("C1", "C2")]
topology.addBond(*beads)
spring = openmm.HarmonicBondForce()
spring.addBond(system.addParticle(12), system.addParticle(12), 0.15, 1e4)
system.addForce(spring)
integrator = openmm.LangevinMiddleIntegrator(300, 1, 0.002)  # K, 1/ps, ps
integrator.setRandomNumberSeed(int(rng.integers(1, 2**31)))
platform = openmm.Platform.getPlatform("Reference")
simulation = app.Simulation(topology, system, integrator, platform)
simulation.context.setPositions([[0, 0, 0], [0.15, 0, 0]])

with new_replica("dimer.zarr", "run", dt=0.1, dt_unit="ps", system="dimer") as replica:
    openmm_to_raw(simulation, replica, frames=2000, every=50)

simulation.step(50)  # it goes on, in another replica
with new_replica("dimer.zarr", "run-more", dt=0.1, dt_unit="ps", t0=200, continues="run") as replica:
    openmm_to_raw(simulation, replica, frames=500, every=50)
```

```
run/                       dt 0.1, dt_unit ps
  particles/               positions (nm); box (nm) if periodic; velocities, forces on request
  energies/                potential, kinetic (kJ/mol), of the whole system
  topology/                bonds, masses, charges, resids, as from a .tpr
  openmm/                  system.xml, integrator.xml, state.xml; version, platform, precision
```

What defined the run is kept in the group `openmm`: the system with every force, the integrator, and the state of the first frame, and as attributes the version, the platform and its precision. That is enough to set the run up again, not to repeat it to the bit, which OpenMM does not promise:

```python
from malleate import read_file

kept = replica["openmm"]
parts = [openmm.XmlSerializer.deserialize(read_file(kept[f"{k}.xml"]).decode()) for k in ("system", "integrator")]
again = openmm.Context(*parts, platform)
again.setState(openmm.XmlSerializer.deserialize(read_file(kept["state.xml"]).decode()))
```

- **The system is taken as the `Simulation` has it,** here and in the check of copies below. Parameters of a force that were changed without `updateParametersInContext` are in the file, though the run did not have them.
- **A seed of 0** is OpenMM's default, and means that it draws one, which it does not tell. A warning says so: set one, as above.
- **`inputs=False`** leaves the three files and that warning out, as for very large systems. What OpenMM cannot write, such as a `PythonForce` that cannot be pickled, is left out with a warning.
- **The clock is checked before the first step,** so a wrong `dt` costs no simulation. The first frame is the state as it is, and `t0` must be the simulation's time at that moment, to 1% of an MD step: OpenMM's clock is a sum that rounds, so 700 ps may read 699.999999997.
- **Positions are continuous** in time as OpenMM hands them out, also across the box, on all four of its platforms. They are not rounded to 0.001 nm as in an `.xtc`. Molecules are whole if they were at the start.
- **Velocities lag.** OpenMM's leapfrog integrators (Verlet, Langevin, LangevinMiddle, Nosé–Hoover) hold them half an MD step before the positions. The attribute `behind` says so, in ps.
- **`atoms=`** stores some of the atoms, with the bonds among them.
- **Long runs go in parts,** one replica each, because a killed process loses the replica that it was writing. Between two parts, take `every` steps, and pass the new time as `t0` and the part before as `continues`. A part that starts before the other ends is refused, and one that leaves another gap than `every` steps gets a warning. To be able to restart, call `simulation.saveState("end.xml")` and keep the file with `write_file(replica.create_group("inputs"), "end.xml")`.
- **`raw_to_xtc`** writes such a replica for viewers, with its `.gro` file.

### Many copies at once

One small molecule leaves a GPU idle. Many in one system, which do not act on one another, fill it, and each is a trajectory of its own:

```python
topology, system = app.Topology(), openmm.System()
chain, spring = topology.addChain(), openmm.HarmonicBondForce()
for _ in range(16):
    residue = topology.addResidue("DIM", chain)
    topology.addBond(*[topology.addAtom(name, app.element.carbon, residue) for name in ("C1", "C2")])
    spring.addBond(system.addParticle(12), system.addParticle(12), 0.15, 1e4)
system.addForce(spring)
integrator = openmm.LangevinMiddleIntegrator(300, 1, 0.002)
integrator.setRandomNumberSeed(int(rng.integers(1, 2**31)))
many = app.Simulation(topology, system, integrator, platform)

for part in ("train", "test"):  # copies of one run stay on one side of a split
    way = rng.normal(size=(16, 3))  # each run starts from places of its own, or the second would go on from the first
    ends = np.stack([0 * way, 0.15 * way / np.linalg.norm(way, axis=1, keepdims=True)], 1)
    many.context.setTime(0)
    many.context.setPositions(ends.reshape(-1, 3))
    many.context.setVelocitiesToTemperature(300, int(rng.integers(1, 2**31)))
    with new_replica("dimers.zarr", part, dt=0.1, dt_unit="ps") as replica:
        openmm_to_raw(many, replica, frames=100, every=50, copies=16)  # (time, copy, atom, xyz)
```

- **Equal, one after the other, and apart:** `copies=16` checks names, masses, bonds and constraints, and then the forces, in trial places from which the run is brought back as it was: equal copies feel the same in the same place and shape, and copies that do not act on one another feel nothing when others move. The trials run in FP64 on OpenMM's platform `Reference`, whichever runs the simulation: some 1 s for 7,000 chains of 4 beads, or for 40 dipeptides of 22 atoms with all pairs between them excluded. A nonbonded force needs exclusions, or interaction groups, for that. A tether of each copy to a place of its own is refused as well.
- **What the trials do not show:** a force that acts only beyond some 20 nm, in shapes other than those at the start, swollen, shrunk or sheared by up to 40%, or once a parameter changes, such as the weight of a bias that is 0 at the start; and a force below a millionth of a kJ/(mol nm), or a billionth of the largest on the same copy. A `PythonForce` is called for the trials as well.
- **What no force shows:** some parts of a simulation act on all copies together. A warning names a thermostat of Nosé and Hoover, a barostat, the integrators `DPDIntegrator` and `QTBIntegrator`, any `CustomIntegrator` that sums over all particles or uses the energy, and `CMMotionRemover`, which `ForceField.createSystem` adds unless `removeCMMotion=False`. It does not see a `CustomIntegrator` that treats copies differently, such as by a temperature for each.
- **The topology** is that of one copy, `atoms=` counts within one, and the energies are those of the whole system.
- **For a viewer,** take one copy out: `derive(run, "third/positions", lambda x: x[:, 2], ["particles/positions"], dimensions=("time", "atom", "xyz"), units="nm")`, and `raw_to_xtc(run, "third.xtc", positions="third/positions")`.
- **Windows** of single copies: `over="copy"`, section 5.

## 2. Derive

```python
import zarr

from malleate import derive

run = zarr.open_group("dimer.zarr")["run"]
masses = run["topology/masses"][:]


def centred(x):
    """Put the centre of mass at the origin, in FP64, and store FP32."""
    x = x.astype("f8")
    return (x - np.average(x, axis=1, weights=masses)[:, None]).astype("f4")


derive(run, "particles/centred", centred, ["particles/positions"], units="nm")
derive(
    run,
    "particles/length",
    lambda x: np.linalg.norm(x[:, 1] - x[:, 0], axis=1),
    ["particles/positions"],
    units="nm",
)
```

- **The function** gets a block of steps per input, time first, and returns as many steps. The dtype it returns is the one stored.
- **Each step must stand alone.** The function sees one block of steps after another: some 32 MiB of the largest input, which is 27 frames of 100,000 atoms. A step whose result needs its neighbours comes out wrong at the edges of the blocks, where they are missing. So ask: could step 1,000 be computed from step 1,000 alone?
  - **Yes** for distances, angles, contacts and changes of unit: use `derive`.
  - **No** for smoothing, running sums, means over time, differences between steps such as velocities from positions, and filling gaps. Compute them on the windows, once they are loaded, or on the whole array, and store the result by `write_array` while the replica is recorded.
- **How that is checked.** The first block and the last are computed again, unchanged, then with other steps in the one half, and in the other, and the first block's second half also alone. A function that then says something else of the steps that stayed is refused. Only rounding is let through: one unit in the last place of the channel's largest number, which in FP16 is 0.1% of it, and 16 times what two calls on the same block differ by, as sums on a GPU do. The half alone, where sums may be taken in another order, may differ by 16 units, 0.1% of what the channel varies, and 0.0002% of what the inputs of several channels vary. A sum over 100,000 atoms may round by more, and is refused now and then: compute it in FP64.
- **What the check cannot see** is mixing that has no effect in the places where it looks: between the halves of the first block and of the last. A moving mean over 9 steps of a contact that is 0 or 1 passes if the contact does not change there. It is then wrong wherever the contact changes near the edge of a block: 10 of 20,000 steps in one test, by up to 0.27. In the same way, a function that fills gaps passes if there is no gap in those places. Of 128 cases made to be this awkward, 2 were stored wrong. **Such a result is sealed like any other, and `verify` finds nothing.**
- **In place or not,** the function may change its input and reuse its output.
- **Gaps** reach the function as NaN. A NaN in the result is a gap at a step where a reading was missing, and an error at any other; infinity is always an error. Results that are not floating-point, such as contacts, are gaps at every step where any reading is missing, because a comparison with NaN is false. **The function has to see to that itself inside a floating-point result:** `(x < 3).mean(1)` counts a missing distance as no contact.
- **Variables must share a clock.** Otherwise build a pack on a common one, and derive in `pack_to_raw` of it.
- **The origin** is kept: `derived_from` holds the name and seal of each input, in a piece still those of the whole. What the function did is not recorded: say it in an attribute.
- **Torsions of whole molecules:** `MDAnalysis.lib.distances.calc_dihedrals(*(x[:, i] for i in quadruple))`, one frame at a time or on flattened atoms, and declare `range=[-np.pi, np.pi], reduce="circular"`.

## 3. Cut and copy

```python
from malleate import cut

steps = run["particles/positions"].shape[0]
length, gap = 400, 100  # base steps
starts = range(0, steps - length + 1, length + gap)
pieces = {f"run-{k}": (s, s + length) for k, s in enumerate(starts)}
cut(run, "pieces.zarr", pieces)
```

- **A piece is a replica like any other.** It keeps the times of its steps, through `t0`, and packs with the settings that suit the whole, if it is long enough for them. Its windows are those of the whole that lie in it, from the pack's `offset` on, if it starts at a multiple of the pack's `every` and of the stride.
- **A start** must be a multiple of every group's `every`.
- **A group without a step in the piece** is left out, such as a last state in the first piece, unless it also holds something that does not change in time.
- **What does not change in time,** such as the topology and the input files, goes into each piece.
- **Any number of pieces, one pass.** They may overlap, for the memory of up to a shard, 128 MiB, for each that covers the same steps. `cut_from` records the replica, the run it goes back to, the steps, and the fingerprint of the replica.
- **`(0, None)` copies a replica:** the same seals, attributes and packs. `fingerprint` gives one digest for all its arrays, equal for equal data wherever it is stored.
- **For other people's tools,** `cut(run, "public.zarr", {"run": (0, None)}, portable=True)` writes byte shuffle and Zstd, which other Zarr libraries read, instead of `PCodec`. On MD positions that takes 2.0 to 2.4 times the space.
- **Coarser in time** is not a cut: `build_pack(every=...)`, then `pack_to_raw`.
- **Joining** is not offered. Two runs that continue one another stay two replicas of one family, by `continues`.

## 4. Split

```python
from pathlib import Path

from malleate import Splits, draw_splits, families, from_json, to_json

robots = zarr.open_group("robot.zarr")
splits = draw_splits(robots.group_keys(), rng, eval=0.2, test=0.2, family=families(robots))
Path("splits.json").write_bytes(to_json(splits))
assert from_json(Path("splits.json").read_bytes()) == splits

ordered = Splits(train=("run-0", "run-1"), eval=("run-2",), test=("run-3",))
```

- **Families stay together.** `family=` is a function that names what replicas share. `families(store)` gives the run that each was cut from, or that it continues, by its notes, also after a detour through a pack. **Without it, a store that holds a run beside its pieces is split across them,** and training sees the steps of the test set. So is one that holds parts of a run that were not written with `continues`: add it as an attribute, or pass a function of your own, as for anything else that the store cannot know: `lambda name: name.rpartition("-")[0]`.
- **Fractions** are of families, not of steps.
- **Pieces of one long run** have no independent family to go to. Split them in time, as in `ordered`, with a gap between them. One of several times the slowest correlation time makes them nearly independent; a random split of adjacent pieces does not.
- **The generator** is an argument without a default. Log its seed.

## 5. Pack and train

```python
from malleate import Windows, build_pack, statistics

pack = build_pack("pieces.zarr", "packs", ["particles/centred", "particles/length"])
train = Windows(pack, ordered.train, n=2, lag=5)
batch = train[rng.integers(len(train), size=64)]
batch.x["particles/centred"].shape  # (64, 2, 2, 3): windows, steps, atoms, xyz
mean, std = statistics(pack, ordered.train)["particles/length"]
```

**Of many copies, one at a time:** `over` names their axis. Each index is then a copy and a start.

```python
dimers = build_pack("dimers.zarr", "packs", ["particles/positions"])
one = Windows(dimers, ["train"], n=2, lag=5, over="copy")
pairs = one[rng.integers(len(one), size=64)]
pairs.x["particles/positions"].shape  # (64, 2, 2, 3): windows, steps, atoms, xyz
mean_of_one, std_of_one = statistics(dimers, ["train"], over="copy")["particles/positions"]  # (2, 3)
```

**In PyTorch:** a sampler that yields lists of indices, and no collation.

```python
import torch

order = torch.utils.data.RandomSampler(train, generator=torch.Generator().manual_seed(int(rng.integers(2**63))))
loader = torch.utils.data.DataLoader(
    train,
    sampler=torch.utils.data.BatchSampler(order, batch_size=64, drop_last=True),
    batch_size=None,
    collate_fn=lambda batch: torch.from_numpy(batch.x["particles/centred"]),
)
first = next(iter(loader))
```

**States with all actions between them,** as world models want: two views of one pack whose windows span the same steps. Here the model sees a state every 5 steps, and the 5 actions that follow each.

```python
robot = build_pack("robot.zarr", "packs", ["signals/qpos", "signals/action"])
skip, history = 5, 3
fine = Windows(robot, splits.train, n=skip * history, lag=1)
index = rng.integers(len(fine), size=32)
window = fine[index]
states = window.x["signals/qpos"][:, ::skip]  # (32, 3, 1)
actions = window.x["signals/action"].reshape(32, history, -1)  # (32, 3, 5)
```

**Images** stay in bytes if the pack is told so:

```python
with new_replica("film.zarr", "clip", dt=100, dt_unit="ms") as replica:
    with Recorder(replica, "camera") as log:
        for _ in range(50):
            log.add(rgb=rng.integers(0, 256, (24, 24, 3), dtype="u1"), state=rng.normal(size=2))

film = build_pack("film.zarr", "packs", ["camera/rgb", "camera/state"], dtype={"camera/rgb": "|u1"})
frames = Windows(film, ["clip"], n=4, lag=1)[np.arange(8)].x["camera/rgb"]  # (8, 4, 24, 24, 3), uint8
pixel_mean, pixel_std = statistics(film, ["clip"])["camera/rgb"]  # (24, 24, 3)
colour_mean = pixel_mean.mean((0, 1))
colour_std = np.sqrt((pixel_std**2 + (pixel_mean - colour_mean) ** 2).mean((0, 1)))
```

**Small enough for the GPU:** `train[np.arange(len(train))]` returns every window at once.

## 6. Many short replicas

A replica takes about a dozen files in raw. A finished store can be kept, moved and read as one:

```python
from malleate import archive

archive("robot.zarr", "robot.zip")
again = build_pack("robot.zip", "packs", ["signals/qpos", "signals/action"])
assert again == robot
```

- **An archive is read-only,** and gives the same packs as its store. It is written uncompressed, because the chunks are compressed already, and compared with the seals before it gets its name.
- **Packs** still take two files per replica.
- **`malleate show robot.zip`** and `malleate verify robot.zip` work as on a store.
