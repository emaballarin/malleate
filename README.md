# malleate

🔨 A hammer to make all my data look like nails. Maybe also yours.

---

`malleate` takes recordings of things that move – molecules, robots, sensors, the weather – and turns them into training batches: random windows in time, drawn in a fraction of a millisecond. It keeps the original data next to them in an open format, sealed, so that you notice if a single bit changes.

It is meant for research on dynamics: world models, latent dynamics, operator learning, anything that asks for `x(t), x(t + τ), x(t + 2τ)` and wants to change its mind about `τ` tomorrow.

- **Pick windows when you sample, not when you store.** Their length, lag and stride are arguments, and a new choice writes nothing.
- **Fast enough to forget.** A batch of 256 random triplets takes 0.4 ms from a memory-mapped pack that is in memory, and 4 to 11 ms from disk, against 370 ms from the compressed archive.
- **One clock.** Positions every 100 steps, energies every 10 and a sensor that drops readings meet at the right times, or you get an error.
- **Mistakes that usually pass in silence do not:** damaged files, half-written runs, diverged simulations, molecules torn by a periodic box, time stamps that repeat or are missing.
- **NumPy in, NumPy out.** Use it with PyTorch, JAX, or neither.

## Install

You need Linux and Python 3.14.11 or newer. Wheels are published to GemFury, **not** to PyPI:

```sh
pip install --extra-index-url https://fury.ballarin.cc/pypi "malleate[all]"
```

or, in a project managed by `uv`, set `requires-python = ">=3.14.11"` in its `pyproject.toml` (`uv init` writes a lower version, which does not resolve), add this to the file, and then `uv add "malleate[all]"`:

```toml
[[tool.uv.index]]
name = "fury-ballarin"
url = "https://fury.ballarin.cc/pypi"
explicit = true

[tool.uv.sources]
malleate = { index = "fury-ballarin" }
```

`malleate` alone installs the core, which records, packs and samples. The extras add the rest: `simulation` (GROMACS, PLUMED), `openmm`, `recordings` (LeRobot, netCDF, HDF5), `s3`, and `train` (Grain); `all` is all of them.

## First steps

Record a few runs of anything you can step through in Python. Here, a noisy spring:

```python
import numpy as np

from malleate import Recorder, new_replica

rng = np.random.default_rng(0)

for run in range(10):
    x, v = rng.normal(size=(2, 3))
    with new_replica("raw.zarr", f"run-{run}", dt=10, dt_unit="ms") as replica:
        with Recorder(replica, "signals", attributes={"x": {"units": "m"}}) as log:
            for _ in range(2000):
                log.add(x=x, v=v)
                v = v - 0.01 * x + 0.05 * rng.normal(size=3)
                x = x + 0.01 * v
```

Every run is now a _replica_ in the store `raw.zarr`. If the script dies halfway through one, that one does not count, and the others are safe.

Split the runs, build a _pack_, and draw _windows_ from it:

```python
from malleate import Windows, build_pack, draw_splits, statistics

splits = draw_splits([f"run-{k}" for k in range(10)], rng, eval=0.2, test=0.2)
pack = build_pack("raw.zarr", "packs", ["signals/x", "signals/v"])

train = Windows(pack, splits.train, n=3, lag=50)  # 3 steps, 50 apart: 0, 500 and 1000 ms
batch = train[rng.integers(len(train), size=256)]

batch.x["signals/x"]  # (256, 3, 3): windows, steps, channels
batch.ok["signals/x"]  # the same shape: False where a reading is missing
batch.replica, batch.start  # where each window comes from

mean, std = statistics(pack, splits.train)["signals/x"]  # per channel, from the training runs only
```

`Windows` is a map from integers to batches, so any sampler will do. In PyTorch:

```python
import torch

order = torch.utils.data.RandomSampler(train)
loader = torch.utils.data.DataLoader(
    train,
    sampler=torch.utils.data.BatchSampler(order, batch_size=256, drop_last=True),
    batch_size=None,  # each item is a batch already
    collate_fn=lambda batch: torch.from_numpy(batch.x["signals/x"]),
)
for x in loader:
    now, soon, later = x.unbind(1)
```

## How it works

| | What it is | You |
|---|---|---|
| **Raw store**, `raw.zarr` | Everything that was recorded, compressed without loss, in [Zarr](https://zarr.dev). On disk or on S3 | keep it, copy it, publish it |
| **Pack**, `packs/…` | The variables and the time step that one experiment needs, uncompressed, in [safetensors](https://github.com/huggingface/safetensors) | delete it when you like: it is built again in seconds |
| **Windows** | Indices into a pack, computed on the fly | change `n`, `lag` and `stride` as often as you like |

Raw data are written once and never edited. What you derive or cut from them becomes a new variable or a new replica that remembers where it came from.

## Bring your own data

| You have | Use |
|---|---|
| A simulator or robot in Python, such as MuJoCo or Gymnasium | `malleate.Recorder`, as above |
| Arrays | `malleate.write_array` |
| A GROMACS trajectory, `.xtc` or `.trr` | `malleate.trajectory.trajectory_to_raw`, or `malleate trajectory` in the shell |
| PLUMED output, `COLVAR` | `malleate.colvar.colvar_to_raw` |
| A simulation in OpenMM | `malleate.dynamics.openmm_to_raw`, which runs it straight into the store |
| A LeRobot dataset | `malleate.episodes.lerobot_to_raw` |
| netCDF, or anything xarray opens | `malleate.cf.xarray_to_raw` |
| HDF5 | `malleate.hdf5.hdf5_to_raw` |

For example, a GROMACS run and its collective variables, on one clock:

```python
from malleate.colvar import colvar_to_raw
from malleate.trajectory import trajectory_to_raw

with new_replica("water.zarr", "run-0", dt=0.02, dt_unit="ps") as replica:
    trajectory_to_raw("md.tpr", "md.xtc", replica, selection="all", timestep=0.002)
    colvar_to_raw("COLVAR", replica)

pack = build_pack("water.zarr", "packs", ["particles/positions", "colvar/phi"], every=5)
pairs = Windows(pack, ["run-0"], n=2, lag=10)[[0, 1, 2]]  # atoms and angle at the same moments
```

Molecules come out whole and continuous, even where they cross the periodic box.

And back: `raw_to_xtc` and `raw_to_colvar` write files for the tools of the field, and xarray opens a raw store as it is.

## Things you will want sooner or later

- **Gaps.** Missing readings are 0 in `batch.x` and `False` in `batch.ok`. By default you only get windows without any; pass `min_present=0` for all of them.
- **A coarser clock.** `build_pack(..., every=10)` keeps every tenth step. Add `average=10` for means, but [read this first](SPECIFICATION.md#4-skip-or-average): averages bias what a model learns about the dynamics.
- **One long run.** `cut` divides it into pieces: leave some steps out between them.
- **A run in several parts.** Name the part before: `new_replica(..., continues="run-0")`.
- **Either way,** pass `family=families(store)` to `draw_splits`. It keeps the pieces and parts of one run on one side of the split, which nothing does by itself.
- **Many small molecules in one simulation.** `openmm_to_raw(..., copies=64)`, and `Windows(..., over="copy")` gives them one at a time.
- **Images.** `build_pack(..., dtype={"camera/rgb": "|u1"})` keeps them in bytes.
- **Is my data still intact?** `malleate verify raw.zarr`, or `malleate.verify("raw.zarr")` in Python, rereads everything and tells you what changed. `malleate show raw.zarr` lists what is there.
- **Too many small files.** `malleate archive raw.zarr raw.zip` makes one, which reads like the store.

## Is it for you?

**Yes,** if your data are time series on a regular clock, and you train on windows of them.

**Rather not,** if your samples are independent (images, documents: try [Lance](https://lancedb.github.io/lance/)), if events come at irregular times, or if a pack would not fit on a local disk.

This is a young package, 0.0.x: names may still change, and so may the format of packs, which you can always build again. It is tested on x86-64 Linux with some 700 tests, against the programs whose files it reads, GROMACS, PLUMED, LeRobot and xarray among them. S3 has been tested with a local stand-in only.

## Read on

| | |
|---|---|
| [DATASETS.md](DATASETS.md) | Record, derive, cut, split, train: the guide, with examples from start to end |
| [SIMULATION.md](SIMULATION.md) | GROMACS, PLUMED and OpenMM files, and what to watch out for |
| [SENSORS.md](SENSORS.md) | Robots, weather and other recordings |
| [SPECIFICATION.md](SPECIFICATION.md) | Exactly how data are stored, and the measurements behind each choice |
| [ENVIRONMENT.md](ENVIRONMENT.md) | Versions tested |

## Work on it

```sh
git clone https://github.com/emaballarin/malleate.git && cd malleate
uv venv --python 3.14 && source .venv/bin/activate
uv pip install --torch-backend cpu -c constraints.txt --overrides overrides.txt -e ".[all,test,test-s3]" ruff pre-commit
pre-commit install
pytest
```

[PROJECT.md](PROJECT.md) says how the code is laid out, and which promises it has to keep.

## Licence

MIT, see [LICENSE](LICENSE).
