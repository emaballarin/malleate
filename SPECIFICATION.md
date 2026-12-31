# Specification: stores, packs, windows, converters

31/12/2026, pack format 1. Array datasets for research: molecular dynamics, robots, sensors, weather. Record or import runs, reshape them, and draw random training windows. This file says how the data are stored and why, with the measurements behind each choice. It is for those who change the package, or need to know exactly what it does; `README.md` is the way in.

**In one line:** Zarr v3 is the raw archive and the interchange format, local or on S3. Safetensors is the memory-mapped training copy. Windows are indices computed on the fly, never stored.

```python
from malleate import Recorder, Windows, build_pack, cut, new_replica

with new_replica("raw.zarr", "run1", dt=2, dt_unit="ms") as run:  # all or nothing
    with Recorder(run, "signals") as log:
        for state, action in simulation:
            log.add(state=state, action=action)
cut(run, "raw.zarr", {"early": (0, 4000), "late": (5000, None)})  # steps
pack = build_pack("raw.zarr", "packs", ["signals/state"], replicas=["early", "late"])
batch = Windows(pack, ["early"], n=3, lag=10)[[0, 7, 42]]  # .x, .ok, .replica, .start, .copy
```

| File | What it is for |
|---|---|
| `README.md` | What the package is, how to install it, first steps |
| `DATASETS.md` | Making and reshaping datasets: record, cut, derive, copy, split |
| `SIMULATION.md` | GROMACS and PLUMED files: what each is for, and how it enters and leaves |
| `SENSORS.md` | Robot and sensor recordings: LeRobot, xarray and HDF5 |
| `ENVIRONMENT.md` | What to install, and the versions tested |
| `PROJECT.md` | For work on the package: layout, commands, contracts to keep |

| Module of `malleate` | What it does |
|---|---|
| `rawstore` | Writes, seals, verifies and archives raw stores |
| `windowpack` | Packs a raw store into memory-mapped files and samples windows from them |
| `edit` | Cuts and copies replicas, and derives variables |
| `record` | Records any simulator or robot, step by step |
| `configs` | Simulation inputs and splits as dataclasses and JSON |
| `dynamics` | Runs an OpenMM simulation straight into raw |
| `trajectory` | GROMACS trajectories to raw, and back as `.xtc` |
| `colvar` | PLUMED COLVAR files to raw and back |
| `episodes` | LeRobot datasets to raw |
| `cf` | xarray datasets to raw, by the CF rules, and a view of raw as one |
| `hdf5` | Arrays of any HDF5 file, such as a saved MuJoCo run, to raw |
| `time_batches` | Times a pack on the disk it will be used from |

The core (`import malleate`) needs NumPy, Zarr, `numcodecs[pcodec]` and `msgspec`. Each converter brings its own dependency, as an extra: `malleate[simulation]`, `[openmm]`, `[recordings]`, `[s3]`, `[train]`, or `[all]`. From the shell: `malleate show`, `verify`, `archive`, `trajectory` and `time`; without installing, `python -m malleate` with `src` on the path.

`tests/` holds 780 tests, `reference/` the small recordings they use, and `checks/` the scripts behind the measurements here, with their output in `checks/results/`.

## 1. Which format

The question that decides it is what a read looks up.

| A read asks for | Use | Main downside |
|---|---|---|
| A whole tensor, by name (weights) | safetensors | No checksum, no compression |
| A slice of an N-D array (archive, S3) | Zarr v3, sharded | Always decodes whole chunks; unsafe defaults |
| Windows in time, at random (training) | Memory-mapped safetensors | Fast only once in memory; must be local |
| One independent sample, at random (images) | Lance | No cheap slicing inside a sample |
| Columns or filtered rows (tables of results) | Parquet | Not for N-D arrays |
| An array that several writers keep editing | Icechunk, on top of Zarr | Only zarr-python reads it |

- **Pickle:** avoid. It runs code on load. safetensors and Zarr v3 both refuse Python objects, and `np.load` refuses them by default.
- **npz:** avoid, though not because of pickle. `mmap_mode="r"` is silently ignored, so every read loads the full array. It is the only format tested whose defaults catch corruption.
- **npy:** fine for local scratch. It does memory-map.
- **safetensors metadata** holds strings only. Step counts, RNG state and a SHA-256 of the file go in a JSON sidecar.

## 2. The raw store

Raw holds everything, in the dtype it was recorded in. It is written once and never edited to suit an experiment.

```
raw.zarr/
  REPLICA/                 dt, dt_unit, t0, complete, arrays; system, condition, label
    GROUP/                 every, offset (default 1, 0): the clock its variables share
      VARIABLE             time first; sha256; units, reduce, range; NaN where missing
      VARIABLE_ok          bool, only if readings are missing; may lack the last axes
    inputs/                small files kept as they are, byte for byte
splits/v1.json             train / eval / test: lists of replica names
packs/                     derived, safe to delete
```

```python
from malleate.rawstore import new_replica, write_array

accel, ok, volts = load_trial()  # (time, sensor, axis) with NaN; (time, sensor); (time/10,)

with new_replica("raw.zarr", "robot1_trial3", dt=1, dt_unit="ms", system="robot1") as trial:
    imu = trial.create_group("imu")
    write_array(imu, "accel", accel, units="m/s2", reduce="mean")
    write_array(imu, "accel_ok", ok)
    power = trial.create_group("power", attributes={"every": 10})
    write_array(power, "volts", volts, units="V", reduce="mean")
```

- **Time** is an integer step. `dt`, its unit, and `t0` if step 0 is not at time 0, belong to the replica; do not store a time vector. A store may mix time steps, a `Windows` may not, beyond differences of 0.1%.
- **Slower variables** get their own group, for example `every=10`. Do not pad them with NaN. Series in one group have one length.
- **Every array names its axes.** The writer calls the first one `time`. For an array that does not change in time, pass `dimensions=("atom",)` or the like: it cannot be packed. xarray opens any group on these names: `xr.open_zarr(raw, group="robot1_trial3/imu", consolidated=False)`.
- **Splits** are lists of replica names in a file, not folders. Windows never cross replicas, so splitting by replica prevents overlap between sets, unless the store holds a run beside pieces cut from it: draw splits with `families`, section 4 of `DATASETS.md`. `Splits` in `configs.py` reads the file and refuses a replica listed twice. It is JSON because YAML turns names such as `001` or `1_0` into numbers.
- **A run in several parts** is several replicas, and `new_replica(..., continues="run-0")` says so. The attribute `continues` then holds the replica before, `replica`, and the first part of all, `run`, by which `families` keeps the parts on one side of a split. `cut` and packs pass it on, so it also holds in stores that lack some of the parts. The replica named must be in the store, and finished. An attribute `continues` that is plain text, set by hand, counts as well, but leads only as far as the store has the parts.
- **Files worth keeping**, such as the configuration of a run: `write_file(group, path)`, and `read_file(array)` to get the same bytes back. An empty file cannot be kept.
- **All or nothing:** an error inside `new_replica` removes the replica. A killed process leaves one without `complete`, which nothing will pack; pass `replace_unfinished=True` to write it again. The same goes for files that a killed deletion left under the name.
- **One file per store:** `archive("raw.zarr", "raw.zip")` writes a finished store as one file, which every reader here takes in place of the store. Use it for many short replicas, which take about a dozen files each.
- **Larger than memory:** `ArrayWriter(group, name, shape, dtype, attributes)` takes blocks of any length through `append`, then `close`. `write_series` reads from a source block by block, and writes the mask if there are gaps.
- **On S3:** use `"s3://bucket/raw.zarr"` in place of the path. Credentials and endpoint come from the usual `AWS_*` variables. For other options, open the group with `zarr.open_group` and pass that. Everything works there but `archive`, which reads a folder. Listings are asked for afresh whenever a store is opened, so a session that stays open sees what others uploaded.

### Seals

Every array carries the SHA-256 of its dtype, shape and contents. The digest does not depend on chunks, codec, dates or location, so a copy, a download or a re-encoded store keeps it.

- **`build_pack`** compares the seal with what it reads, and stops on a difference.
- **`malleate verify raw.zarr`**, or `verify("raw.zarr")` in Python, checks a whole store, for example after copying it to or from a bucket. A finished replica lists its `arrays`, so one that is missing is reported, as are unfinished replicas. Folders with files and no `zarr.json` are reported at every depth, since Zarr passes over them. A replica that is gone as a whole leaves no trace: compare the number that the command prints. A store without any array is reported as well, for a wrong name makes an empty one. Arrays added to a finished replica are listed by `derive`, not by `write_array`.
- **`seal(node)`** adds seals to arrays written by other means. It refuses chunks that hold only the fill value: Zarr leaves those out by default, and then they look like lost ones.
- **Not covered:** attributes such as `units`, and an edit made after a pack was built, until the next verification.

### What the writer sets

| Setting | Reason |
|---|---|
| Chunks of 4 MiB, all channels together | A chunk is the smallest unit Zarr can read |
| Shards of 128 MiB | Few files. Writing takes the memory of a few shards: 421 MiB were measured |
| `PCodec` for floats and integers of 2 bytes or more | Smallest lossless option tested for FP32. It rejects 1-byte types, which get Zstd |
| CRC32C, or the Zstd checksum, on every array | Turns corruption into an error |
| Fill value NaN for floats | A lost chunk of floats never looks like data, even to a reader with default settings. Integers read as 0 there, and masks as `True` |
| `write_empty_chunks` | Keeps "never written" distinct from "all equal to the fill value" |
| Strict reads, set in the code | A lost chunk raises. No environment variable is needed |

The chunk and shard sizes are sensible defaults, not measured optima.

**Portability.** `PCodec` is stored as `numcodecs.pcodec`, which is not in the core Zarr v3 specification. zarr-python reads it with `numcodecs[pcodec]` installed; the Rust library zarrs [lists it as experimental](https://docs.rs/crate/zarrs/latest/source/doc/status/codecs.md). For a bucket meant for other tools, `cut(replica, target, {name: (0, None)}, portable=True)` re-encodes with byte shuffle and Zstd: 2.0× to 2.4× larger on MD positions, with the same seals.

## 3. Packs and windows

```python
import grain

from malleate.windowpack import Windows, build_pack, statistics

pack = build_pack("raw.zarr", "packs", ["imu/accel"])
train = Windows(pack, train_replicas, n=3, lag=100)
mean, std = statistics(pack, train_replicas)["imu/accel"]  # per channel, FP64
batches = (
    grain.MapDataset
    .range(len(train))
    .seed(master_seed)
    .shuffle()
    .batch(256, drop_remainder=True)
    .map(train.__getitem__)
)
batch = batches[0]
batch.x["imu/accel"]  # (256, 3, sensors, axes), FP32
batch.replica, batch.start  # index into train_replicas, and start in base steps
```

`n`, `lag` and `stride` are free at sampling time and need no new pack. Grain works for PyTorch too: wrap the arrays with `torch.from_numpy`.

```
packs/
  HASH/pack.json                      settings, and one entry per replica
  files/REPLICA-KEY.safetensors       values, moments, counts of present channels
  files/REPLICA-KEY.json              SHA-256 and size of that file
```

`KEY` hashes what decides the file, whose tensors are in an order of their own, whatever order was asked for: the seals of the variables and masks it uses, their clock and averaging rules, the settings, and `PACK_FORMAT`. So:

- **Adding a replica** packs that replica only. **Adding an unused mask or variable** packs nothing.
- **A copy of the raw store**, local or on S3, gives the same pack.
- **Concurrent builds are safe.** The first finished file is kept and never replaced. They repeat each other's work, though. Build once before launching an array of jobs, or give each process its own `replicas=[...]` and finish with a call for all of them.

| Argument of `build_pack` | Meaning |
|---|---|
| `replicas` | Which to include; all by default |
| `every`, `offset` | The pack's clock. Must be a multiple of every variable's own `every` |
| `average` | Average the first this many base steps of each `every`; 1 keeps a single step |
| `mask` | Also apply `VARIABLE_MASK`, on top of `VARIABLE_ok` |
| `min_block` | Fraction of an average that must be present, default 0.5. 0 needs one reading, which for `last` is the last one |
| `dtype` | `"<f4"` by default, `"<f8"`, or `"\|u1"` for images and flags. One for all, or a mapping for the variables it names, and FP32 for the rest. Integers it would round and values it would overflow are refused, and so are complex numbers: store their parts |

| Argument of `Windows` | Meaning |
|---|---|
| `lag`, `stride` | In base steps, multiples of the pack's `every` |
| `min_present` | Fraction of channels that must be present at each step: 1 (default) keeps complete windows only, 0 keeps all |
| `pad` | Allow replicas of different shapes; padding is 0 in `x` and `False` in `ok` |
| `over` | The name of an axis of independent copies: a window is then one of them, without that axis. See "Copies" |
| `prefetch` | For packs larger than memory: request all rows of a batch at once |

- **Pack that fits in memory:** run `malleate verify packs/HASH` once before training. It checks every SHA-256 and leaves the pack cached. Leave `prefetch` off.
- **Memory:** clean data needs no stored index. Worker processes share one copy of the pack.
- **Mixed clocks:** to combine positions with velocities saved every 10 steps, build the pack with `every=10`.
- **Statistics** come from moments stored per replica, so any split is a merge and nothing is reread. Pass training replicas only. A channel that was never read gets NaN.
- **Clean up:** delete `packs/` whole. After a killed build, `packs/files/*.partial` can go once no build is running.

### Images

```python
film = build_pack("raw.zarr", "packs", ["camera/rgb", "arm/state"], dtype={"camera/rgb": "|u1"})
```

- **Bytes stay bytes** where `dtype` says so, for variables that raw holds as `uint8` or booleans. Batches carry them as `uint8`: turn them into floats on the GPU, and before any subtraction, which would wrap around.
- **It has to be said,** because the default gives floats, in 4 times the space. For 6,000 frames of 96 × 96 × 3 the packs take 184 and 658 MiB, and 64 windows of 4 frames 1.2 to 1.5 ms against 4.4 to 5.1, from memory (`checks/results/images.txt`).
- **Dropped frames are gaps** like any other: 0 in `x`, false in `ok`. A frame must be missing as a whole, because bytes have no NaN, and only the count of its channels tells. Pack one with holes as FP32.
- **Averages** do not fit into bytes. Declare `reduce="last"`, or pack as FP32.
- **Statistics** are per pixel and colour, and take 24 bytes for each in every replica: as much as 24 frames.
- **Compressed video** is not read. Decode it, and write the frames to raw, which compresses them without loss.

### Copies

A variable may hold many independent samples of one system at each step, along an axis with a name, as `openmm_to_raw(..., copies=64)` writes them: `(time, copy, atom, xyz)`.

```python
pack = build_pack("butane.zarr", "packs", ["particles/positions"])
train = Windows(pack, ["run-0", "run-1"], n=2, lag=1, over="copy")
batch = train[np.arange(256)]
batch.x["particles/positions"]  # (256, 2, atoms, 3)
batch.replica, batch.copy, batch.start  # where each comes from
mean, std = statistics(pack, ["run-0", "run-1"], over="copy")["particles/positions"]  # (atoms, 3)
```

- **An index** stands for a replica, a copy and a start, in this order. Windows of one copy follow one another, so shuffle.
- **Any axis but time** can be named, wherever it is. It must have one length within a replica, and may have another in the next. A variable without it, such as the box, is the same for all copies.
- **Gaps** count for each copy by itself: `min_present` is the share of the channels of that copy, and those without the axis.
- **Statistics** need `over` as well. Without it, each copy has a mean of its own.
- **Splits list replicas,** so all copies of a run are on one side. Make another run for `eval` and for `test`. Copies often share their first frame, a thermostat or a box, and a split between them would share these too.
- **Why an axis:** 500 trajectories of 20 frames of 8 atoms take 2,001 files in raw and 1,001 in the pack as replicas, and 5 and 3 as copies; a batch of 256 pairs takes 1.70 ms and 0.05 ms. With 7,000 copies, 133,000 windows are indexed in 0.3 ms, or in 32 ms if 0.1% of the atoms are missing (`checks/results/copies.txt`).
- **`pack.json`** holds the names of the axes, in `axes`. The data files do not, so a pack from before 31/12/2026 is built again without writing them anew.

### Averaging

Read section 4 before averaging anything.

```python
smooth = build_pack("raw.zarr", "packs", ["imu/accel"], every=100, average=20)
```

Each averaged variable must declare how, in its `reduce` attribute. Without one, packing refuses.

| `reduce` | Use for |
|---|---|
| `mean` | Ordinary quantities |
| `circular`, with `range=[lo, hi]` | Angles, wrapped coordinates. The result stays in [lo, hi), like the data |
| `last` | Discrete states and flags |
| `none` | Anything with no meaningful average |

A circular mean is arbitrary if the angles cancel. `pack.json` records the `shortest_resultant` of each variable: 1 means identical angles. For 100 unrelated angles the median is 0.083 and the 99th percentile 0.215, so a value in that region means some block has no direction.

### Gaps

```python
import numpy as np

batch = Windows(pack, train_replicas, n=3, lag=100, min_present=0)[np.arange(256)]
batch.x["imu/accel"]  # 0 where missing
batch.ok["imu/accel"]  # False where missing; use it to mask the loss
```

- **No mask means complete.** Packing checks this, and any value it uses that is not finite stops the build with its base step. So does a mask that the replica lists and that is gone.
- **`ok` is always there,** in the shape of `x`, so a loss that masks runs on every pack. Where nothing can be missing it is a view of a single True: one byte, and not to be written to. It is written out in full when a batch goes from one process to another: 1.10 MiB for a batch of 0.88.
- **Zeros, not NaN, in `x`:** a NaN gives NaN gradients even where the loss masks it out.
- **Scattered failures need `min_present=0`.** With 1% of readings missing across 100 channels, only 4.9% of triplets are complete.
- **Deliberate gaps** go in a named mask in raw, such as `accel_drop30`, selected with `mask="drop30"`. The clean values stay available as ground truth.
- **Never redraw deliberate gaps per batch.** With overlapping triplets each reading appears in 3 windows, so at 30% missing only 0.3³ = 2.7% stays hidden after one epoch.

```python
import zarr

keep = np.random.default_rng(gap_seed).random(ok.shape) > 0.3
write_array(zarr.open_group("raw.zarr")["robot1_trial3/imu"], "accel_drop30", keep)
gappy = build_pack("raw.zarr", "packs", ["imu/accel"], mask="drop30", replicas=["robot1_trial3"])
```

## 4. Skip or average

For $x_{t+1} = A x_t + w_t$, keeping every $k$-th step gives a system with operator exactly $A^k$. Averages $y_j$ over blocks of the $k$ steps do not: neighbouring blocks share noise, and

$$y_{j+1} = A^k y_j + e_j, \qquad \mathbb{E}[e_j y_j^\top] \neq 0, \qquad \mathbb{E}[e_{j+1} y_j^\top] = 0.$$

With $C_\ell = \mathbb{E}[y_{j+\ell}\, y_j^\top]$ of centred data, every squared-error loss that predicts the next step converges to $C_1 C_0^{-1}$, which is not $A^k$. The third relation gives an estimator that is: $A^k = C_2 C_1^{-1}$.

Scalar case, with $k = 100$ steps equal to one correlation time (true value 0.368). `m` is the `average` argument:

| Fit | Clean | Noise as large as the signal |
|---|---|---|
| Prediction loss, `m=1` (skip) | 0.370 | 0.186 |
| Prediction loss, `m=20` | 0.395 | 0.375 |
| Prediction loss, `m=100` | 0.544 | 0.537 |
| Two-step rollout loss, `m=100` | 0.497 | 0.492 |
| $C_2 C_1^{-1}$, `m=1` | 0.366 ± 0.061 | 0.369 ± 0.119 |
| $C_2 C_1^{-1}$, `m=100` | 0.367 ± 0.041 | 0.367 ± 0.041 |

± is the spread between single replicas of 2000 kept steps. The estimator removes the bias with or without averaging; averaging only narrows the spread, here 2.9×.

**Rule**

| Data | Goal | Do |
|---|---|---|
| Clean | Any | Skip: `average=1` |
| Noisy | Estimate an operator | Centre the data, `average=every`, then $C_2 C_1^{-1}$ on triplets |
| Noisy | Train with a prediction or rollout loss | A short average, `average` well below `every` |

- **Centring matters** for $C_2 C_1^{-1}$: with a mean of 5 standard deviations left in, its error was 113%, against 1.8% (`checks/results/centring.txt`).
- **Length of a short average.** It trades the bias of averaging, about $m/3\tau$, against the shrinkage from noise, about $r/m$, where $\tau$ is the correlation time in steps and $r$ the noise-to-signal variance ratio. They cancel near $m = \sqrt{3 r \tau}$, within 1.1 steps of the measured crossing in all 8 noisy rows of `checks/results/averaging.txt`. That is a cancellation for one time scale, not a correction: with several, sweep `average`.
- **As a training loss**, $\lVert \hat C_2 - F \hat C_1 \rVert^2$ on one mini-batch is itself biased. In a 2-D system its error was 6.4% at batch 16 and 1.0% at batch 256. Multiplying the residuals of two half-batches instead gave 0.9% at both.
- **Non-linear encoders:** the encoding of an average is not the average of encodings, so none of this carries over to averaged inputs. Untested here.

## 5. Converters

Zarr is the hub. Every outside format converts to raw and back, never straight to another format or to a pack.

| Pair | To raw | From raw |
|---|---|---|
| Pack (safetensors) | `pack_to_raw` | `build_pack` |
| OpenMM, while it runs | `openmm_to_raw` | None: it is a simulation, not a file. `raw_to_xtc` gives one |
| PLUMED COLVAR | `colvar_to_raw` | `raw_to_colvar` |
| GROMACS `.xtc`, `.trr` | `trajectory_to_raw` | `raw_to_xtc`; no way back to `.trr` |
| xarray `Dataset`, netCDF under CF | `xarray_to_raw` | `raw_to_xarray`, or `xr.open_zarr` on the store itself |
| LeRobot dataset | `lerobot_to_raw` | None: raw lacks the video, tasks and statistics it needs |
| HDF5 of any layout | `hdf5_to_raw` | None: there is no layout to aim at. netCDF-4, through xarray, is HDF5 |

`SIMULATION.md` defines the two simulation pairs, `DATASETS.md` the way from OpenMM, `SENSORS.md` the last three. A format without a converter comes in through an xarray `Dataset`. Velocities and forces have no way back, since `.xtc` cannot hold them; COLVAR can, for a few atoms.

The rules for a new pair:

1. **Both directions**, or a written reason why one is missing.
2. **One function each**, `X_to_raw(source, replica, ...)` and `raw_to_X(replica, target, ...)`, in one module per format.
3. **To raw writes into an open replica**, through the writer only. The caller opens it with `new_replica`, so several files of one run share one replica and one clock, and all-or-nothing behaviour comes for free.
4. **To raw places its file on the replica's clock,** with `place_on_clock` for simulations, where a missing time is a fault, or `place_with_gaps` for recorders, where it becomes a gap. Both take times in any unit, also absolute ones, and refuse those that are repeated or off the steps. Nothing is resampled, cast or filled.
5. **From raw reads through `read_blocks`**, so damage is not exported, and leaves no file if it fails.
6. **Variables are continuous in time unless they declare a `range`.** A coordinate wrapped by a box that changes with time has no fixed range, so it must be made continuous first.
7. **Losses are listed** in the module's docstring: rounding, dropped fields, metadata with no counterpart.
8. **Two tests:** raw → X → raw gives equal seals for all that X can hold, and X → raw → X gives equal readings. If the format has a reference program, a third: that program reads the result.

`pack_to_raw` returns what the pack holds, on the pack's clock. It cannot restore steps that packing skipped or averaged. Without a store on disk, use `zarr.storage.MemoryStore()` between the two halves of a conversion.

## 6. Measurements

Sandbox with 2 cores and 15 GiB of RAM; versions are in `checks/results/versions.txt`. The ratios carry over to other machines better than the times do.

**Random triplets in time.** 256 per batch, from 6 replicas × 102,400 steps × 100 atoms × 3, FP32, with files cached. The payload is 0.88 MiB per batch.

| Layout | Lag 1 | Lag 100 | Data accessed at lag 100 |
|---|---|---|---|
| Zarr as in section 2 | 362 ms | 374 ms | 459.31 MiB read |
| Zarr, 1024-step chunks, Zstd | 227 ms | 253 ms | 266.63 MiB read |
| Zarr, 32-step chunks, Zstd | 115 ms | 200 ms | 93.66 MiB read |
| Lance, one row per step | 5.30 ms | 10.98 ms | 0.89 MiB read |
| **Memory-mapped safetensors** | **0.32 ms** | **0.36 ms** | 3.86 MiB of memory pages touched |

**The same pack when not cached**, at lag 100 on the sandbox's virtual disk, 3 runs each:

| State | Time per batch | Read from disk per batch |
|---|---|---|
| Evicted from memory | 10.5 to 10.6 ms | 13.9 MiB |
| Evicted, `prefetch=True` | 3.5 to 3.6 ms | 3.4 MiB |
| Cached | 0.31 to 0.33 ms | 0 |
| Cached, `prefetch=True` | 0.72 to 0.75 ms | 0 |

These are not true cold reads: the host behind a virtual disk keeps its own cache. In an earlier round of timings, two evicted runs after a pause took 760 and 864 ms, about 1 ms per row. A physical disk does not do that. The same pack on the NVMe of a laptop in use, 5 runs each (`checks/results/time_batches_nvme.txt`):

| State | Time per batch | Read from disk per batch |
|---|---|---|
| Evicted from memory | 9.8 to 11.0 ms | 14.0 MiB |
| Evicted, `prefetch=True` | 4.1 to 4.6 ms | 3.4 MiB |
| Cached | 0.47 to 0.50 ms | 0 |
| Cached, `prefetch=True` | 1.10 to 1.15 ms | 0 |

**Gaps**, at lag 100:

| Data | Windows kept | Index | Time per batch |
|---|---|---|---|
| Clean | 100% | 0 bytes | 0.30 ms |
| 1% missing, complete windows only | 4.9% | 0.24 MB | 0.28 ms |
| 1% missing, all windows and mask | 100% | 0 bytes | 0.45 ms |

**Independent samples.** 256 random ones out of 4096 × 3 × 32 × 32 FP32, payload 3.00 MiB:

| Layout | Reads | MiB read | Size |
|---|---|---|---|
| Zarr, 512-sample chunks | 8 | 31.09 | 31.1 MiB |
| Zarr, 1-sample chunks | 256 | 1.53 | 24.6 MiB in 4096 files |
| Zarr, 1-sample chunks in 1024-sample shards | 8 | 23.85 | 24.6 MiB in 4 files |
| The same, with a 4 KiB merge gap | 240 | 1.60 | 24.6 MiB in 4 files |
| Lance | 237 | 3.00 | 48.0 MiB |

zarr-python [merges nearby reads](https://zarr.readthedocs.io/en/stable/blog/zarr-python-330/) by default. Lower `array.sharding_coalesce_max_gap_bytes` before opening the array to stop it; changing it afterwards has no effect.

**Corruption.** One random bit flipped in a data file, 200 trials each:

| Format | Read back wrong, no error |
|---|---|
| safetensors, npy, Lance, Zarr with default settings | 200 of 200 |
| Icechunk with default settings | 199 or 200 of 200, depending on the run |
| npz | 0 of 200 |
| **Raw store: values, gap mask, box, topology** | **0 of 200 each** |

**Throughput**, 343 MiB of FP32, one process:

| Operation | MiB/s |
|---|---|
| `write_array` | 130 |
| Read with Zarr alone | 875 |
| Verify a raw store | 537 |
| `build_pack` | 219 (258 without comparing seals) |
| Verify a pack | 1498 |

## 7. What fails silently

| Failure | What it looks like | Guard |
|---|---|---|
| Lost chunk, Zarr defaults | Zeros | Strict reads and fill values, both set by the code |
| Bit flip in raw | A plausible value | Checksums, then the seal |
| Bit flip in a pack | A plausible value | `malleate verify packs/HASH`; not checked while training |
| Raw edited after sealing | A pack that no longer matches | Next build that reads it, or `malleate verify raw.zarr` |
| Mask lost from raw | Gaps in integers read as 0 | The replica lists its arrays |
| Pack built by older code | Old values reused | `PACK_FORMAT` in the key, and a test that fails if the bytes of three sample packs change. It misses what only changes the last digits of a mean |
| Parts of one run on two sides of a split | A test error that is too good | `continues=`, and `family=families(store)` for `draw_splits` |
| Copies that act on one another | Samples that are not independent | `openmm_to_raw` tries the forces on them, as far as `DATASETS.md` says; `Windows(over=...)` believes what the axis is called |
| `.xtc` of atoms far apart, written at a fine precision by MDAnalysis | Positions off by thousands of nm | `raw_to_xtc` refuses. Files from GROMACS are right |
| Averaged data with a prediction loss | A biased operator | None in the code: section 4 |
| Averaged wrapped coordinate | 2.598 instead of 0.098, box length 10 | `reduce="circular"` with its `range` |
| MD molecule crossing the box | A step of 6.79 nm where the drift is 1.33 nm | `trajectory` follows it; `expected_wrong_moves` tells how many are wrong at least |
| Nearest image by rounding, in a skewed box | A step of 1.80 nm stored as 3.94 | The image nearest in distance, for whole molecules |
| Views of a simulator's state | Every row holds the last state | `Recorder` copies |
| Restarted simulation | One or more time steps twice | `read_colvar` keeps the later ones; other repeats are refused |
| Killed simulation | Half a number that reads as a whole one | The last line is dropped, with a warning |
| Two outputs of a run off by one row | Plausible pairs of the wrong moments | Both are placed on the replica's clock by their own times |
| Rows that a recorder left out | A step of the wrong length | They become gaps, placed by their time stamps |
| Gap marker of a weather file, such as 99 | A plausible value | CF rules in `cf`. An undeclared marker is not caught, except netCDF's own in 4 and 8 bytes |
| Part of an HDF5 array never written | Zeros | Refused by `hdf5` if whole chunks are absent. Rows that a killed run left in space set aside cannot be told from zeros: a warning, if every array ends so |
| PLUMED input with `UNITS TIME=ns`, imported without `time_unit` | Rows fall on steps, 1000 times too early | `every · dt` of the group must equal `STRIDE` times the MD step |
| Run saved every few steps, with the simulator's own step as `dt` | Every rate wrong by that factor | `dt` is the time step times the steps per row. Pass `time=` if the file has it |
| FP32 before differencing | 1.6% error on steps of 1e-4 around 50 | Difference in FP64, then cast |

## 8. Decisions

| Decision | Why |
|---|---|
| Two formats, not one | Compression forces whole-chunk reads: 200 to 374 ms against 0.36 ms per batch |
| Store the series, not the windows | Overlapping triplets take 3× the space and fix `n`, `lag` and `stride` |
| Not Lance for time series | A sample is a window, not a row: 10.98 ms against 0.36 ms. Still the choice for independent samples |
| Not Icechunk for now | Raw is written once. Its default codec also missed at least 199 of 200 bit flips. Reconsider if several writers edit a store |
| Not int32 picometres for MD | About 6% smaller than FP32 with `PCodec`, for an extra scale factor to track |
| Identity by content, not by path or date | Zarr is copied between machines and buckets, and dates do not survive that |
| s3fs, not obstore | Both work. Zarr still labels its obstore back-end experimental |
| Prefetch is opt-in | About 3× faster on evicted data, more than 2× slower on cached data |
| Configurations as text and dataclasses, not as arrays | The kept file goes to the simulator; JSON is only a view of it |
| COLVAR and `.xtc` as the ways out to simulation people | One holds any variable exactly, the other holds atoms, and they already read both |
| xarray for reading, not for the store or the way out | It supplies netCDF, calendar dates and packing. Raw opens in xarray without an exporter |
| NumPy reads text tables, Polars writes them | Measured: `SIMULATION.md`, section 5 |
| Edits make new replicas | Raw is written once, so a cut, a copy or a derived variable never touches a sealed array, and notes its origin |
| Derived variables step by step | A function over time would depend on the blocks in which it is applied |
| Pieces are cut in time, not joined | A piece packs as its whole does. Two runs that continue one another stay two replicas on one side of a split |
| Copies as an axis, not as replicas | Two files per copy otherwise, and one simulation of many small molecules fills a GPU, where one molecule leaves it idle |
| Copies of one run are not split | What they share would be on both sides. Another run costs one more replica |
| `ok` always, not only with gaps | Else a loss that masks stops on a clean pack. The price, against 0.0.1: 0.02 ms per batch of 0.2 to 0.5, and a quarter more bytes between processes |
| No locks around builds | Each build fills a private file and names it in one step, unless the name is taken. Locks are unreliable on network disks |

## 9. Open issues

Numbers that are missing are closed.

| ID | Issue |
|---|---|
| AD-5 | Chains keep the arrangement of a trajectory's first frame, which may put them in different periodic images. Overall rotation stays, on purpose. Positions get no `reduce`, so averaging them is refused |
| AD-7 | XTC sizes come from 10 frames, 100 ps apart. Check with `python checks/xtc_sizes.py run.tpr run.xtc` |
| AD-11 | S3 was tested against a local emulator only, not a real bucket |
| AD-12 | Seals do not cover attributes. A changed `units` goes unnoticed; a changed `every` or `offset` gives a new pack, and so does a changed `reduce` or `range` when averaging. What `derived_from` and `cut_from` say is a note, not a proof |
| AD-14 | At constant pressure, atoms many boxes from where they started inherit the fluctuation of the box. Raw keeps what is needed to correct it, and nothing does so yet |
| AD-16 | Raw needs about 12 files per episode of a robot dataset. `archive` makes one file of a finished store. Packs still take two files per replica |

## 10. Reproducing the numbers

```fish
python -m pytest
for c in averaging colvar_speed integrity jumps layouts samples sealing xtc_sizes
    python checks/$c.py > checks/results/$c.txt
end
for c in centring copies images lattice wandering
    python checks/$c.py --seed 1 > checks/results/$c.txt
end
python checks/crossings.py --gmx gmx --seed 1 > checks/results/crossings.txt
python checks/xtc_limits.py --gmx gmx --seed 1 > checks/results/xtc_limits.txt
```

Two checks need the network: `checks/lerobot_sample.py`, and `checks/sensors.py`, which lists what to download. `checks/results/time_batches.txt` holds the timings of evicted data, from `malleate time packs/HASH --seed 1`. `python checks/faults.py` injects faults into the modules and reports which the tests catch.
