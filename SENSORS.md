# Sensor recordings and saved robot runs: LeRobot, xarray and HDF5

31/12/2026. How recordings enter the array-data formats of `SPECIFICATION.md`. The importers were compared with what LeRobot 0.7.1 and xarray 2026.12.0 read from the same files, with a run of MuJoCo 4.2.0, and with public recordings (`checks/results/sensors.txt`, `lerobot_sample.txt`).

**In one line:** three ways in, and no exporter, because xarray opens a raw store as it is.

## 1. Which way in

| Source | Module | The file states | To add |
|---|---|---|---|
| LeRobot dataset | `malleate.episodes` | Episodes, features, nominal rate | Units, if known |
| netCDF, Zarr, or a `Dataset` built in memory from any other reader | `malleate.cf` | By the CF conventions: time, units, gaps, packing | The step, `dt` |
| HDF5 of no particular layout, such as a saved MuJoCo run | `malleate.hdf5` | Names and shapes | The clock, the episodes, units, the marker of a gap |

What the three share:

- **At least two rows:** one alone has no clock.
- **One clock per source.** Signals are brought onto a common clock before the files get here. Nothing is resampled. A time stamp may be off its step by 1% of a step, or by the rounding of its dtype; anything further is refused.
- **Absent rows become gaps** in xarray and HDF5 sources: NaN, with `VARIABLE_ok` false. A file with fewer than half of its rows is refused, because it has a wrong time stamp or is a log of events.
- **NaN needs a reason.** It is a gap where the format says so (xarray) or the caller does (`missing=` for HDF5). Anywhere else it stops the import, as a diverged run.
- **A replica is one episode, run or station,** opened by the caller as for every converter.

## 2. LeRobot

```fish
hf download lerobot/pusht --repo-type dataset --include "meta/*" --include "data/*" --local-dir pusht
```

```python
from malleate.episodes import lerobot_to_raw, read_lerobot
from malleate.rawstore import new_replica

data = read_lerobot("reference/lerobot")
for episode in data.episodes:
    name = f"sample-{episode:06d}"
    with new_replica("raw.zarr", name, dt=data.dt, dt_unit="s") as replica:
        lerobot_to_raw(data, episode, replica)
```

| In the dataset | In raw |
|---|---|
| Episode | Replica |
| Feature of numbers, `observation.state` | `frames/observation.state`, in its dtype, `(time, *shape)`; shape `[1]` becomes `(time,)` |
| `names` of the channels | `fields`, if there is one name per channel, in a list or by place (`{"x": 0, "y": 1}`) |
| `fps`, `frame_index` | The clock |
| Task | `tasks`, an attribute of the replica; also a variable `task_index` if it changes within the episode |
| `timestamp`, `episode_index` | Checked, not stored |
| `index` | Its first value, noted as `first_index` |
| Images, video, text | Left out, and listed in `skipped` |

- **Versions 2.0, 2.1 and 3.0,** in the standard storage. `lerobot/pusht`, which the hub offers in 2.1 and 3.0, gives the same seals from either.
- **Time is nominal.** LeRobot writes the frame number over the frame rate, so jitter of the recording cannot be seen. The replica says so: `dt_source` is `nominal`.
- **`next.reward` and its like** belong to the step that starts at their row.
- **Refused:** metadata that lists fewer episodes or frames than `info.json`, or one twice; rows missing or out of order, rows of another length than the feature, time stamps off their frame by 1% of a step or 0.1 ms, values that are not finite, and data files without a Parquet footer, which an unfinished recording leaves behind.
- **On a random sample** of 60 public datasets, 57 were imported: 4,897 episodes, 1,246,518 frames. The other three carry the LeRobot tag, but lack `meta/episodes.jsonl`. Datasets of more than 200,000 frames were not tried, and the totals were not compared with `info.json`, which the importer does by now.
- **Many short episodes cost files,** not bytes. `lerobot/pusht` has 206 episodes in 1 file; in raw they are 2,473 files, and in a pack 413. Import runs at 35 episodes per second. For tens of thousands, import into memory and keep the pack only: pass `zarr.open_group(zarr.storage.MemoryStore(), mode="a")` in place of the path.
- **More than 65,530 replicas** in one `Windows` need a higher `vm.max_map_count`: Linux allows that many memory maps per process by default, and each replica is one.

## 3. xarray, and CF for weather data

```python
import xarray as xr

from malleate.cf import start_of, xarray_to_raw

buoy = xr.open_dataset("reference/buoy.nc", decode_cf=False)
buoy = buoy.squeeze(["latitude", "longitude"])
buoy.wind_dir.attrs |= {"range": [0, 360], "reduce": "circular"}
with new_replica("raw.zarr", "buoy", dt=600, dt_unit="s", t0=start_of(buoy)) as replica:
    xarray_to_raw(buoy, replica, group="weather")
```

- **Open with `decode_cf=False`.** Values then keep their recorded dtype, and the importer applies the CF rules itself. A decoded `Dataset` works too, but some of what the file said is gone by then: integers are floats, times in FP32 no longer show how coarse they were, and gap markers that xarray missed are readings.
- **Select, rename and annotate in xarray first.** Everything in the `Dataset` that depends on time is imported. There is no second syntax for choosing.
- **One station per replica:** import `data.isel(station=i)` for each. Importing them together makes the station a channel, and a split by replica can then no longer separate stations.

| In the dataset | In raw |
|---|---|
| Dates, on the standard calendar | Steps. `t0` counts from 1970-01-01 UTC, noted in `t0_since`, whatever the file counts from |
| `_FillValue`, `missing_value`, NaN | NaN with `VARIABLE_ok` false; 0 for integers. Markers are compared with what the file holds, before unpacking. That finds some that xarray misses: one in FP64 for FP32 data, or one that an FP32 scale rounds |
| A boolean `VARIABLE_ok` beside a variable | Its mask, matched by the names of the axes, in its own shape |
| `scale_factor`, `add_offset`, `_Unsigned` | Unpacked values, in the dtype xarray chooses, or FP64 for a scale in whole numbers; the packing is noted |
| Other attributes | Kept |
| Heights, stations, coordinates | Arrays without time, if they share an axis with a series, with NaN where missing. Text and single values become attributes, unpacked, with `NAME_units` |
| Bounds of the time axis or of a climatology, text and dates that change in time, other time axes | Left out, and listed in `skipped`. Import another axis with `time=` |

- **Unpacking is cheap.** A reanalysis stored as `int16` takes 3,654 KiB in raw as unpacked FP64, against 3,143 KiB as integers: `PCodec` finds the scale again.
- **Refused:** repeated times, times off the steps, FP32 times too coarse for the step, months as a unit, calendars without leap days, ragged arrays that join several stations, gap markers and limits given as text, and values outside `valid_range`, `valid_min` or `valid_max`. Limits of packed data are packed, unless they have the unpacked type.
- **Refused too:** 9.96921e+36 and its like in 4 and 8 bytes, signed or not, which netCDF reads where nobody wrote, if `_FillValue` does not name it. In 1 and 2 bytes these are ordinary numbers, such as -127 and 65535, and pass.
- **Behind a mask,** values may be anything: they are gaps already.
- **Not caught:** any other gap marker that the file does not declare, such as a bare -9999. Set `_FillValue` before importing.
- **Quality flags** come in as variables and are not applied. To use them, write a boolean `VARIABLE_good` and pack with `mask="good"`.
- **Averages:** `cell_methods` tells whether a value is already a mean over its interval. Such data suit the estimators for full blocks in section 4 of `SPECIFICATION.md`, and not a prediction loss.

On a year of a NOAA buoy, 18 years of an EBAS station and two years of a reanalysis, all 6,391,726 values and gaps equal those that xarray decodes. The buoy lacks 97 of its 50,547 rows.

## 4. HDF5

HDF5 has no rule for time, units or episodes, so they are arguments. Two common layouts:

```python
from itertools import pairwise

import h5py
import numpy as np

from malleate.hdf5 import hdf5_to_raw

with h5py.File("lift.hdf5") as f:  # robomimic: a group per episode, 20 Hz
    for name, demo in f["data"].items():
        with new_replica("raw.zarr", name, dt=50, dt_unit="ms") as replica:
            hdf5_to_raw(demo, replica, {"state": "states", "action": "actions"})

joints = ["rootx", "rootz", "rooty", "thigh_joint", "leg_joint", "foot_joint"]
with h5py.File("hopper.hdf5") as f:  # D4RL: episodes joined, 4 steps of 2 ms per row
    ends = np.flatnonzero(f["timeouts"][:] | f["terminals"][:]) + 1
    ends = np.unique([0, *ends, len(f["actions"])])  # the last one may lack its flag
    for k, (start, stop) in enumerate(pairwise(ends)):
        with new_replica("raw.zarr", f"hopper-{k:04d}", dt=8, dt_unit="ms") as replica:
            hdf5_to_raw(
                f,
                replica,
                {"qpos": "infos/qpos", "action": "actions"},
                rows=slice(start, stop),
                attributes={"qpos": {"fields": joints}},
            )
```

- **The step** is the simulator's time step times the steps between two rows. Neither file above states it as such.
- **If the file has a time array,** pass `time=` and `time_unit=`: the rows are then checked against it, one time per row, and absent ones become gaps. MuJoCo adds its step to a running sum, which after 100,000 steps of 2 ms is 2e-10 s off. That is accepted.
- **Series of different lengths** need a group each. Minari stores one more observation than actions, for example: import them as `states` and `steps`, both on the replica's clock.
- **Never written is not zero.** HDF5 reads parts of an array that nobody wrote, or whose source file is gone, as zeros. Chunks that were never begun are refused, and so are virtual and external arrays. Passing their fill value as `missing=` lets them in. For a virtual array this covers files that are gone, but not parts that nobody wrote in the files it joins: import those files one by one if that matters.
- **A run killed halfway** is caught only so far. In a contiguous array, h5py's default, and within a chunk, the space is set aside at once, and the rows that are missing cannot be told from zeros. If every array of an import ends in the fill value, a warning says so. Look at the last rows.
- **`missing=`** names the value that marks a gap, `np.nan` included. It is compared as the dtype of each array holds it. In an array that cannot hold it, such as integers for NaN, and in booleans, it marks nothing. If no array can hold it, it is refused.
- **Images** in `uint8` come in as they are, `(time, height, width, colour)` for example. Keep them in bytes when packing: `dtype` in section 3 of `SPECIFICATION.md`.
- **Keep the model.** The MJCF file, or the text that robomimic stores in `model_file`, belongs in `inputs`: `write_file(inputs, "model.xml")` or `write_bytes(inputs, "model.xml", text.encode())`.
- **Not covered:** arrays with time last, as MATLAB writes them. Transpose them first.

All 200 episodes of the robomimic file, compared by their states, and the first 300 of the D4RL file came back bit for bit. A single large array imports at 133 MiB/s from HDF5 and 132 from netCDF, against 146 for `write_array` alone.

## 5. The way out

None is needed. Every array in raw names its axes, and xarray opens any group:

```python
import zarr

from malleate.cf import raw_to_xarray

xr.open_zarr("raw.zarr", group="buoy/weather", consolidated=False, decode_cf=False)

weather = raw_to_xarray(zarr.open_group("raw.zarr", mode="r")["buoy"], "weather")
weather.to_netcdf("buoy.nc")
```

`raw_to_xarray` adds the one thing that raw does not store, the time axis. Everything xarray can write follows from there. Raw to xarray and back, directly or through netCDF, keeps every seal, except that a mask without a gap is not written again, and that gaps come back as NaN or 0, whatever number was stored behind them by hand. The view itself is not checked against the seals: run `malleate verify raw.zarr` first if that matters.

- **xarray stays, for reading.** Zarr alone is enough on the way out. On the way in, xarray supplies what CF needs: netCDF, calendar dates, packing. It is needed by `malleate.cf` only.
- **No LeRobot writer:** it would need tasks, statistics and video that raw does not hold.
- **No HDF5 writer:** there is no layout to aim at. `to_netcdf` writes HDF5 files, with the missing rules.

## 6. Where the inventory was set aside

| Inventory | Here | Why |
|---|---|---|
| Accept only `storage_format` Parquet | Accept it absent, or `lerobot` | LeRobot 0.7.1 calls its default storage `lerobot`, and usually leaves the field out |
| Plain HDF5 only through an adapter to xarray | Its own importer | Saved simulations lack a time axis, which xarray cannot do without |
| One CF station per replica if `cf_role` is present, else one file | What the `Dataset` holds | Selecting a station is one line of xarray, and stays visible |
| Adapters for CSV, TDMS, MDF, EDF and others | None written | Any `Dataset` with a time axis and units passes |
| `dimension_names` mandatory | Set by the writer; arrays without time must name their axes | A name forgotten in a group is caught when the replica is finished |

Its other constraints hold.
