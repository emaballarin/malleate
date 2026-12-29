# Sensor recordings and saved robot runs: LeRobot, xarray and HDF5

29/12/2026. How recordings enter the array-data formats of `README.md`. The importers were compared with what LeRobot 0.7.1 and xarray 2026.12.0 read from the same files, with a run of MuJoCo 4.2.0, and with public recordings (`checks/results/sensors.txt`, `lerobot_sample.txt`).

**In one line:** three ways in, and no exporter, because xarray opens a raw store as it is.

## 1. Which way in

| Source | Module | The file states | To add |
|---|---|---|---|
| LeRobot dataset | `episodes.py` | Episodes, features, nominal rate | Units, if known |
| netCDF, Zarr, or a `Dataset` built in memory from any other reader | `cf.py` | By the CF conventions: time, units, gaps, packing | The step, `dt` |
| HDF5 of no particular layout, such as a saved MuJoCo run | `hdf5.py` | Names and shapes | The clock, the episodes, units, the marker of a gap |

What the three share:

- **One clock per source.** Signals are brought onto a common clock before the files get here. Nothing is resampled. A time stamp may be off its step by 1% of a step, or by the rounding of its dtype; anything further is refused.
- **Absent rows become gaps** in xarray and HDF5 sources: NaN, with `VARIABLE_ok` false. A file with fewer than half of its rows is refused, because it has a wrong time stamp or is a log of events.
- **NaN needs a reason.** It is a gap where the format says so (xarray) or the caller does (`missing=` for HDF5). Anywhere else it stops the import, as a diverged run.
- **A replica is one episode, run or station,** opened by the caller as for every converter.

## 2. LeRobot

```fish
hf download lerobot/pusht --repo-type dataset --include "meta/*" --include "data/*" --local-dir pusht
```

```python
from episodes import lerobot_to_raw, read_lerobot
from rawstore import new_replica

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
| `names` of the channels | `fields`, if there is one name per channel |
| `fps`, `frame_index` | The clock |
| Task | `tasks`, an attribute of the replica; also a variable `task_index` if it changes within the episode |
| `timestamp`, `index`, `episode_index` | Checked or noted, not stored |
| Images, video, text | Left out, and listed in `skipped` |

- **Versions 2.0, 2.1 and 3.0,** in the standard storage. `lerobot/pusht`, which the hub offers in 2.1 and 3.0, gives the same seals from either.
- **Time is nominal.** LeRobot writes the frame number over the frame rate, so jitter of the recording cannot be seen. The replica says so: `dt_source` is `nominal`.
- **`next.reward` and its like** belong to the step that starts at their row.
- **Refused:** rows missing or out of order, time stamps off their frame, values that are not finite, and data files without a Parquet footer, which an unfinished recording leaves behind.
- **On a random sample** of 60 public datasets, 57 were imported whole: 4,897 episodes, 1,246,518 frames. The other three hold a different format under the LeRobot tag.
- **Many short episodes cost files,** not bytes. `lerobot/pusht` has 206 episodes in 1 file; in raw they are 2,473 files, and in a pack 413. Import runs at 35 episodes per second. For tens of thousands, import into memory and keep the pack only: pass `zarr.open_group(zarr.storage.MemoryStore(), mode="a")` in place of the path.
- **More than 65,530 replicas** in one `Windows` need a higher `vm.max_map_count`: Linux allows that many memory maps per process by default, and each replica is one.

## 3. xarray, and CF for weather data

```python
import xarray as xr

from cf import start_of, xarray_to_raw

buoy = xr.open_dataset("reference/buoy.nc", decode_cf=False)
buoy = buoy.squeeze(["latitude", "longitude"])
buoy.wind_dir.attrs |= {"range": [0, 360], "reduce": "circular"}
with new_replica("raw.zarr", "buoy", dt=600, dt_unit="s", t0=start_of(buoy)) as replica:
    xarray_to_raw(buoy, replica, group="weather")
```

- **Open with `decode_cf=False`.** Values then keep their recorded dtype, and the importer applies the CF rules itself. A decoded `Dataset` works too, but its integers have already become floats.
- **Select, rename and annotate in xarray first.** Everything in the `Dataset` that depends on time is imported. There is no second syntax for choosing.
- **One station per replica:** import `data.isel(station=i)` for each. Importing them together makes the station a channel, and a split by replica can then no longer separate stations.

| In the dataset | In raw |
|---|---|
| Dates, on the standard calendar | Steps. `t0` counts from 1970-01-01 UTC, noted in `t0_since`, whatever the file counts from |
| `_FillValue`, `missing_value`, NaN | NaN with `VARIABLE_ok` false; 0 for integers |
| `scale_factor`, `add_offset`, `_Unsigned` | Unpacked values, in the dtype xarray chooses; the packing is noted |
| Other attributes | Kept |
| Heights, stations, coordinates | Arrays without time, if they share an axis with a series; text and single values as attributes |
| Bounds of the time axis, text and dates that change in time, other time axes | Left out, and listed in `skipped`. Import another axis with `time=` |

- **Unpacking is cheap.** A reanalysis stored as `int16` takes 3,654 KiB in raw as unpacked FP64, against 3,143 KiB as integers: `PCodec` finds the scale again.
- **Refused:** repeated times, times off the steps, FP32 times too coarse for the step, months as a unit, calendars without leap days, ragged arrays that join several stations, values outside `valid_range`, and gap markers given as text.
- **Not caught:** a gap marker that the file does not declare, such as a bare -9999. Set `_FillValue` before importing.
- **Quality flags** come in as variables and are not applied. To use them, write a boolean `VARIABLE_good` and pack with `mask="good"`.
- **Averages:** `cell_methods` tells whether a value is already a mean over its interval. Such data suit the estimators for full blocks in section 4 of `README.md`, and not a prediction loss.

On a year of a NOAA buoy, 18 years of an EBAS station and two years of a reanalysis, all 6,391,726 values and gaps equal those that xarray decodes. The buoy lacks 97 of its 50,547 rows.

## 4. HDF5

HDF5 has no rule for time, units or episodes, so they are arguments. Two common layouts:

```python
from itertools import pairwise

import h5py
import numpy as np

from hdf5 import hdf5_to_raw

with h5py.File("lift.hdf5") as f:  # robomimic: a group per episode, 20 Hz
    for name, demo in f["data"].items():
        with new_replica("raw.zarr", name, dt=50, dt_unit="ms") as replica:
            hdf5_to_raw(demo, replica, {"state": "states", "action": "actions"})

joints = ["rootx", "rootz", "rooty", "thigh_joint", "leg_joint", "foot_joint"]
with h5py.File("hopper.hdf5") as f:  # D4RL: episodes joined, 4 steps of 2 ms per row
    ends = np.flatnonzero(f["timeouts"][:] | f["terminals"][:]) + 1
    for k, (start, stop) in enumerate(pairwise([0, *ends])):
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
- **If the file has a time array,** pass `time=` and `time_unit=`: the rows are then checked against it, and absent ones become gaps. MuJoCo adds its step to a running sum, which after 100,000 steps of 2 ms is 2e-10 s off. That is accepted.
- **Series of different lengths** need a group each. Minari stores one more observation than actions, for example: import them as `states` and `steps`, both on the replica's clock.
- **Never written is not zero.** HDF5 reads parts of an array that nobody wrote, or whose source file is gone, as zeros. A run killed halfway leaves such parts, and they are refused.
- **`missing=`** names the value that marks a gap, `np.nan` included.
- **Keep the model.** The MJCF file, or the text that robomimic stores in `model_file`, belongs in `inputs`: `write_file(inputs, "model.xml")` or `write_bytes(inputs, "model.xml", text.encode())`.
- **Not covered:** arrays with time last, as MATLAB writes them. Transpose them first.

All 200 episodes of the robomimic file and the first 300 of the D4RL file came back bit for bit. A single large array imports at 133 MiB/s from HDF5 and 132 from netCDF, against 146 for `write_array` alone.

## 5. The way out

None is needed. Every array in raw names its axes, and xarray opens any group:

```python
import zarr

from cf import raw_to_xarray

xr.open_zarr("raw.zarr", group="buoy/weather", consolidated=False, decode_cf=False)

weather = raw_to_xarray(zarr.open_group("raw.zarr", mode="r")["buoy"], "weather")
weather.to_netcdf("buoy.nc")
```

`raw_to_xarray` adds the one thing that raw does not store, the time axis. Everything xarray can write follows from there. Raw to xarray and back, directly or through netCDF, keeps every seal. The view itself is not checked against the seals: run `python rawstore.py raw.zarr` first if that matters.

- **xarray stays, for reading.** Zarr alone is enough on the way out. On the way in, xarray supplies what CF needs: netCDF, calendar dates, packing. It is needed by `cf.py` only.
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

Its other constraints hold, and each has a test.
