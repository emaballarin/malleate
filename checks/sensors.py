"""Import public recordings and compare them with what other readers return.

Needs a folder with these downloads, and prints sizes, speeds and disagreements:

    pusht-v3.0, pusht-v2.1  meta and data of lerobot/pusht on Hugging Face, by tag
    hopper.hdf5   hopper_medium-v2 of D4RL, rail.eecs.berkeley.edu/datasets/offline_rl
    lift.hdf5     robomimic/robomimic_datasets on Hugging Face, v1.5/lift/ph/low_dim_v15
    buoy.nc       dods.ndbc.noaa.gov/thredds/fileServer/data/stdmet/41001/41001h2023.nc
    air.nc        github.com/pydata/xarray-data, air_temperature.nc
    ebas.nc       any hourly file of thredds.nilu.no/thredds/catalog/ebas/catalog.html
"""

import os
import sys
import tempfile
import time
import warnings
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np
import xarray as xr
import zarr

sys.path.insert(0, os.fspath(Path(__file__).resolve().parents[1] / "src"))
from malleate.cf import raw_to_xarray, start_of, xarray_to_raw
from malleate.episodes import lerobot_to_raw, read_lerobot
from malleate.hdf5 import hdf5_to_raw
from malleate.rawstore import arrays, new_replica, write_array
from malleate.windowpack import Windows, build_pack

warnings.simplefilter("ignore")
source, work = Path(sys.argv[1]), Path(tempfile.mkdtemp())


def tree(path: Path) -> str:
    """Count the files below a folder, and their size."""
    files = [f for f in path.rglob("*") if f.is_file()]
    return f"{len(files)} files, {sum(f.stat().st_size for f in files) / 1024:.0f} KiB"


print("LeRobot, lerobot/pusht")
seals = {}
for version in ("v3.0", "v2.1"):
    root, raw = source / f"pusht-{version}", work / version
    data, start = read_lerobot(root), time.perf_counter()
    for episode in data.episodes:
        name = f"{episode:06d}"
        with new_replica(raw, name, dt=data.dt, dt_unit="s") as replica:
            lerobot_to_raw(data, episode, replica)
    speed = len(data.episodes) / (time.perf_counter() - start)
    store = zarr.open_group(raw, mode="r")
    seals[version] = {a.path: a.attrs["sha256"] for a in arrays(store)}
    print(f"  {version}: {tree(root / 'data')}; {speed:.0f} episodes/s into {tree(raw)}")
print(f"  same seals from both: {seals['v3.0'] == seals['v2.1']}, {len(seals['v2.1'])}")
pack = build_pack(raw, work / "packs", ["frames/observation.state", "frames/action"])
windows = Windows(pack, sorted(store.group_keys()), n=3, lag=1)
opened = len(list(Path("/proc/self/fd").iterdir()))
print(f"  pack: {tree(work / 'packs')}; {len(windows)} triplets, {opened} open files")

print("HDF5, D4RL hopper-medium-v2")
with h5py.File(source / "hopper.hdf5") as f:
    ends = np.flatnonzero(f["timeouts"][:] | f["terminals"][:]) + 1
    names = {"qpos": "infos/qpos", "qvel": "infos/qvel", "action": "actions"}
    start = time.perf_counter()
    for k, (lo, hi) in enumerate(pairwise([0, *ends[:300]])):
        with new_replica(work / "hopper", f"{k:04d}", dt=8, dt_unit="ms") as replica:
            hdf5_to_raw(f, replica, names, rows=slice(lo, hi))
        for name, path in names.items():
            assert (replica[f"signals/{name}"][:] == f[path][lo:hi]).all()
    speed = 300 / (time.perf_counter() - start)
print(f"  {len(ends)} episodes in 3 arrays of 1000000 rows; {speed:.0f} episodes/s imported and compared")

with h5py.File(source / "lift.hdf5") as f:
    rows = 0
    for name, demo in f["data"].items():
        with new_replica(work / "lift", name, dt=50, dt_unit="ms") as replica:
            hdf5_to_raw(demo, replica, {"state": "states", "action": "actions"})
        assert (replica["signals/state"][:] == demo["states"][:]).all()
        rows += len(demo["states"])
count = len(list(zarr.open_group(work / "lift")))
print(f"  robomimic lift: {count} episodes, {rows} rows, compared")

print("CF, against xarray's own decoding")
for name, dt in (("buoy", 600), ("ebas", 3600), ("air", 21600)):
    data = xr.open_dataset(source / f"{name}.nc", decode_cf=False)
    clock = {"dt": dt, "dt_unit": "s", "t0": start_of(data)}
    with new_replica(work / "cf", name, **clock) as replica:
        group = xarray_to_raw(data, replica)
    truth = xr.open_dataset(source / f"{name}.nc")
    view = xr.decode_cf(raw_to_xarray(replica, "signals"))
    at = np.searchsorted(view.time.values, truth.time.values)
    count = wrong = gaps = 0
    for key, x in truth.data_vars.items():
        if "time" in x.dims and key in view:
            x, y = x.transpose("time", ...).values, view[key].values[at]
            ok = view[f"{key}_ok"].values[at] if f"{key}_ok" in view else x == x
            wrong += int((ok != ~np.isnan(x)).sum() + (x[ok] != y[ok]).sum())
            count, gaps = count + x.size, gaps + int((~ok).sum())
    absent = group.attrs.get("absent_rows", 0)
    print(
        f"  {name}: {count} values, {wrong} differ; {gaps / count:.1%} missing, "
        f"{absent} of {view.sizes['time']} rows absent; "
        f"{(source / f'{name}.nc').stat().st_size / 1024:.0f} KiB into "
        f"{tree(work / 'cf' / name)}"
    )
counts = xr.open_dataset(source / "air.nc", decode_cf=False).air.values
with new_replica(work / "cf", "counts", dt=1, dt_unit="s") as replica:
    write_array(replica, "air", counts.astype("i2"))
for label, path in (("as packed int16", "counts/air"), ("unpacked", "air/signals/air")):
    print(f"  air, {label}: {tree(work / 'cf' / path)}")

print("Speed, one FP32 array of 512 MiB, a random walk of 64 channels")
walk = np.cumsum(np.random.default_rng(1).normal(size=(2**21, 64)), 0).astype("f4")
steps = np.arange(len(walk))
with h5py.File(work / "walk.h5", "w") as f:
    f["x"] = walk
xr.Dataset({"x": (("time", "c"), walk)}, {"time": ("time", steps, {"units": "s"})}).to_netcdf(work / "walk.nc")
for label in ("write_array", "hdf5_to_raw", "xarray_to_raw"):
    start = time.perf_counter()
    with new_replica(work / "walk", label, dt=1, dt_unit="s") as replica:
        if label == "write_array":
            write_array(replica, "x", walk)
        elif label == "hdf5_to_raw":
            with h5py.File(work / "walk.h5") as f:
                hdf5_to_raw(f, replica, {"x": "x"})
        else:
            xarray_to_raw(xr.open_dataset(work / "walk.nc", decode_cf=False), replica)
    print(f"  {label}: {512 / (time.perf_counter() - start):.0f} MiB/s")
