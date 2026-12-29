"""Damage files of each format and count the reads that come back silently wrong."""

import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import icechunk
import lance
import numpy as np
import pyarrow as pa
import zarr
from safetensors.numpy import load_file
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from malleate.rawstore import new_replica, recipe, verify, write_array
from malleate.windowpack import build_pack

warnings.simplefilter("ignore")
rng = np.random.default_rng(np.random.SeedSequence(20261228))
x = np.cumsum(rng.normal(size=(512, 100, 3)), 0).astype("f4")
tmp = Path(tempfile.mkdtemp())
RECIPE = {"chunks": (64, 100, 3), "shards": (256, 100, 3), **recipe(x.dtype)}


def write_zarr(path, **options):
    z = zarr.create_array(path, shape=x.shape, dtype="f4", **options)
    z[:] = x


def write_icechunk(path):
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    z = zarr.create_array(session.store, name="x", shape=x.shape, dtype="f4", chunks=(256, 100, 3))
    z[:] = x
    session.commit("x")


def read_icechunk(path):
    repo = icechunk.Repository.open(icechunk.local_filesystem_storage(str(path)))
    store = repo.readonly_session("main").store
    return zarr.open_array(store, path="x", mode="r")[:]


def write_lance(path):
    column = pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), 300)
    lance.write_dataset(pa.table({"x": column}), path)


def read_lance(path):
    column = lance.dataset(path).to_table()["x"].combine_chunks()
    return column.flatten().to_numpy().reshape(x.shape)


def read_zarr(path):
    return zarr.open_array(path, mode="r")[:]


FORMATS = {
    "safetensors": (
        lambda p: save_file({"x": x}, p),
        lambda p: load_file(p)["x"],
        None,
    ),
    "npy": (lambda p: np.save(p, x), np.load, None),
    "npz": (lambda p: np.savez(p, x=x), lambda p: np.load(p)["x"], None),
    "Zarr, defaults": (
        lambda p: write_zarr(p, chunks=(256, 100, 3)),
        read_zarr,
        "c/0/0/0",
    ),
    "Zarr, recipe": (lambda p: write_zarr(p, **RECIPE), read_zarr, "c/0/0/0"),
    "Icechunk, defaults": (write_icechunk, read_icechunk, "chunks/*"),
    "Lance, defaults": (write_lance, read_lance, "data/*.lance"),
}

print("one random bit flipped between 10% and 90% of a data file, 200 trials")
for name, (write, read, inside) in FORMATS.items():
    path = tmp / {"npy": "x.npy", "npz": "x.npz"}.get(name, name)
    write(path)
    assert np.array_equal(read(path), x)
    file = next(path.glob(inside)) if inside else path
    clean, wrong, raised = file.read_bytes(), 0, 0
    for _ in range(200):
        data = bytearray(clean)
        data[rng.integers(len(data) // 10, len(data) * 9 // 10)] ^= 1 << rng.integers(8)
        file.write_bytes(data)
        try:
            wrong += not np.array_equal(read(path), x)
        except BaseException:
            raised += 1
    file.write_bytes(clean)
    print(f"  {name:20s} silently wrong {wrong:3d}, raised {raised:3d}")

print("one data object deleted")
for name in ("Zarr, defaults", "Zarr, recipe", "Icechunk, defaults"):
    _, read, inside = FORMATS[name]
    next((tmp / name).glob(inside)).unlink()
    try:
        y = read(tmp / name)
        lost = y[~np.equal(y, x).all((1, 2))]
        print(f"  {name:20s} no error: {len(lost)} steps read as {np.unique(lost)}")
    except Exception as error:
        print(f"  {name:20s} {type(error).__name__}")
with zarr.config.set({"array.read_missing_chunks": False}):
    try:
        read_zarr(tmp / "Zarr, recipe")
    except Exception as error:
        print(f"  {'recipe, strict read':20s} {type(error).__name__}")

print("a replica written with new_replica: one bit flipped in each array, 200 trials")
ok = rng.random((512, 100)) > 0.1
with new_replica(tmp / "raw", "r", dt=1, dt_unit="ps") as replica:
    group = replica.create_group("g")
    write_array(group, "x", x)
    write_array(group, "x_drop10", ok)
    write_array(group, "box", np.tile(np.eye(3, dtype="f4") * 8, (512, 1, 1)))
    write_array(group, "charges", np.zeros(100))
root = zarr.open_group(tmp / "raw", mode="r")
for name in ("x", "x_drop10", "box", "charges"):
    folder = tmp / "raw/r/g" / name / "c"
    (file,) = (f for f in folder.rglob("*") if f.is_file())
    clean, truth, wrong, missed = file.read_bytes(), root[f"r/g/{name}"][:], 0, 0
    for _ in range(200):
        data = bytearray(clean)
        data[rng.integers(len(data) // 10, len(data) * 9 // 10)] ^= 1 << rng.integers(8)
        file.write_bytes(data)
        missed += not verify(root[f"r/g/{name}"])
        try:
            wrong += not np.array_equal(root[f"r/g/{name}"][:], truth)
        except Exception:
            pass
    file.unlink()
    lost = verify(root[f"r/g/{name}"])
    print(
        f"  {name:9s} silently wrong {wrong:3d}, missed by verify {missed:3d}, "
        f"lost file: {next(iter(lost.values()), 'missed').split(':')[0]}"
    )
    file.write_bytes(clean)

print("the gap mask's file deleted, then packed with default settings")
next((tmp / "raw/r/g/x_drop10/c").rglob("0")).rename(tmp / "gone")
try:
    build_pack(tmp / "raw", tmp / "packs", ["g/x"], mask="drop10")
    print("  no error")
except Exception as error:
    print(f"  refused ({type(error).__name__})")
shutil.rmtree(tmp)
