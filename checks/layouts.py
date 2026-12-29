"""Time batches of lagged triplets from each layout, then from packs with gaps."""

import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import zarr
from scipy.signal import lfilter
from zarr.codecs import BloscCodec
from zarr.storage import LocalStore

sys.path.insert(0, str(Path(__file__).parents[1]))
from rawstore import new_replica, write_array  # noqa: E402
from windowpack import Windows, build_pack, map_tensors, replica_path  # noqa: E402

warnings.simplefilter("ignore")
rng = np.random.default_rng(np.random.SeedSequence(7))
R, T, A, N, BATCH = 6, 102_400, 100, 3, 256
tmp = Path(tempfile.mkdtemp())


class Counted(LocalStore):
    """A local store that counts the bytes it reads."""

    read = 0

    async def get(self, key, prototype=None, byte_range=None):
        value = await super().get(key, prototype, byte_range)
        Counted.read += 0 if value is None else len(value)
        return value


codec = BloscCodec(cname="zstd", clevel=3, shuffle="shuffle")
for r in range(R):
    noise = rng.normal(size=(T, A * 3)).astype("f4")
    x = lfilter([0.05], [1, -0.999], noise, axis=0).astype("f4").reshape(T, A, 3)
    for chunk in (1024, 32):
        z = zarr.create_array(
            tmp / f"zarr{chunk}/r{r}",
            shape=x.shape,
            dtype="f4",
            chunks=(chunk, A, 3),
            shards=(8192, A, 3),
            compressors=codec,
        )
        z[:] = x
    column = pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), A * 3)
    lance.write_dataset(pa.table({"x": column}), tmp / f"lance/r{r}.lance")
    with new_replica(tmp / "raw", f"r{r}", dt=1, dt_unit="ps") as replica:
        group = replica.create_group("md")
        write_array(group, "pos", x)
        write_array(group, "pos_mcar1", rng.random((T, A)) > 0.01)
del x, noise
clean = build_pack(tmp / "raw", tmp / "packs", ["md/pos"])
gaps = build_pack(tmp / "raw", tmp / "packs", ["md/pos"], mask="mcar1")

arrays = {
    f"Zarr, {c}-step chunks": [
        zarr.open_array(Counted(tmp / f"zarr{c}/r{r}", read_only=True), mode="r")
        for r in range(R)
    ]
    for c in (1024, 32)
}
arrays["Zarr, raw store recipe"] = [
    zarr.open_group(Counted(tmp / "raw", read_only=True), mode="r")[f"r{r}/md/pos"]
    for r in range(R)
]
tables = [lance.dataset(tmp / f"lance/r{r}.lance") for r in range(R)]
maps = [map_tensors(replica_path(clean, f"r{r}"))["md/pos"] for r in range(R)]
for m in maps:
    m.sum()


def take(r, steps):
    column = tables[r].take(steps.tolist())["x"].combine_chunks()
    return column.flatten().to_numpy().reshape(-1, A, 3)


readers = {name: (lambda r, s, a=a: a[r].oindex[s], 4) for name, a in arrays.items()}
readers["Lance, one row per step"] = (take, 40)
readers["Memory-mapped safetensors"] = (lambda r, s: maps[r][s], 400)


def gather(read, replica, start, lag):
    steps = start[:, None] + lag * np.arange(N)
    out = np.empty((BATCH, N, A, 3), "f4")
    for r in np.unique(replica):
        rows = replica == r
        unique, inverse = np.unique(steps[rows], return_inverse=True)
        out[rows] = read(r, unique)[inverse.reshape(-1, N)]
    return out


print(
    f"{BATCH} random triplets, {R} replicas x {T} steps x {A} atoms x 3, FP32, cached"
)
print(f"payload {BATCH * N * A * 12 / 2**20:.2f} MiB per batch")
for name, (read, batches) in readers.items():
    for lag in (1, 100):
        g = np.random.default_rng(np.random.SeedSequence(11))
        plan = [
            (g.integers(R, size=BATCH), g.integers(T - (N - 1) * lag, size=BATCH))
            for _ in range(batches + 1)
        ]
        gather(read, *plan[0], lag)
        Counted.read = 0
        for t in tables:
            t.io_stats_incremental()
        start = time.perf_counter()
        for replica, first in plan[1:]:
            out = gather(read, replica, first, lag)
        ms = (time.perf_counter() - start) / batches * 1e3
        wanted = [maps[r][s + lag * np.arange(N)] for r, s in zip(replica, first)]
        assert np.array_equal(out, np.stack(wanted))
        size = Counted.read + sum(t.io_stats_incremental().read_bytes for t in tables)
        if name.startswith("Memory"):
            row = A * 12
            at = (first[:, None] + lag * np.arange(N)) * row
            ends = zip(replica.repeat(N), at.ravel())
            pages = {
                (r, p)
                for r, a in ends
                for p in range(a // 4096, (a + row - 1) // 4096 + 1)
            }
            size = len(pages) * 4096 * batches
        mib = size / batches / 2**20
        what = "in 4 KiB pages touched" if name.startswith("Memory") else "read"
        print(f"  {name:26s} lag {lag:3d}: {ms:7.2f} ms, {mib:7.2f} MiB {what}")

print("sizes on disk")
raw = [f"raw/r{r}/md/pos" for r in range(R)]
for name, places in (
    ("zarr1024", ["zarr1024"]),
    ("zarr32", ["zarr32"]),
    ("raw store", raw),
    ("lance", ["lance"]),
    ("clean pack", [replica_path(clean, f"r{r}") for r in range(R)]),
):
    files = [f for p in places for f in ((tmp / p).rglob("*"), [tmp / p])]
    size = sum(f.stat().st_size for group in files for f in group if f.is_file())
    print(f"  {name:10s} {size / 2**20:6.0f} MiB")

print("windows at lag 100")
replicas = [f"r{r}" for r in range(R)]
for name, pack, need in (
    ("clean", clean, 1.0),
    ("1% missing, complete windows only", gaps, 1.0),
    ("1% missing, all windows and mask", gaps, 0.0),
):
    w = Windows(pack, replicas, N, 100, min_present=need)
    plan = [rng.integers(len(w), size=BATCH) for _ in range(400)]
    w[plan[0]]
    start = time.perf_counter()
    for index in plan:
        w[index]
    ms = (time.perf_counter() - start) / len(plan) * 1e3
    index_bytes = sum(t.nbytes for t in w.tables if t is not None)
    kept = len(w) / (R * (T - 200))
    print(
        f"  {name:34s} {kept:6.1%} kept, {index_bytes / 1e6:5.2f} MB index, {ms:.2f} ms"
    )
shutil.rmtree(tmp)
