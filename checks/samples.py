"""Count requests and bytes needed to fetch 256 random samples from image-like data."""

import shutil
import tempfile
import warnings
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import zarr
from zarr.storage import LocalStore

warnings.simplefilter("ignore")
rng = np.random.default_rng(np.random.SeedSequence(20261228))
N, SAMPLE = 4096, (3, 32, 32)
low = rng.normal(size=(N, 3, 4, 4))
noise = np.round(rng.normal(size=(N, *SAMPLE)) * 0.05, 2)
x = (low.repeat(8, 2).repeat(8, 3) + noise).astype("f4")
index = np.sort(rng.choice(N, 256, replace=False))
tmp = Path(tempfile.mkdtemp())


class Counted(LocalStore):
    """A local store that counts reads after zarr has merged byte ranges."""

    calls = read = 0

    async def get(self, key, prototype=None, byte_range=None):
        value = await super().get(key, prototype, byte_range)
        Counted.calls += 1
        Counted.read += 0 if value is None else len(value)
        return value


print(f"{N} x {SAMPLE} FP32; payload {x[index].nbytes / 2**20:.2f} MiB")
for name, chunk, shard, gap in (
    ("512-sample chunks", 512, None, None),
    ("1-sample chunks", 1, None, None),
    ("1-sample chunks, 1024-sample shards", 1, 1024, None),
    ("same, 4 KiB merge gap", 1, 1024, 4096),
):
    path = tmp / name
    z = zarr.create_array(
        path,
        shape=x.shape,
        dtype="f4",
        chunks=(chunk, *SAMPLE),
        shards=shard and (shard, *SAMPLE),
    )
    z[:] = x
    files = [f for f in path.rglob("*") if f.is_file() and f.name != "zarr.json"]
    size = sum(f.stat().st_size for f in files) / 2**20
    options = {} if gap is None else {"array.sharding_coalesce_max_gap_bytes": gap}
    with zarr.config.set(options):
        a = zarr.open_array(Counted(path, read_only=True), mode="r")
        Counted.calls = Counted.read = 0
        assert np.array_equal(a.oindex[index], x[index])
    print(
        f"  Zarr, {name:36s} {len(files):4d} files {size:5.1f} MiB, "
        f"{Counted.calls:3d} reads {Counted.read / 2**20:6.2f} MiB"
    )

column = pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), x[0].size)
data = lance.write_dataset(pa.table({"x": column}), tmp / "x.lance")
size = sum(f.stat().st_size for f in (tmp / "x.lance").rglob("*") if f.is_file())
data = lance.dataset(tmp / "x.lance")
data.io_stats_incremental()
got = data.take(index.tolist())["x"].combine_chunks().flatten().to_numpy()
assert np.array_equal(got.reshape(-1, *SAMPLE), x[index])
stats = data.io_stats_incremental()
print(
    f"  Lance {'':46s} {size / 2**20:5.1f} MiB, "
    f"{stats.read_iops:3d} reads {stats.read_bytes / 2**20:6.2f} MiB"
)
shutil.rmtree(tmp)
