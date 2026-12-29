"""Measure what the seals cost: write, pack with and without them, and verify."""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from malleate import rawstore
from malleate.windowpack import build_pack, verify_pack

rng = np.random.default_rng(np.random.SeedSequence(20261229))
x = np.cumsum(rng.normal(size=(300_000, 300)) * 0.01, 0).astype("f4")
x = np.round(x.reshape(-1, 100, 3), 3)
tmp, mib = Path(tempfile.mkdtemp()), x.nbytes / 2**20


def timed(label, action):
    start = time.perf_counter()
    result = action()
    print(f"  {label:32s} {mib / (time.perf_counter() - start):6.0f} MiB/s")
    return result


print(f"{mib:.0f} MiB of FP32 random walks rounded to 0.001, 2 cores, files cached")
with rawstore.new_replica(tmp / "raw", "a", dt=1, dt_unit="ps") as replica:
    group = replica.create_group("g")
    timed("write_array", lambda: rawstore.write_array(group, "x", x))
root, update = zarr.open_group(tmp / "raw", mode="r"), rawstore.Digest.update
timed("read back with Zarr only", lambda: root["a/g/x"][:])
timed("verify", lambda: rawstore.verify(root))
pack = timed("build_pack", lambda: build_pack(tmp / "raw", tmp / "one", ["g/x"]))
timed("verify_pack", lambda: verify_pack(pack))
rawstore.Digest.update = lambda self, block: None
rawstore.Digest.hexdigest = lambda self: rawstore.seal_of(root["a/g/x"])
timed("build_pack, seals not checked", lambda: build_pack(root, tmp / "two", ["g/x"]))
shutil.rmtree(tmp)
