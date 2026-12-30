"""Time random batches from a pack: evicted from memory, with prefetch, and cached."""

import gc
import os
import time
from pathlib import Path

import numpy as np

from .windowpack import read_spec
from .windowpack import replica_path
from .windowpack import Windows


def evict(pack: Path, replicas: list[str]) -> None:
    """Drop the pack's files from the page cache; none of them may be mapped."""
    gc.collect()
    os.sync()
    for replica in replicas:
        with open(replica_path(pack, replica), "rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def disk_bytes() -> int:
    """Return the bytes this process has read from storage so far."""
    lines = Path("/proc/self/io").read_text(encoding="utf-8").splitlines()
    return int(dict(line.split(": ") for line in lines)["read_bytes"])


def time_pack(pack: Path, seed: int, *, n: int, lag: int, batch: int, batches: int, repeats: int) -> None:
    """Print the time per batch in every cache state, `repeats` times over."""
    seeds = np.random.SeedSequence(seed).spawn(4 * repeats)
    for _ in range(repeats):
        for cold in (True, False):
            for prefetch in (False, True):
                rng = np.random.default_rng(seeds.pop())
                measure(pack, rng, (batches, batch), n=n, lag=lag, cold=cold, prefetch=prefetch)


def measure(
    pack: Path, rng: np.random.Generator, size: tuple[int, int], *, n: int, lag: int, cold: bool, prefetch: bool
) -> None:
    """Print time and storage traffic per batch for one cache state."""
    replicas = sorted(read_spec(pack)["replicas"])
    if cold:
        evict(pack, replicas)
    windows = Windows(pack, replicas, n, lag, prefetch=prefetch)
    if not cold:
        for tensors in windows.maps:
            for tensor in tensors.values():
                tensor.sum()
    index = rng.integers(len(windows), size=size)
    before, start = disk_bytes(), time.perf_counter()
    payload = sum(x.nbytes for i in index for x in windows[i].x.values())
    seconds, read = time.perf_counter() - start, disk_bytes() - before
    state = ("evicted" if cold else "cached") + (", prefetch" if prefetch else "")
    print(
        f"{state:18s} {seconds / len(index) * 1e3:8.2f} ms/batch, "
        f"storage {read / len(index) / 2**20:7.2f} MiB/batch, "
        f"payload {payload / len(index) / 2**20:.2f} MiB/batch"
    )
    held = sum(replica_path(pack, replica).stat().st_size for replica in replicas)
    if cold and read < min(payload, held):  # a small pack is read once, and delivered many times
        print("  less was read than delivered: the eviction failed, or the file system compresses")
