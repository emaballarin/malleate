"""Time random batches from a pack: evicted from memory, with prefetch, and cached."""

import argparse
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


def measure(args: argparse.Namespace, seed, *, cold: bool, prefetch: bool) -> None:
    """Print time and storage traffic per batch for one cache state."""
    replicas = sorted(read_spec(args.pack)["replicas"])
    if cold:
        evict(args.pack, replicas)
    windows = Windows(args.pack, replicas, args.n, args.lag, prefetch=prefetch)
    if not cold:
        for tensors in windows.maps:
            for tensor in tensors.values():
                tensor.sum()
    rng = np.random.default_rng(seed)
    index = rng.integers(len(windows), size=(args.batches, args.batch))
    before, start = disk_bytes(), time.perf_counter()
    size = sum(x.nbytes for i in index for x in windows[i].x.values())
    seconds, read = time.perf_counter() - start, disk_bytes() - before
    state = ("evicted" if cold else "cached") + (", prefetch" if prefetch else "")
    print(
        f"{state:18s} {seconds / args.batches * 1e3:8.2f} ms/batch, "
        f"storage {read / args.batches / 2**20:7.2f} MiB/batch, "
        f"payload {size / args.batches / 2**20:.2f} MiB/batch"
    )
    if cold and read < size:
        print("  INVALID: less was read than delivered, so the eviction failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--lag", type=int, default=100)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    seeds = np.random.SeedSequence(args.seed).spawn(4 * args.repeats)
    for _ in range(args.repeats):
        for cold in (True, False):
            for prefetch in (False, True):
                measure(args, seeds.pop(), cold=cold, prefetch=prefetch)
