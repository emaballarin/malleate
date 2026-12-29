"""Import a random sample of the LeRobot datasets on the hub, and count what happens.

Needs the network and `huggingface_hub`. Downloads metadata and Parquet files only.
"""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from zarr.storage import MemoryStore

sys.path.insert(0, os.fspath(Path(__file__).resolve().parents[1]))
from episodes import lerobot_to_raw, read_lerobot
from rawstore import arrays, new_replica

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--count", type=int, default=60)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--frames", type=int, default=200_000, help="skip larger ones")
args = parser.parse_args()

names = sorted(d.id for d in HfApi().list_datasets(filter="LeRobot"))
order = np.random.default_rng(args.seed).permutation(len(names))
outcomes, versions, episodes, frames, tried = Counter(), Counter(), 0, 0, 0
for name in (names[i] for i in order):
    if tried == args.count:
        break
    try:
        info = json.loads(
            Path(
                hf_hub_download(name, "meta/info.json", repo_type="dataset")
            ).read_text()
        )
    except Exception as error:  # noqa: BLE001 - gated, deleted or not this layout
        outcomes[f"not tried: {type(error).__name__}"] += 1
        continue
    if not 0 < info.get("total_frames", 0) <= args.frames:
        outcomes["not tried: empty or larger than the limit"] += 1
        continue
    tried += 1
    try:
        with tempfile.TemporaryDirectory() as folder:
            snapshot_download(
                name,
                repo_type="dataset",
                allow_patterns=["meta/**", "data/**"],
                local_dir=folder,
            )
            data = read_lerobot(folder)
            for episode in data.episodes:
                with new_replica(MemoryStore(), "r", dt=data.dt, dt_unit="s") as r:
                    group = lerobot_to_raw(data, episode, r)
                frames += arrays(group)[0].shape[0]
                episodes += 1
        outcomes["imported whole"] += 1
        versions[info["codebase_version"]] += 1
    except Exception as error:  # noqa: BLE001 - the point is to see them all
        text = str(error).replace(folder, "").splitlines()[0]
        outcomes[f"refused: {type(error).__name__}: {text[:110]}"] += 1
    print(tried, name, file=sys.stderr, flush=True)
print(f"{len(names)} tagged datasets, seed {args.seed}, {tried} tried")
print(f"{episodes} episodes, {frames} frames; {dict(versions)}")
for outcome, count in outcomes.most_common():
    print(f"  {count:4d}  {outcome}")
