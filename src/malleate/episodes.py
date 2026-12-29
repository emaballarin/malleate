"""Convert LeRobot datasets to raw stores, one replica per episode.

Reads versions 2.0, 2.1 and 3.0 as the hub stores them: `meta/`, and Parquet files in
`data/`. Time is nominal in this format: the writer stores the frame number over the
frame rate, so jitter of the recording cannot be seen. Units are not recorded either.
Images, video and text are left out, and listed in `skipped`. There is no way back: a
LeRobot dataset needs tasks, statistics and video that raw does not hold.
"""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
from itertools import repeat
from math import prod
from pathlib import Path

import numpy as np
import polars as pl
import zarr

from .rawstore import place_on_clock
from .rawstore import rounding_of
from .rawstore import STRAY
from .rawstore import write_series

BOOKKEEPING = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
TOLERANCE = 1e-4  # s, how far LeRobot itself lets a time stamp be off


@dataclass(frozen=True)
class Episode:
    """One recording: how many frames it has, and the file that holds them."""

    length: int
    path: Path


@dataclass(frozen=True)
class LeRobot:
    """The metadata of a dataset: `info.json`, its episodes, and its tasks as text."""

    info: dict
    episodes: dict[int, Episode]
    tasks: dict[int, str]

    @property
    def dt(self) -> float:
        """Return the nominal time step, in s."""
        return 1 / self.info["fps"]


def read_parquet(path: Path, columns: Sequence[str] | None = None) -> pl.DataFrame:
    """Read a Parquet file, and say so if the recording was cut short."""
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - 4))
        if f.read() != b"PAR1":
            raise ValueError(f"{path} has no Parquet footer: it was never finalised")
    return pl.read_parquet(path, columns=columns)


@lru_cache(maxsize=1)
def read_frames(path: Path, columns: tuple[str, ...], state: tuple[int, int]) -> pl.DataFrame:
    """Read a data file, and keep it for the next episode, which is often there too.

    `state` is its date and size, so that a file written anew is read anew.
    """
    return read_parquet(path, columns)


def read_lerobot(root: str | Path) -> LeRobot:
    """Read the metadata of a dataset, downloaded with its `meta` and `data` folders."""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    version, storage = info["codebase_version"], info.get("storage_format")
    if version not in ("v2.0", "v2.1", "v3.0") or storage not in (None, "lerobot"):
        raise ValueError(f"{root}: cannot read version {version}, storage {storage}")
    if info.get("total_episodes") == 0:
        return LeRobot(info, {}, {})
    if version == "v3.0":
        files = sorted((root / "meta/episodes").glob("*/*.parquet"))
        columns = ["episode_index", "length", "data/chunk_index", "data/file_index"]
        rows = [r for f in files for r in read_parquet(f, columns).iter_rows()]
        where = [{"chunk_index": c, "file_index": f} for _, _, c, f in rows]
        table = read_parquet(root / "meta/tasks.parquet")
        (text,) = set(table.columns) - {"task_index"}
        tasks = dict(table.select("task_index", text).iter_rows())
    else:
        lines = [[json.loads(line) for line in (root / f"meta/{f}.jsonl").open()] for f in ("episodes", "tasks")]
        rows = [(e["episode_index"], e["length"]) for e in lines[0]]
        size = info["chunks_size"]
        where = [{"episode_chunk": e // size, "episode_index": e} for e, _ in rows]
        tasks = {t["task_index"]: t["task"] for t in lines[1]}
    if twice := sorted({e for e, n in Counter(e for e, *_ in rows).items() if n > 1}):
        raise ValueError(f"{root}: episodes listed twice: {twice}")
    for key, count in (("total_episodes", len(rows)), ("total_frames", sum(r[1] for r in rows))):
        if info.get(key, count) != count:
            raise ValueError(f"{root}: info.json gives {key} {info[key]}, and the episodes in meta make {count}")
    episodes = {
        row[0]: Episode(row[1], root / info["data_path"].format(**place))
        for row, place in zip(rows, where, strict=True)
    }
    return LeRobot(info, episodes, tasks)


def is_signal(feature: dict) -> bool:
    """Tell numbers from images, video and text."""
    try:
        return np.dtype(feature["dtype"]).kind in "fiub"
    except TypeError:
        return False


def names_of(feature: dict) -> dict[str, list[str]]:
    """Return the channel names as `fields`, if there is one for each channel."""
    names = feature.get("names")
    if isinstance(names, dict) and all(isinstance(place, int) for place in names.values()):
        names = sorted(names, key=names.get)  # {"x": 0, "y": 1}
    elif isinstance(names, dict) and len(names) == 1:
        (names,) = names.values()
    if not isinstance(names, list) or len(names) != prod(feature["shape"]):
        return {}
    return {"fields": [str(name) for name in names]}


def to_array(column: pl.Series, shape: Sequence[int]) -> np.ndarray:
    """Return a column of numbers, or of nested lists, as (time, *shape)."""
    rows, shape = len(column), () if list(shape) == [1] else tuple(shape)
    if isinstance(column.dtype, pl.BaseExtension):  # how `datasets` marks matrices
        column = column.ext.storage()
    sizes = chain(shape, repeat(1))  # one level of lists per axis, all of one length, and lists of one number
    while column.dtype.is_nested():
        size = next(sizes)
        lengths = column.arr.len() if isinstance(column.dtype, pl.Array) else column.list.len()
        if column.null_count() or (lengths != size).any():
            raise ValueError(f"{column.name}: nulls, or rows that are not of shape {shape}")
        column = column.explode()
    if column.null_count() or len(column) != rows * prod(shape):
        raise ValueError(f"{column.name}: nulls, or rows that are not of shape {shape}")
    return column.to_numpy().reshape(rows, *shape)


def lerobot_to_raw(dataset: LeRobot, episode: int, replica: zarr.Group, *, group: str = "frames") -> zarr.Group:
    """Add one episode to an open replica, whose step must be `dataset.dt` seconds."""
    features, found = dataset.info["features"], dataset.episodes[episode]
    signals = [k for k, v in features.items() if k not in BOOKKEEPING and is_signal(v)]
    state = found.path.stat()
    table = read_frames(found.path, (*sorted(BOOKKEEPING), *signals), (state.st_mtime_ns, state.st_size))
    table = table.filter(pl.col("episode_index") == episode)
    frame, fps = table["frame_index"].to_numpy(), dataset.info["fps"]
    if len(frame) != found.length or (frame != np.arange(len(frame))).any():
        raise ValueError(
            f"{found.path}: episode {episode} should have frames 0 to "
            f"{found.length - 1} in order, and has {len(frame)} rows"
        )
    clock = place_on_clock(replica, frame / fps, "s", 0.0)
    stamps = table["timestamp"].to_numpy()
    allowed = min(TOLERANCE, STRAY / fps) + rounding_of(stamps)
    if (off := np.abs(stamps - frame / fps).max()) > allowed:
        raise ValueError(
            f"{found.path}: time stamps of episode {episode} are up to {off:g} s off their frame at {fps} fps"
        )
    skipped = [k for k in features if k not in BOOKKEEPING and k not in signals]
    out = replica.create_group(group, attributes=clock | {"skipped": skipped})
    task = table["task_index"].to_numpy()
    if (task != task[0]).any():
        features, signals = (
            features | {"task_index": {"shape": [1]}},
            [
                *signals,
                "task_index",
            ],
        )
    for name in signals:
        x = to_array(table[name], features[name]["shape"])
        write_series(
            out,
            name,
            lambda lo, hi, x=x: (x[lo:hi], None),
            frame,
            names_of(features[name]),
        )
    replica.update_attributes({
        "source_format": f"LeRobot {dataset.info['codebase_version']}",
        "episode_index": episode,
        "first_index": int(table["index"][0]),
        "dt_source": "nominal",
        "robot_type": dataset.info.get("robot_type"),
        "tasks": {str(i): dataset.tasks[i] for i in np.unique(task).tolist()},
    })
    return out
