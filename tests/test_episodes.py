"""Check LeRobot datasets on a sample that LeRobot itself wrote."""

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from malleate.episodes import LeRobot
from malleate.episodes import lerobot_to_raw
from malleate.episodes import read_lerobot
from malleate.rawstore import arrays
from malleate.rawstore import new_replica
from malleate.rawstore import verify

SAMPLE = Path(__file__).parents[1] / "reference/lerobot"
DATA = "data/chunk-000/file-000.parquet"


def load(data: LeRobot, episode: int, raw: Path, **options):
    """Import one episode into a store of its own."""
    clock = {"dt": data.dt, "dt_unit": "s"} | options
    with new_replica(raw, f"{episode}", **clock) as replica:
        lerobot_to_raw(data, episode, replica)
    return replica


def legacy(folder: Path, version: str) -> Path:
    """Lay the sample out as version 2 did: JSON lines, and one file per episode."""
    info = json.loads((SAMPLE / "meta/info.json").read_text())
    path = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    info |= {"codebase_version": version, "data_path": path, "chunks_size": 2}
    (folder / "meta").mkdir(parents=True)
    (folder / "meta/info.json").write_text(json.dumps(info))
    table = pl.read_parquet(SAMPLE / DATA)
    episodes, tasks = [], [{"task_index": i, "task": t} for i, t in enumerate(TASKS)]
    for i in range(3):
        rows = table.filter(pl.col("episode_index") == i)
        file = folder / path.format(episode_chunk=i // 2, episode_index=i)
        file.parent.mkdir(parents=True, exist_ok=True)
        rows.write_parquet(file)
        episodes.append({"episode_index": i, "tasks": TASKS, "length": len(rows)})
    for name, lines in (("episodes", episodes), ("tasks", tasks)):
        text = "".join(json.dumps(line) + "\n" for line in lines)
        (folder / f"meta/{name}.jsonl").write_text(text)
    return folder


TASKS = ["push", "pull"]


def test_sample_as_lerobot_wrote_it(tmp_path: Path) -> None:
    """Values, names, clock and tasks arrive; bookkeeping and text do not."""
    data = read_lerobot(SAMPLE)
    assert (data.dt, data.tasks) == (1 / 30, dict(enumerate(TASKS)))
    rng = np.random.default_rng(3)  # the draws of reference/make_sensors.py, in order
    for episode, found in data.episodes.items():
        assert found.length == 20 + episode
        frames = [
            (
                rng.normal(size=3).astype("f4"),
                rng.normal(size=(2, 3)).astype("f4"),
                rng.normal(size=1)[0],
                rng.integers(-9, 9, 2),
            )
            for _ in range(found.length)
        ]
        names = ("observation.state", "observation.contact", "action", "encoder")
        replica = load(data, episode, tmp_path / "raw")
        for name, x in zip(names, zip(*frames, strict=True), strict=True):
            array = replica[f"frames/{name}"]
            assert array.dtype == np.stack(x).dtype
            np.testing.assert_array_equal(array[:], np.stack(x))
        done = replica["frames/next.done"][:]
        assert done.dtype == bool and np.flatnonzero(done).tolist() == [19 + episode]
        assert replica["frames"].attrs["skipped"] == ["note"]
        several = episode > 0  # the first episode has one task, the others change it
        assert ("task_index" in replica["frames"]) == several
        assert replica.attrs["tasks"] == dict(zip("01", TASKS[: 1 + several]))
        assert replica.attrs["dt_source"] == "nominal"
    assert replica["frames/observation.state"].attrs["fields"] == ["x", "y", "z"]
    assert replica["frames/action"].attrs["fields"] == ["torque"]
    assert "fields" not in replica["frames/encoder"].attrs


@pytest.mark.parametrize("version", ["v2.0", "v2.1"])
def test_older_layouts_give_the_same(tmp_path: Path, version: str) -> None:
    """Version 2 differs in its files, and in nothing that reaches raw."""
    old, new = read_lerobot(legacy(tmp_path / "old", version)), read_lerobot(SAMPLE)
    assert old.tasks == new.tasks
    for episode in new.episodes:
        seals = [
            {a.path: a.attrs["sha256"] for a in arrays(load(d, episode, tmp_path / k))}
            for k, d in (("a", old), ("b", new))
        ]
        assert seals[0] == seals[1]


def change(root: Path, edit) -> LeRobot:
    """Copy the sample, change its data file, and read it."""
    shutil.copytree(SAMPLE, root)
    edit(pl.read_parquet(root / DATA)).write_parquet(root / DATA)
    return read_lerobot(root)


def bump(name: str, row: int, by: float):
    """Return an edit that adds to one value of a column."""
    here = pl.int_range(pl.len()) == row
    column = pl.when(here).then(pl.col(name) + by).otherwise(pl.col(name))
    return lambda table: table.with_columns(column.cast(table[name].dtype).alias(name))


@pytest.mark.parametrize(
    ("edit", "error"),
    [
        (lambda t: t.filter(pl.col("index") != 5), "should have frames 0 to 19"),
        (lambda t: t.head(12), "should have frames 0 to 19 in order, and has 12"),
        (lambda t: t[[1, 0, *range(2, len(t))]], "should have frames 0 to 19 in order"),
        (bump("timestamp", 7, 0.004), "up to 0.0.* s off their frame at 30 fps"),
        (bump("action", 7, np.nan), "action: 1 readings are not finite, first at step"),
        (
            lambda t: t.with_columns(pl.col("encoder").list.head(1).alias("encoder")),
            "encoder: nulls, or rows that are not of shape",
        ),
    ],
)
def test_damaged_episodes_are_refused(tmp_path: Path, edit, error: str) -> None:
    """Lost, swapped or shifted rows raise, and leave no replica."""

    def open_lists(table: pl.DataFrame) -> pl.DataFrame:
        """Make vectors of any length possible."""
        return edit(table.with_columns(pl.col("encoder").arr.to_list()))

    data = change(tmp_path / "copy", open_lists)
    with pytest.raises(ValueError, match=error):
        load(data, 0, tmp_path / "raw")
    assert not list((tmp_path / "raw").glob("0"))


def test_unreadable_datasets_say_why(tmp_path: Path) -> None:
    """Cut files, other storage, unknown versions and a wrong step are named."""
    data = read_lerobot(SAMPLE)
    with pytest.raises(ValueError, match="is not a step of 0.03"):
        load(data, 0, tmp_path / "raw", dt=0.03)
    for key, value in (("storage_format", "lance"), ("codebase_version", "v4.0")):
        root = tmp_path / key
        shutil.copytree(SAMPLE, root)
        info = json.loads((root / "meta/info.json").read_text())
        (root / "meta/info.json").write_text(json.dumps(info | {key: value}))
        with pytest.raises(ValueError, match=f"cannot read version .*{value}"):
            read_lerobot(root)
    root = tmp_path / "empty"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(info | {"total_episodes": 0}))
    assert read_lerobot(root).episodes == {}
    root = tmp_path / "cut"
    shutil.copytree(SAMPLE, root)
    (root / DATA).write_bytes((root / DATA).read_bytes()[:-100])
    with pytest.raises(ValueError, match="no Parquet footer: it was never finalised"):
        load(read_lerobot(root), 0, tmp_path / "raw")


def test_imported_episodes_verify(tmp_path: Path) -> None:
    """Every array of an episode is sealed."""
    assert verify(load(read_lerobot(SAMPLE), 2, tmp_path / "raw")) == {}


def rewrite(root: Path, file: str, change) -> None:
    """Change a Parquet file of a dataset."""
    table = pl.read_parquet(root / file)
    change(table).write_parquet(root / file)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda t: t[:2], "total_episodes 3"),
        (lambda t: pl.concat([t, t[:1]]), "listed twice"),
        (lambda t: t.with_columns(length=pl.lit(5, pl.Int64)), "total_frames 63"),
    ],
)
def test_metadata_must_be_complete(tmp_path: Path, change, reason: str) -> None:
    """Episodes that the metadata lost, or lists twice, are not a smaller dataset."""
    root = shutil.copytree(SAMPLE, tmp_path / "x")
    rewrite(root, "meta/episodes/chunk-000/file-000.parquet", change)
    with pytest.raises(ValueError, match=reason):
        read_lerobot(root)


def test_a_file_written_anew_is_read_anew(tmp_path: Path) -> None:
    """The last data file stays in memory, but not longer than on disk."""
    root = shutil.copytree(SAMPLE, tmp_path / "x")
    before = load(read_lerobot(root), 0, tmp_path / "one")["frames/action"][:]
    rewrite(root, DATA, lambda t: t.with_columns(pl.col("action") + 1))
    after = load(read_lerobot(root), 0, tmp_path / "two")["frames/action"][:]
    np.testing.assert_allclose(after, before + 1)


def test_rows_of_other_lengths_do_not_even_out(tmp_path: Path) -> None:
    """Rows of 2 and 4 numbers make no two rows of 3."""
    root = shutil.copytree(SAMPLE, tmp_path / "x")

    def shift(table: pl.DataFrame) -> pl.DataFrame:
        """Move a number from the second row to the third."""
        rows = [[*r] for r in table["observation.state"].to_list()]
        rows[2].insert(0, rows[1].pop())
        return table.with_columns(pl.Series("observation.state", rows, pl.List(pl.Float32)))

    rewrite(root, DATA, shift)
    with pytest.raises(ValueError, match="observation.state: nulls, or rows that are not of shape"):
        load(read_lerobot(root), 0, tmp_path / "raw")
    # nor do lists of 0 and 2 numbers make two single ones, or single numbers three axes
    root = shutil.copytree(SAMPLE, tmp_path / "y")
    lists = pl.Series("action", [[], [1.0, 2.0], *([3.0] for _ in range(61))], pl.List(pl.Float64))
    rewrite(root, DATA, lambda t: t.with_columns(lists))
    with pytest.raises(ValueError, match="action: nulls, or rows"):
        load(read_lerobot(root), 0, tmp_path / "raw")
    root = shutil.copytree(SAMPLE, tmp_path / "z")
    info = json.loads((root / "meta/info.json").read_text())
    info["features"]["action"]["shape"] = [3]
    (root / "meta/info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="action: nulls, or rows"):
        load(read_lerobot(root), 0, tmp_path / "raw")


def test_stamps_of_a_fast_recorder(tmp_path: Path) -> None:
    """1% of a step is the limit also at 1000 frames per second, where LeRobot allows 10%."""
    root = shutil.copytree(SAMPLE, tmp_path / "x")
    info = json.loads((root / "meta/info.json").read_text())
    (root / "meta/info.json").write_text(json.dumps(info | {"fps": 1000}))
    exact = pl.col("frame_index").cast(pl.Float64) / 1000
    rewrite(root, DATA, lambda t: t.with_columns(timestamp=exact))
    load(read_lerobot(root), 0, tmp_path / "raw")
    rewrite(root, DATA, lambda t: t.with_columns(timestamp=exact + 5e-5 * (pl.col("frame_index") == 7)))
    with pytest.raises(ValueError, match="off their frame at 1000 fps"):
        load(read_lerobot(root), 1, tmp_path / "raw")


def test_names_given_by_place(tmp_path: Path) -> None:
    """Some datasets map names to columns instead of listing them."""
    root = shutil.copytree(SAMPLE, tmp_path / "x")
    info = json.loads((root / "meta/info.json").read_text())
    info["features"]["observation.state"]["names"] = {"z": 2, "x": 0, "y": 1}
    (root / "meta/info.json").write_text(json.dumps(info))
    assert load(read_lerobot(root), 0, tmp_path / "raw")["frames/observation.state"].attrs["fields"] == ["x", "y", "z"]
