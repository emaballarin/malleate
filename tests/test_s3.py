"""Check raw stores on an S3 service, run locally by moto."""

import os
import shutil
from pathlib import Path
from urllib.request import Request
from urllib.request import urlopen

import numpy as np
import pytest
import zarr
from fsspec.implementations.dirfs import DirFileSystem
from zarr.errors import ChunkNotFoundError
from zarr.storage import FsspecStore
from zarr.storage import LoggingStore

from malleate.edit import cut
from malleate.edit import derive
from malleate.edit import families
from malleate.rawstore import arrays
from malleate.rawstore import new_replica
from malleate.rawstore import open_raw
from malleate.rawstore import verify
from malleate.rawstore import write_array
from malleate.record import Recorder
from malleate.windowpack import build_pack
from malleate.windowpack import map_tensors
from malleate.windowpack import pack_to_raw
from malleate.windowpack import read_spec
from malleate.windowpack import replica_path

boto3 = pytest.importorskip("boto3")
server = pytest.importorskip("moto.server")


@pytest.fixture
def client(monkeypatch):
    """Start a private S3 service with a bucket named `lab`, found by environment."""
    s3 = server.ThreadedMotoServer(port=0)
    s3.start()
    host, port = s3.get_host_and_port()
    for key, value in {
        "AWS_ENDPOINT_URL": f"http://{host.replace('0.0.0.0', '127.0.0.1')}:{port}",
        "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
        "AWS_DEFAULT_REGION": "us-east-1",
        "NO_PROXY": "127.0.0.1",
    }.items():
        monkeypatch.setenv(key, value)
    pytest.importorskip("s3fs").S3FileSystem.clear_instance_cache()  # connected to the server of another test
    client = boto3.client("s3")
    urlopen(Request(f"{os.environ['AWS_ENDPOINT_URL']}/moto-api/reset", method="POST")).close()  # shared by all servers
    client.create_bucket(Bucket="lab")
    yield client
    s3.stop()


def test_bucket_and_local_copy_give_the_same_pack(client, tmp_path: Path) -> None:
    """Writing, packing and damage behave as on disk, and a copy shares its pack."""
    x = np.random.default_rng(0).normal(size=(500, 4, 3)).astype("f4")
    for raw in ("s3://lab/raw.zarr", tmp_path / "raw.zarr"):
        with new_replica(raw, "a", dt=1, dt_unit="ps") as replica:
            write_array(replica.create_group("g"), "x", x)
    remote = build_pack("s3://lab/raw.zarr", tmp_path / "out", ["g/x"])
    assert build_pack(tmp_path / "raw.zarr", tmp_path / "out", ["g/x"]) == remote
    np.testing.assert_array_equal(map_tensors(replica_path(remote, "a"))["g/x"], x)

    root = zarr.open_group("s3://lab/raw.zarr", mode="r")
    assert verify(root) == {}
    client.delete_object(Bucket="lab", Key="raw.zarr/a/g/x/c/0/0/0")
    assert "ChunkNotFoundError" in verify(root)["a/g/x"]
    shutil.rmtree(tmp_path / "out")
    with pytest.raises(ChunkNotFoundError):
        build_pack("s3://lab/raw.zarr", tmp_path / "out", ["g/x"])


def test_a_dataset_can_be_made_and_reshaped_in_a_bucket(client, tmp_path: Path) -> None:
    """Recording, deriving, cutting and splitting give in a bucket what they give on disk, and nothing half-done."""
    seals = {}
    for raw in ("s3://lab/robot.zarr", str(tmp_path / "robot.zarr")):
        rng = np.random.default_rng(1)
        for name in ("run1", "run10"):
            with new_replica(raw, name, dt=10, dt_unit="ms") as replica, Recorder(replica, "arm", steps=60) as log:
                for _ in range(60):
                    log.add(q=rng.normal(size=3), image=rng.integers(0, 256, (4, 4), "u1"))
        root = zarr.open_group(raw, mode="r+")
        derive(root["run1"], "arm/speed", lambda q: np.linalg.norm(q, axis=1), ["arm/q"])
        cut(root["run1"], raw, {"run1-a": (0, 20), "run1-b": (30, None)})
        with pytest.raises(ZeroDivisionError):
            derive(root["run10"], "arm/speed", lambda q: 1 / 0, ["arm/q"])
        with pytest.raises(RuntimeError), new_replica(raw, "bad", dt=10, dt_unit="ms") as replica:
            write_array(replica.create_group("arm"), "q", np.ones(3))
            raise RuntimeError("the robot fell")
        with pytest.raises(FileExistsError):
            new_replica(raw, "run1", dt=10, dt_unit="ms", replace_unfinished=True).__enter__()
        root = open_raw(raw)
        assert sorted(root.group_keys()) == ["run1", "run1-a", "run1-b", "run10"] and verify(root) == {}
        assert {families(root)(name) for name in ("run1", "run1-a", "run1-b")} == {"run1"}
        seals[raw] = {a.path: a.attrs["sha256"] for a in arrays(root)}
    one, two = seals.values()
    assert one == two
    pack = build_pack("s3://lab/robot.zarr", tmp_path / "packs", ["arm/image", "arm/q"], dtype={"arm/image": "|u1"})
    pack_to_raw(pack, "s3://lab/back.zarr")
    assert verify(open_raw("s3://lab/back.zarr")) == {}


def test_what_a_killed_run_leaves_in_a_bucket(client) -> None:
    """Objects under a name without a replica block it, and go on purpose only; a stray object does no harm."""
    clock = {"dt": 1, "dt_unit": "s"}
    for name in ("a", "ab"):
        with new_replica("s3://lab/raw.zarr", name, **clock) as replica:
            write_array(replica, "x", np.arange(4.0))
    client.put_object(Bucket="lab", Key="raw.zarr/README.txt", Body=b"hello")
    assert verify(open_raw("s3://lab/raw.zarr")) == {}
    client.delete_object(Bucket="lab", Key="raw.zarr/a/zarr.json")
    assert verify(open_raw("s3://lab/raw.zarr")) == {"a": "files without a zarr.json"}
    with pytest.raises(FileExistsError, match="has files but is no replica"):
        new_replica("s3://lab/raw.zarr", "a", **clock).__enter__()
    with new_replica("s3://lab/raw.zarr", "a", **clock, replace_unfinished=True) as replica:
        write_array(replica, "y", np.arange(4.0))
    root = open_raw("s3://lab/raw.zarr")
    assert [*root["a"].array_keys()] == ["y"] and [*root["ab"].array_keys()] == ["x"] and verify(root) == {}


def test_what_others_upload_is_seen(client, tmp_path: Path) -> None:
    """A session that stays open finds replicas that came since, and misses those that went, though s3fs remembers lists."""
    raw = "s3://lab/raw.zarr"
    with new_replica(raw, "a", dt=1, dt_unit="s") as replica:
        write_array(replica.create_group("g"), "x", np.arange(9.0))
    root = open_raw(raw)
    assert [*root.group_keys()] == ["a"] and verify(root) == {}
    logging = LoggingStore(FsspecStore.from_url(raw), log_level="ERROR")
    below = FsspecStore(DirFileSystem("lab/raw.zarr", root.store.fs, asynchronous=True), path="")
    wrapped = [zarr.open_group(store, mode="r") for store in (below, logging)]
    assert all([array.path for array in arrays(old)] == ["a/g/x"] for old in wrapped)
    for item in client.list_objects_v2(Bucket="lab", Prefix="raw.zarr/a/")["Contents"]:
        key = item["Key"]
        for new in {key.replace("/a/", "/b/"), key.replace("/g/x/", "/g/z/")} - {key}:  # a replica, and an array in one
            client.copy_object(Bucket="lab", Key=new, CopySource={"Bucket": "lab", "Key": key})
    for old in wrapped:  # the first to be asked renews the connection that both share
        assert [array.path for array in arrays(open_raw(old))] == ["a/g/x", "a/g/z", "b/g/x"]
    assert sorted(open_raw(raw).group_keys()) == ["a", "b"]
    pack = build_pack(raw, tmp_path, ["g/x"])
    assert sorted(read_spec(pack)["replicas"]) == ["a", "b"]
    for item in client.list_objects_v2(Bucket="lab", Prefix="raw.zarr/a/")["Contents"]:
        client.delete_object(Bucket="lab", Key=item["Key"])
    assert [*open_raw(raw).group_keys()] == ["b"] and verify(open_raw(raw)) == {}
    with new_replica(raw, "a", dt=1, dt_unit="s") as replica:  # its name is free again
        write_array(replica.create_group("g"), "x", np.arange(9.0))
