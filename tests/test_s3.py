"""Check raw stores on an S3 service, run locally by moto."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.errors import ChunkNotFoundError

from malleate.rawstore import new_replica
from malleate.rawstore import verify
from malleate.rawstore import write_array
from malleate.windowpack import build_pack
from malleate.windowpack import map_tensors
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
    client = boto3.client("s3")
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
