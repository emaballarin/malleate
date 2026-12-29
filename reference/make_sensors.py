"""Rebuild the two sensor samples of this folder. Needs `lerobot[dataset]` 0.7.1.

`lerobot/`: three episodes with every kind of number the format allows, two tasks and a
text feature, written by LeRobot itself. `buoy.nc`: a month of NOAA buoy 41001 in 2023,
public domain, as recorded: stamps every 600 s, with 42 rows missing.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HERE = Path(__file__).parent
FEATURES = {
    "observation.state": ("float32", (3,), {"motors": ["x", "y", "z"]}),
    "observation.contact": ("float32", (2, 3), None),
    "action": ("float64", (1,), ["torque"]),
    "next.done": ("bool", (1,), None),
    "encoder": ("int64", (2,), None),
    "note": ("string", (1,), None),
}


def write_lerobot(folder: Path) -> None:
    """Record 20, 21 and 22 frames at 30 fps."""
    shutil.rmtree(folder, ignore_errors=True)
    keys = ("dtype", "shape", "names")
    features = {k: dict(zip(keys, v, strict=True)) for k, v in FEATURES.items()}
    data = LeRobotDataset.create(
        "local/sample", 30, features, folder, robot_type="arm", use_videos=False
    )
    rng = np.random.default_rng(3)
    for episode in range(3):
        for i in range(20 + episode):
            frame = {
                "observation.state": rng.normal(size=3).astype("f4"),
                "observation.contact": rng.normal(size=(2, 3)).astype("f4"),
                "action": rng.normal(size=1),
                "next.done": np.array([i == 19 + episode]),
                "encoder": rng.integers(-9, 9, 2),
                "note": f"frame {i}",
            }
            task = "push" if i < 10 or not episode else "pull"
            data.add_frame(frame | {"task": task})
        data.save_episode()
    data.finalize()


def cut_buoy(source: str, target: Path) -> None:
    """Keep the month around the longest hole, undecoded."""
    data = xr.open_dataset(source, decode_cf=False)
    hole = int(np.argmax(np.diff(data.time.values)))
    data = data.isel(time=slice(hole - 2000, hole + 2000)).load()
    data.to_netcdf(target, format="NETCDF3_CLASSIC", engine="netcdf4")


if __name__ == "__main__":
    # https://dods.ndbc.noaa.gov/thredds/fileServer/data/stdmet/41001/41001h2023.nc
    write_lerobot(HERE / "lerobot")
    cut_buoy(sys.argv[1], HERE / "buoy.nc")
