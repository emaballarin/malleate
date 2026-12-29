"""Array datasets for research: record, convert, cut, pack, and sample windows in time.

Raw data lives in sealed Zarr stores, training copies in memory-mapped packs. This module
offers the core, which needs `zarr` and `numcodecs[pcodec]` only. Each converter is a
module of its own, with its own dependencies:

- `malleate.trajectory`, `malleate.colvar`: GROMACS and PLUMED
- `malleate.dynamics`: OpenMM, while it runs
- `malleate.cf`: xarray, netCDF and other files under the CF conventions
- `malleate.episodes`: LeRobot datasets
- `malleate.hdf5`: any HDF5 file
"""

from .configs import draw_splits
from .configs import from_json
from .configs import Splits
from .configs import to_json
from .edit import cut
from .edit import derive
from .edit import families
from .edit import fingerprint
from .rawstore import archive
from .rawstore import ArrayWriter
from .rawstore import new_replica
from .rawstore import open_raw
from .rawstore import read_file
from .rawstore import seal
from .rawstore import verify
from .rawstore import write_array
from .rawstore import write_file
from .rawstore import write_series
from .record import Recorder
from .windowpack import Batch
from .windowpack import build_pack
from .windowpack import pack_to_raw
from .windowpack import statistics
from .windowpack import verify_pack
from .windowpack import Windows

try:
    from ._version import __version__
except ImportError:  # run from the source tree, not installed
    __version__ = "0+unknown"

__all__ = [
    "ArrayWriter",
    "Batch",
    "Recorder",
    "Splits",
    "Windows",
    "archive",
    "build_pack",
    "cut",
    "derive",
    "draw_splits",
    "families",
    "fingerprint",
    "from_json",
    "new_replica",
    "open_raw",
    "pack_to_raw",
    "read_file",
    "seal",
    "statistics",
    "to_json",
    "verify",
    "verify_pack",
    "write_array",
    "write_file",
    "write_series",
]
