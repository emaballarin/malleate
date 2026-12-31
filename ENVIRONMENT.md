# Environment

31/12/2026. Everything needed to work with raw stores, packs, simulation files and recordings. `pyproject.toml` lists the same as extras of the package. The tests pass with these versions on x86-64 Linux; `constraints.txt` pins them and their dependencies, except for the reference programs. Dependabot moves the pins on, some of them beyond what other packages allow, and `overrides.txt` takes those caps off.

## Python packages

| Group | Package | Tested | What needs it |
|---|---|---|---|
| **Core** | `numpy` | 2.6.0 | Everything |
| | `zarr` | 3.5.0 | Raw stores |
| | `numcodecs[pcodec]` | 0.18.0, with `pcodec` 1.1.0 | The codec of the raw stores. Without the extra, they cannot be read |
| | `msgspec` | 0.23.0 | `configs`. Zarr installs it anyway |
| **Training** | `grain` | 0.2.19 | Shuffling, batching, worker processes |
| | `torch` or `jax` | not tested here | Each project's own choice |
| **S3** | `s3fs` | 2026.9.0 | `s3://` paths. Brings `fsspec` and `aiobotocore` |
| **Simulation** | `polars` | 2.2.0 | `colvar`, to write COLVAR files |
| | `MDAnalysis` | 2.11.0 | `trajectory`. Brings `scipy` |
| **OpenMM** | `openmm` | 8.6.1 | `dynamics` |
| **Recordings** | `polars` | 2.2.0 | `episodes`, for Parquet files |
| | `xarray` | 2026.12.0 | `cf`. Brings `pandas` |
| | `netCDF4` | 1.7.6 | netCDF files, versions 3 and 4. Brings `cftime`, for calendars |
| | `h5py` | 3.16.0 | `hdf5` |
| **Other readers of packs** | `safetensors` | 0.8.0 | Programs that do not use `windowpack`, and one test |
| **Tests** | `pytest` | 9.2.0 | |
| | `moto[server]`, `boto3` | 5.2.7; 1.44.23 and 1.45.8 | A local S3 service. `test_s3.py` is skipped without them |
| | `mujoco`, `torch` | 3.17.0 and 4.2.0; 2.15 and 2.16, on the CPU | The examples in the documents, `test_docs.py` |
| | `MDAnalysisTests` | 2.11.0 | The sample GROMACS run. Source distribution only, no wheel |
| **Measurements** | `scipy` | 1.18.1 | `checks/layouts.py` |
| | `pylance` | 15.0.0 | Lance, imported as `lance`. Brings `pyarrow` |
| | `icechunk` | 2.6.0 | `checks/integrity.py` |
| | `pandas` | 3.1.2 | `checks/colvar_speed.py`, as a comparison |
| **Development** | `ruff` | 0.17.8 | Formatting and linting |

In an active environment:

```fish
# work with the data: core, training, S3, simulation, recordings
uv pip install -c constraints.txt --overrides overrides.txt numpy zarr "numcodecs[pcodec]" grain s3fs safetensors msgspec polars MDAnalysis xarray netCDF4 h5py
# tests, measurements, development
uv pip install -c constraints.txt --overrides overrides.txt pytest "moto[server]" boto3 MDAnalysisTests scipy pylance icechunk pandas ruff
```

**With `uv`, not `pip`,** as soon as the tests of S3 are among them: `boto3` moves on faster than `aiobotocore` allows, and `pip` goes back through old versions of both until it gives up, with `resolution-too-deep`. `pip install "malleate[all]"` has no such trouble.

**GitHub runs the tests twice:** with these pins, and with the newest versions that all packages allow, which is what an installation gets. On 31/12/2026 these differed in `botocore` and `boto3` (1.45.8 and 1.44.23), `python-dateutil` (4.0.0 and 2.9.0) and `mpmath` (1.4.1 and 1.3.0). The tests passed with both.

**Adding to `overrides.txt`:** an override replaces a requirement as a whole, extras too. One for `numcodecs` would install it without `pcodec`, and no raw store could be read.

The core packages are enough for `import malleate`: checked with every other one blocked.

**An environment with older versions** was tested as well: `zarr` 3.4.2, `numcodecs` 0.17.1, `numpy` 2.5.4, `xarray` 2026.9.0, `grain` 0.2.18, `mujoco` 3.17.0. The tests pass there too, with the same packs byte for byte. `lerobot` and `mlcolvar` are not in it, so the 2 tests that need them are skipped. They passed on 30/12/2026 in an environment of their own, together with all others.

**S3 and `python-dateutil`:** `aiobotocore` caps it below 3, and older versions of `botocore` did, for no reason that shows: `test_s3.py` passes with 4.0.0. In an environment that holds a newer one, install `s3fs` and what it brings with `--no-deps`, or override the cap: `override-dependencies = ["python-dateutil>=4.0.0"]` for uv.

## Reference programs

`test_referees.py` compares this code with the programs whose files it handles, and skips what is not installed. Nothing else needs them.

| Program | Tested | From | Needs |
|---|---|---|---|
| GROMACS | 2026.3 | conda-forge | `gmx` on the path, and `GMXLIB` set to its `share/gromacs/top` |
| | 2026.4 with PLUMED | the package `gromacs-plumed` of the system | A folder on the path in which `gmx` links to `/usr/bin/gmx_plumed`; `GMXLIB=/opt/gromacs-plumed/share/gromacs/top` |
| PLUMED | 2.10.3 | conda-forge | `plumed` on the path |
| mlcolvar | 1.3.1, with `torch` 2.16.0 on the CPU | PyPI | An environment of its own, with the packages above, keeps `torch` out of this one |
| LeRobot | 0.7.1, as `lerobot[dataset]` | PyPI | The same environment. Not needed to import LeRobot datasets. Brings `huggingface_hub`, for the command `hf` and `checks/lerobot_sample.py` |
| MuJoCo | 4.2.0 | PyPI, as `mujoco` | The same environment |

```fish
micromamba create -n md -c conda-forge "gromacs=2026.*=nompi_*" plumed
```

- The conda-forge build of GROMACS puts `gmx` in a folder named after the processor's instruction set, such as `bin.AVX2_256`.
- `reference/make.sh` rebuilds the reference run. It also needs `PLUMED_KERNEL`, the path of `libplumedKernel.so`.
- The PyPI package `plumed` is not needed.

## System

| Requirement | Detail |
|---|---|
| Python 3.14.11 or later | Released 08/12/2026. uv 0.14.0 can install it; 0.11.32 does not know it |
| Linux with glibc 2.28 or later | On x86-64 and on arm64 the same pins resolve to wheels, `MDAnalysisTests` aside. Only x86-64 was run. With glibc 2.17 it fails: no NumPy wheel for Python 3.14 |
| Local POSIX disk for `packs/`, with hard links | Packs are memory-mapped, and finished files are named by a hard link: ext4, XFS and Btrfs qualify, exFAT does not. The same holds for the folder that receives an export: write there first, then copy. Raw stores can live anywhere |
| `vm.max_map_count` above the number of replicas | Only beyond 65,530 replicas in one `Windows`: `sysctl vm.max_map_count` shows the value |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION` | For S3. Add `AWS_ENDPOINT_URL` for a service that is not Amazon's |
| Any S3 copy tool | To move whole stores. Run `malleate verify raw.zarr` afterwards |

Not needed: a GPU, CUDA or a compiler. GROMACS itself is needed for two repairs only: `gmx convert-tpr`, when the `.xtc` holds fewer atoms than the `.tpr`, and `gmx dump`, when the `.mdp` is lost.

To read `PCodec` stores from another program, see "Portability" in section 2 of `SPECIFICATION.md`.
