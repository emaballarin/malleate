# PROJECT.md — malleate

Array datasets for research: record or import runs (molecular dynamics, robots, sensors, weather) into sealed Zarr stores, reshape
them, and sample random windows in time from memory-mapped packs. Python package `malleate`, import name the same.

## Where things are

| Path                             | What                                                                                                                                |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `README.md`                      | specification of stores, packs, windows, converters; measurements; decisions; open issues (AD numbers)                              |
| `SIMULATION.md`, `SENSORS.md`    | specification of the GROMACS/PLUMED side, and of LeRobot, xarray and HDF5                                                           |
| `DATASETS.md`                    | specification of recording, cutting, deriving, splitting; its examples run as a test                                                |
| `ENVIRONMENT.md`                 | dependencies and versions tested                                                                                                    |
| `src/malleate/`                  | the package: `rawstore` (stores), `windowpack` (packs, windows), `edit`, `record`, `configs`, and one module per outside format       |
| `tests/`                         | one file per module, `test_referees.py` against the real programs, `test_docs.py` for the examples                                  |
| `checks/`, `checks/results/`     | measurement scripts and their output; `checks/faults.py` injects faults one at a time                                               |
| `reference/`                     | small recordings used by the tests                                                                                                  |
| `.github/workflows/`             | `test.yml`: lint and tests; `build.yml`: the wheel, to GemFury, and a GitHub release for a tag `v*`                                 |
| `.pre-commit-config.yaml`        | hooks; recordings and the output of measurements are left out                                                  |

## How to run

- Interpreter: Python 3.14.11 or later, with the extras `all`, `test` and `test-s3`, or with `src` on the path.
- Tests: `checks/run_tests.sh`, all files side by side and GROMACS found by itself (`PYTHON=...` picks the interpreter), or
  `python -m pytest`. For GROMACS under pytest: a folder on `PATH` where `gmx` links to `/usr/bin/gmx_plumed`, and
  `GMXLIB=/opt/gromacs-plumed/share/gromacs/top`.
- Faults: `python checks/faults.py --jobs 4`, or `--match WORD`. Every fault must be caught; `ERROR` means its text no longer matches.
- Lint: `ruff check . && ruff format --check .`; `ruff.toml` says how it differs from the maintainer's standard one.
- Version: from git tags such as `v0.0.1`, through hatch-vcs, which writes `src/malleate/_version.py` (not committed).
- Releases: wheels to GemFury (`https://fury.ballarin.cc/pypi`), on every push to `main` and for every tag `v*`, which also makes a GitHub
  release. Nothing goes to PyPI. The workflow needs the secret `FURY_TOKEN` and the variable `FURY_ACCOUNT`.

## Conventions

- **Authority:** the four specification files, then the tests, then the code. A conflict is a question to raise.
- **`PACK_FORMAT`** is 1, and stays so until packs are in real use. From then on it goes up if and only if the same inputs give
  different bytes, and a change to `GOLDEN` in `tests/test_windowpack.py` without it is an error.
- **The core needs `numpy`, `zarr`, `numcodecs[pcodec]` and `msgspec` only.** Converters import their packages in their own module, and
  no module is named after the package it reads.
- Raw is written once: new arrays may be added to a finished replica, sealed ones never change.
- Errors name the replica, variable and step.

## Contracts to keep

Other code may rely on these. Everything else is free to change.

1. **Seal:** SHA-256 of the JSON text `[dtype, shape]`, for example `["<f4", [300, 7]]`, followed by the contents in C order,
   little-endian. Attribute `sha256` of the array.
2. **Usable replica:** the group attribute `complete` is true, every array has a seal, and every one listed in `arrays` is there.
   `complete` is written last.
3. **Raw is written once.** New arrays may be added to a finished replica; sealed ones are never changed.
4. **File key:** covers all that decides the values, and nothing else. A file published under a key is never replaced, because its
   SHA-256 is recorded separately.
5. **Order of writing a pack:** data file, then its JSON, then `pack.json`. Each is filled under a private name, synced, then given
   its final name by a hard link, which fails if the name exists. Whatever a reader can find is complete.
6. **Missing is NaN in the pack,** and 0 with `ok=False` in a batch. A pack without gaps holds no NaN. In variables kept as bytes, the
   count of each step tells instead, so a step is missing as a whole or not at all.
7. **`Windows` pickles without its data** and opens files once per process.
8. **Zarr is the hub for converters:** the rules in section 5 of `README.md`. Every group opens in xarray: named axes, one length per
   name.
9. **The clock:** the time of step $i$ of a group is `t0 + (offset + every·i)·dt`, in `dt_unit`.
10. **Configurations:** `parse(render(x)) == x` and `from_json(to_json(x)) == x`. JSON with an unknown, missing or mistyped field is
    refused. The kept file, not the view, goes to a simulator.

**A refactor can break the seals silently:** if a build stops comparing them, for example by not reading the final steps, every build
passes. `test_edit_after_sealing_is_refused` guards this.

**Not to do:** another export format, a `.trr` writer, adapters for formats that nobody has sent, parsers for the files of section 6 of
`SIMULATION.md`, or a stored index of windows.

## Terms

- **Replica:** one run, episode or station, on one clock. **Group:** variables of a replica read at the same steps.
- **Base step:** the replica's `dt`; `every` and `offset` of a group count in it.
- **Seal:** SHA-256 of an array's dtype, shape and contents. **Fingerprint:** one digest over all seals of a replica.
- **Pack:** the memory-mapped training copy. **Window:** `n` steps, `lag` base steps apart.
- **Family:** replicas that are not independent and must stay on one side of a split.
