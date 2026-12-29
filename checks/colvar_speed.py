"""Time readers and writers of COLVAR files, one thread and all threads."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).parents[1]))
from colvar import colvar_to_raw, raw_to_colvar, read_colvar  # noqa: E402
from rawstore import new_replica  # noqa: E402

if "POLARS_MAX_THREADS" not in os.environ:
    for threads in (1, os.cpu_count()):
        env = os.environ | {"POLARS_MAX_THREADS": str(threads)}
        subprocess.run([sys.executable, __file__], env=env, check=True)
    raise SystemExit

warnings.simplefilter("ignore")
rng = np.random.default_rng(np.random.SeedSequence(20261229))
ROWS, COLUMNS = 400_000, 20
x = np.cumsum(rng.normal(size=(ROWS, COLUMNS)), 0) * 0.01
x[:, 0] = np.arange(ROWS) * 0.02
names = ["time", *(f"d{i}" for i in range(1, COLUMNS))]
tmp = Path(tempfile.mkdtemp())


def timed(label, mib, action):
    start = time.perf_counter()
    result = action()
    print(f"    {label:27s} {mib / (time.perf_counter() - start):5.0f} MiB/s")
    return result


def pandas(path):
    options = {"sep": r"\s+", "comment": "#", "header": None, "names": names}
    return pd.read_csv(path, **options).to_numpy()


print(f"Polars threads: {pl.thread_pool_size()}; {ROWS} rows x {COLUMNS} columns")
for style, fmt in (("PLUMED's default format", " %f"), ("FMT=%12.6f", " %12.6f")):
    path = tmp / "COLVAR"
    with open(path, "w") as f:
        f.write(f"#! FIELDS {' '.join(names)}\n")
        np.savetxt(f, x, fmt=[fmt] * COLUMNS, delimiter="")
    mib = path.stat().st_size / 2**20
    print(f"  read {mib:.0f} MiB of text, {style}")
    want = timed("numpy.loadtxt", mib, lambda: np.loadtxt(path))
    got = timed("pandas.read_csv", mib, lambda: pandas(path))
    assert np.array_equal(got, want)
    if fmt == " %f":  # the only layout that Polars takes without cleaning the text
        text = path.read_bytes().partition(b"\n")[2]
        schema = {"": pl.String} | dict.fromkeys(names, pl.Float64)
        options = {"separator": " ", "has_header": False, "schema": schema}
        timed("polars.read_csv, no header", mib, lambda: pl.read_csv(text, **options))
    table = timed("read_colvar (NumPy)", mib, lambda: read_colvar(path))
    assert np.array_equal(table.values, want)

with new_replica(tmp / "raw", "r", dt=0.02, dt_unit="ps") as replica:
    colvar_to_raw(path, replica, variables={"x": names[1:]})
files = [f for f in (tmp / "raw/r/colvar/x/c").rglob("*") if f.is_file()]
values = ROWS * (COLUMNS - 1)
print(
    f"  raw store: {sum(f.stat().st_size for f in files) / values:.2f} bytes per value"
)
for dtype in ("f4", "f8"):
    v = x[:, 1:].astype(dtype)
    mib = v.nbytes / 2**20
    print(f"  write {mib:.0f} MiB of {dtype} so that it reads back exactly")
    fmt = {"f4": "%.9g", "f8": "%.17g"}[dtype]
    timed("numpy.savetxt", mib, lambda v=v, f=fmt: np.savetxt(tmp / "s", v, fmt=f))
    if dtype == "f8":
        out = tmp / "OUT"
        timed(
            "raw_to_colvar (Polars)",
            mib,
            lambda: raw_to_colvar(replica, out, ["colvar/x"]),
        )
        assert np.array_equal(np.loadtxt(out)[:, 1:], v.round(6))
        print(f"    text is {out.stat().st_size / v.nbytes:.2f} times the binary size")
    else:
        frame = pl.DataFrame(v)
        write = lambda: frame.write_csv(tmp / "p", separator=" ", include_header=False)  # noqa: E731
        timed("Polars alone", mib, write)
        assert np.array_equal(np.loadtxt(tmp / "p", dtype="f4"), v)
        print(
            f"    text is {(tmp / 'p').stat().st_size / v.nbytes:.2f} times the binary size"
        )
shutil.rmtree(tmp)
