"""Inject one fault at a time and report which test, if any, catches it.

A fault whose text no longer occurs exactly once is an error: update it with the code.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parents[1]
FAULTS = [
    (
        "windowpack.py",
        'fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".partial")',
        'name = str(path) + ".partial"; fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_TRUNC)',
        "review 1: shared temporary name",
    ),
    (
        "windowpack.py",
        "    if not path.exists():\n        publish(",
        "    if not (path.exists() and facts.exists()):\n        path.unlink(missing_ok=True)\n        publish(",
        "review 1: finished file replaced",
    ),
    (
        "windowpack.py",
        "            f.write(np.ascontiguousarray(y))\n",
        "            f.write(np.ascontiguousarray(y)) if lo else None\n",
        "first block not written",
    ),
    (
        "rawstore.py",
        "    if digest.hexdigest() != seal_of(array):",
        "    if False:",
        "review 4: seal not compared",
    ),
    (
        "rawstore.py",
        'array.with_config({"read_missing_chunks": False})',
        "array",
        "review 4: missing chunk read as fill",
    ),
    (
        "windowpack.py",
        'return hashlib.file_digest(f, "sha256").hexdigest()',
        "return str(os.path.getsize(path))",
        "review 5: digest ignores contents",
    ),
    (
        "rawstore.py",
        "    if not (np.isfinite(dt) and dt > 0 and dt_unit):",
        "    if False:",
        "review 6: dt unchecked",
    ),
    (
        "windowpack.py",
        'if e["dt_unit"] != self.dt_unit or not same:',
        "if not same:",
        "review 7: units ignored",
    ),
    (
        "windowpack.py",
        "out = np.where(out >= hi, lo, out)",
        "pass",
        "review 8: upper end reachable",
    ),
    ("windowpack.py", "y = lo + np.mod(", "y = np.mod(", "review 8: range ignored"),
    (
        "windowpack.py",
        "if (np.isinf(out) & np.isfinite(y)).any():",
        "if False:",
        "review 9: overflow passes",
    ),
    (
        "windowpack.py",
        'if x.dtype.kind in "iu" and (x.max() > limit or x.min() < -limit):',
        "if False:",
        "review 9: integers rounded",
    ),
    (
        "windowpack.py",
        "        self.m2 += m2 + delta**2 * self.count * share",
        "        self.m2 += m2",
        "moments: merge term dropped",
    ),
    (
        "windowpack.py",
        "        self.count = total\n",
        "        self.count = total + 0 * count if False else count\n",
        "moments: count not merged",
    ),
    (
        "windowpack.py",
        "if average > 1 and average % e:",
        "if False:",
        "averaging across a slower clock",
    ),
    (
        "windowpack.py",
        'if unfinished := [r for r in names if not root[r].attrs.get("complete")]:',
        "if unfinished := []:",
        "unfinished replica packed",
    ),
    (
        "windowpack.py",
        '        + [p[k] for k in ("begin", "size", "window", "rule")]',
        '        + [p[k] for k in ("begin", "size", "rule")]',
        "key misses the averaging window",
    ),
    ("windowpack.py", '[seal_of(m) for m in p["masks"]]', "[]", "key misses the masks"),
    (
        "windowpack.py",
        "text = json.dumps([PACK_FORMAT, inputs, rest], sort_keys=True)",
        "text = json.dumps([0, inputs, rest], sort_keys=True)",
        "key misses the format",
    ),
    (
        "windowpack.py",
        "self.partial = self.padded or (masked and min_present < 1)",
        "self.partial = masked and min_present < 1",
        "padding leaks NaN",
    ),
    (
        "windowpack.py",
        "return Batch(x, ok, replica, self.offset + self.every * start)",
        "return Batch(x, ok, replica, self.every * start)",
        "start ignores the offset",
    ),
    (
        "windowpack.py",
        "rows = size * np.arange(n)[:, None] + np.arange(window)",
        "rows = window * np.arange(n)[:, None] + np.arange(window)",
        "averages taken from the wrong steps",
    ),
    (
        "rawstore.py",
        "self.digest.update(block)",
        "self.digest.update(block[:1])",
        "seal covers part of the data",
    ),
    (
        "rawstore.py",
        "        del root[name]\n        raise",
        "        raise",
        "failed replica left behind",
    ),
    (
        "rawstore.py",
        "    if (gaps != gaps[0]).any():",
        "    if False:",
        "clock: irregular times pass",
    ),
    (
        "rawstore.py",
        "    if (gaps < 1).any():",
        "    if False:",
        "clock: repeated times pass",
    ),
    (
        "rawstore.py",
        "    if allowed.max() > dt / 4:",
        "    if False:",
        "clock: coarse times pass",
    ),
    (
        "rawstore.py",
        '"every": int(gaps[0]), "offset": int(steps[0])',
        '"every": int(gaps[0]), "offset": 0',
        "clock: offset lost",
    ),
    (
        "rawstore.py",
        '"every": every, "offset": int(steps[0])',
        '"every": every, "offset": 0',
        "clock: offset of a recorder lost",
    ),
    (
        "trajectory.py",
        "    x[moved] = x[moved] - images[moved] @ box\n",
        "",
        "trajectory: jumps stay",
    ),
    (
        "trajectory.py",
        "    return x, fractions - images\n",
        "    return x, fractions\n",
        "trajectory: images do not add up",
    ),
    (
        "trajectory.py",
        "convert_units=False)\n    units",
        "convert_units=True)\n    units",
        "trajectory: read in Angstrom",
    ),
    (
        "trajectory.py",
        "        if has != kept or ",
        "        if False and ",
        "trajectory: mixed frames pass",
    ),
    (
        "trajectory.py",
        "np.diff(steps) % 2**32",
        "np.diff(steps)",
        "trajectory: step counter wraps",
    ),
    (
        "colvar.py",
        "values[values[:, 0] < piece.values[0, 0]]",
        "values",
        "COLVAR: restart keeps both rows",
    ),
    ("colvar.py", "    data = data[:whole]\n", "", "COLVAR: cut line read as whole"),
    (
        "colvar.py",
        'notes |= {"range": ends, "reduce": "circular"}',
        "pass",
        "COLVAR: periodic domain lost",
    ),
    (
        "colvar.py",
        'null_value="NAN"',
        'null_value="nan"',
        "COLVAR: gap that PLUMED cannot read",
    ),
    (
        "colvar.py",
        "t0 + (offset + every * np.arange(lo, hi)) * dt",
        "(offset + every * np.arange(lo, hi)) * dt",
        "COLVAR: start time lost",
    ),
    (
        "colvar.py",
        "                check(x, parts, array, lo, 2**63)\n",
        "",
        "COLVAR: unmarked gap written",
    ),
    (
        "configs.py",
        "            if squash(key) in seen:",
        "            if key in seen:",
        "MDP: spellings hide a duplicate",
    ),
    (
        "configs.py",
        '        if re.search(r"[;\\n]", value):',
        "        if False:",
        "MDP: value breaks its line",
    ),
    (
        "configs.py",
        "    if msgspec.json.decode(msgspec.json.encode(config)) != data:",
        "    if False:",
        "JSON: unknown field dropped",
    ),
    (
        "configs.py",
        '        braces = re.search(r"[\\s{}]", value)',
        "        braces = False",
        "PLUMED: braces lost",
    ),
    (
        "configs.py",
        "        elif key.upper() in options:",
        "        elif False:",
        "PLUMED: duplicate keyword passes",
    ),
    (
        "configs.py",
        "        if twice := sorted({n for n in names if names.count(n) > 1}):",
        "        if twice := []:",
        "splits: overlap passes",
    ),
    (
        "rawstore.py",
        "1e-12 * np.abs(since)",
        "1e-9 * np.abs(times)",
        "clock: tolerance grows with the date",
    ),
    ("rawstore.py", "since = times - t0", "since = times", "clock: t0 ignored"),
    (
        "trajectory.py",
        "f.write(frame, box, int(steps[n]), float(times[n]), 1000.0)",
        "f.write(frame, box, int(steps[n]), float(times[n]), 100.0)",
        "XTC: coarser rounding",
    ),
    (
        "trajectory.py",
        "    return times, (index + 2**31) % 2**32 - 2**31\n",
        "    return times, np.minimum(index, 2**31 - 1)\n",
        "XTC: step counter overflows",
    ),
    (
        "trajectory.py",
        '(replica.attrs.get("t0", 0.0) + index * replica.attrs["dt"]) * unit',
        'index * replica.attrs["dt"] * unit',
        "XTC: start time lost",
    ),
    (
        "trajectory.py",
        '    if f"{positions}_ok" in replica:',
        "    if False:",
        "XTC: gaps written as positions",
    ),
    (
        "trajectory.py",
        "                if not all((np.abs(b) < FAR).all() for b in (block, *rest)):",
        "                if False:",
        "XTC: NaN written as positions",
    ),
    (
        "trajectory.py",
        "for b in (block, *rest)):",
        "for b in (block,)):",
        "XTC: NaN written as a box",
    ),
    (
        "trajectory.py",
        "FAR = 8192 ",
        "FAR = 1e9 ",
        "XTC: far positions garbled",
    ),
    (
        "trajectory.py",
        "    if np.abs(x).max() >= 1000:",
        "    if False:",
        "GRO: columns overflow",
    ),
    (
        "trajectory.py",
        "    order = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]",
        "    order = [(0, 0), (1, 1), (2, 2), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2)]",
        "GRO: box transposed",
    ),
    (
        "trajectory.py",
        "        if n == 0 and boxes is not None:",
        "        if n == 0:",
        "trajectory: no box, no import",
    ),
    (
        "trajectory.py",
        "            unwrap(atoms)(frame)",
        "            pass",
        "trajectory: molecules stay split",
    ),
    (
        "rawstore.py",
        "            ok = np.zeros(block.shape, bool)\n",
        "            ok = np.ones(block.shape, bool)\n",
        "series: absent rows read as zeros",
    ),
    (
        "rawstore.py",
        '            raise ValueError(\n                f"{group.path}/{name}: {int(bad.sum())}',
        '            print(\n                f"{group.path}/{name}: {int(bad.sum())}',
        "series: diverged run passes",
    ),
    ("rawstore.py", "        check_dimensions(group)\n", "", "groups: axes disagree"),
    (
        "rawstore.py",
        "every = int(np.gcd.reduce(np.diff(steps)))",
        "every = int(np.diff(steps)[-1])",
        "clock: a hole taken for the step",
    ),
    (
        "rawstore.py",
        "if len(rows) < (rows[-1] + 1) / 2:",
        "if False:",
        "clock: one wild stamp accepted",
    ),
    ("rawstore.py", "STRAY = 0.01 ", "STRAY = 0.2 ", "clock: late samples accepted"),
    (
        "rawstore.py",
        "STRAY = 0.01 ",
        "STRAY = 1e-9 ",
        "clock: accumulated rounding refused",
    ),
    (
        "rawstore.py",
        '    if times.dtype.kind != "f":\n',
        "    if True:\n",
        "clock: rounding of FP32 times ignored",
    ),
    (
        "windowpack.py",
        "trackfd=False",
        "trackfd=True",
        "maps: one open file per replica",
    ),
    (
        "windowpack.py",
        'if (axes := array.metadata.dimension_names) and axes[0] != "time":',
        "if False:",
        "packs: static array taken for a series",
    ),
    (
        "cf.py",
        "    ok = seen.notnull().values\n",
        "    ok = np.ones(x.shape, bool)\n",
        "CF: fill value read as data",
    ),
    (
        "cf.py",
        "values = seen.values if any(k in x.attrs for k in PACKING) else x.values",
        "values = x.values",
        "CF: packed values not unpacked",
    ),
    (
        "cf.py",
        '.dtype.kind not in "iuf":\n            raise',
        '.dtype.kind in "":\n            raise',
        "CF: gaps marked by text pass",
    ),
    (
        "cf.py",
        '    if dates and "t0" not in replica.attrs:',
        "    if False:",
        "CF: start time forgotten",
    ),
    (
        "cf.py",
        "in dataset.variables.items():\n        if ragged :=",
        "in ().__iter__():\n        if ragged :=",
        "CF: ragged series joined",
    ),
    (
        "cf.py",
        "            if out := int(",
        "            if out := 0 * int(",
        "CF: invalid values pass",
    ),
    (
        "cf.py",
        '    numeric -= {dataset[time].attrs.get("bounds")}\n',
        "",
        "CF: time bounds taken for a signal",
    ),
    (
        "cf.py",
        '    masks = {f"{k}_ok" for k in series} &',
        "    masks = set() &",
        "CF: our own masks ignored",
    ),
    (
        "cf.py",
        '        replica.update_attributes({"t0_since": EPOCH})\n',
        "        pass\n",
        "CF: dates lose their origin",
    ),
    (
        "cf.py",
        '(steps + node.attrs.get("offset", 0))',
        "steps",
        "CF: view loses its offset",
    ),
    (
        "cf.py",
        '        rounding *= PICOSECONDS[unit] / PICOSECONDS["s"]\n',
        "",
        "CF: rounding in the wrong unit",
    ),
    (
        "hdf5.py",
        "    if (x.is_virtual or not whole) and (",
        "    if False and (",
        "HDF5: unwritten parts read as zeros",
    ),
    (
        "hdf5.py",
        "x.is_virtual or not whole",
        "not whole",
        "HDF5: lost source file read as zeros",
    ),
    (
        "hdf5.py",
        "values = x[start + lo : start + hi]",
        "values = x[lo:hi]",
        "HDF5: wrong episode",
    ),
    (
        "hdf5.py",
        "    if len(set(lengths.values())) != 1:",
        "    if False:",
        "HDF5: lengths differ",
    ),
    (
        "episodes.py",
        "or (frame != np.arange(len(frame))).any()",
        "",
        "LeRobot: frames out of order",
    ),
    (
        "episodes.py",
        "if (off := np.abs(stamps - frame / fps).max()) > allowed:",
        "if (off := 0.0) > allowed:",
        "LeRobot: time stamps ignored",
    ),
    (
        "episodes.py",
        '        if f.read() != b"PAR1":',
        "        if False:",
        "LeRobot: cut file not named",
    ),
    (
        "episodes.py",
        "    if (task != task[0]).any():",
        "    if False:",
        "LeRobot: change of task lost",
    ),
    (
        "episodes.py",
        "len(column) != rows * prod(shape)",
        "False",
        "LeRobot: ragged rows",
    ),
    (
        "episodes.py",
        'storage not in (None, "lerobot")',
        "False",
        "LeRobot: other storage",
    ),
]


def outcome(fault):
    file, old, new, label = fault
    text = (ROOT / file).read_text()
    if text.count(old) != 1:
        return f"  ERROR   {label}: its text occurs {text.count(old)} times"
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "copy"
        shutil.copytree(ROOT, copy)
        (copy / file).write_text(text.replace(old, new))
        env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
        env["PATH"] = "/usr/bin:/bin"  # the tests must do without GROMACS and PLUMED
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-qx", "-p", "no:cacheprovider"],
            cwd=copy,
            env=env | {"PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
        )
    failed = [x for x in run.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))]
    if run.returncode == 0:
        return f"  MISSED  {label}"
    return f"  caught  {label}: {failed[0].split('::')[1].split(' - ')[0]}"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--jobs", type=int, default=2)
parser.add_argument("--match", default="", help="only faults whose label has this")
args = parser.parse_args()
FAULTS = [fault for fault in FAULTS if args.match in fault[3]]
print(f"{len(FAULTS)} faults, each in a fresh copy")
with ThreadPoolExecutor(args.jobs) as pool:
    for line in pool.map(outcome, FAULTS):
        print(line, flush=True)
