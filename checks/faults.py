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
SOURCE = ROOT / "src/malleate"
FAULTS = [
    (
        "windowpack.py",
        '    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".partial")\n',
        '    name = str(path) + ".partial"\n    fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_TRUNC)\n',
        "review 1: shared temporary name",
    ),
    (
        "windowpack.py",
        '    facts = path.with_suffix(".json")\n    if not path.exists():\n',
        '    facts = path.with_suffix(".json")\n    if not (path.exists() and facts.exists()):\n        path.unlink(missing_ok=True)\n',
        "review 1: finished file replaced",
    ),
    (
        "windowpack.py",
        "            f.write(np.ascontiguousarray(y))\n",
        "            f.write(np.ascontiguousarray(y)) if lo else None\n",
        "first block not written",
    ),
    ("rawstore.py", "    if digest.hexdigest() != seal_of(array):\n", "    if False:\n", "review 4: seal not compared"),
    (
        "rawstore.py",
        '    return array.with_config({"read_missing_chunks": False})\n',
        "    return array\n",
        "review 4: missing chunk read as fill",
    ),
    (
        "windowpack.py",
        '        return hashlib.file_digest(f, "sha256").hexdigest()\n',
        "        return str(os.path.getsize(path))\n",
        "review 5: digest ignores contents",
    ),
    (
        "rawstore.py",
        "    if not (np.isfinite(dt) and dt > 0 and dt_unit):\n",
        "    if False:\n",
        "review 6: dt unchecked",
    ),
    (
        "windowpack.py",
        '            if e["dt_unit"] != self.dt_unit or not same:\n',
        "            if not same:\n",
        "review 7: units ignored",
    ),
    (
        "windowpack.py",
        "        out = np.where(out >= hi, lo, out)\n",
        "        pass\n",
        "review 8: upper end reachable",
    ),
    (
        "windowpack.py",
        "        y = lo + np.mod(np.arctan2(s, c) / scale, hi - lo)\n",
        "        y = np.mod(np.arctan2(s, c) / scale, hi - lo)\n",
        "review 8: range ignored",
    ),
    ("windowpack.py", "    if np.isinf(out).any():", "    if False:", "review 9: overflow passes"),
    (
        "windowpack.py",
        '    if x.dtype.kind in "iu" and (x.max() > limit or x.min() < -limit):\n',
        "    if False:\n",
        "review 9: integers rounded",
    ),
    (
        "windowpack.py",
        "        self.m2 += m2 + delta**2 * self.count * share\n",
        "        self.m2 += m2\n",
        "moments: merge term dropped",
    ),
    (
        "windowpack.py",
        "        self.count = total\n",
        "        self.count = total + 0 * count if False else count\n",
        "moments: count not merged",
    ),
    ("windowpack.py", "    if average > 1 and average % e:\n", "    if False:\n", "averaging across a slower clock"),
    (
        "windowpack.py",
        '    if unfinished := [r for r in names if not root[r].attrs.get("complete")]:\n',
        "    if unfinished := []:\n",
        "unfinished replica packed",
    ),
    (
        "windowpack.py",
        '        name: [seal_of(p["array"]), [seal_of(m) for m in p["masks"]]]\n        + [p[k] for k in ("begin", "size", "window", "rule")]\n',
        '        name: [seal_of(p["array"]), [seal_of(m) for m in p["masks"]]] + [p[k] for k in ("begin", "size", "rule")]\n',
        "key misses the averaging window",
    ),
    (
        "windowpack.py",
        '        name: [seal_of(p["array"]), [seal_of(m) for m in p["masks"]]]\n        + [p[k] for k in ("begin", "size", "window", "rule")]\n',
        '        name: [seal_of(p["array"]), []] + [p[k] for k in ("begin", "size", "window", "rule")]\n',
        "key misses the masks",
    ),
    (
        "windowpack.py",
        "    text = json.dumps([PACK_FORMAT, inputs, rest], sort_keys=True)\n",
        "    text = json.dumps([0, inputs, rest], sort_keys=True)\n",
        "key misses the format",
    ),
    (
        "windowpack.py",
        "        self.partial = self.padded or (masked and min_present < 1)\n",
        "        self.partial = masked and min_present < 1\n",
        "padding leaks NaN",
    ),
    (
        "windowpack.py",
        "        return Batch(x, ok, replica, self.offset + self.every * start)\n",
        "        return Batch(x, ok, replica, self.every * start)\n",
        "start ignores the offset",
    ),
    (
        "windowpack.py",
        "                rows = size * np.arange(n)[:, None] + np.arange(window)\n",
        "                rows = window * np.arange(n)[:, None] + np.arange(window)\n",
        "averages taken from the wrong steps",
    ),
    (
        "rawstore.py",
        "            self.digest.update(block)\n",
        "            self.digest.update(block[:1])\n",
        "seal covers part of the data",
    ),
    (
        "rawstore.py",
        "    except BaseException:\n        del root[name]\n",
        "    except BaseException:\n",
        "failed replica left behind",
    ),
    ("rawstore.py", "    if (gaps != gaps[0]).any():\n", "    if False:\n", "clock: irregular times pass"),
    ("rawstore.py", "    if (gaps < 1).any():\n", "    if False:\n", "clock: repeated times pass"),
    ("rawstore.py", "    if allowed.max() > dt / 4:\n", "    if False:\n", "clock: coarse times pass"),
    (
        "rawstore.py",
        '    return {"every": int(gaps[0]), "offset": int(steps[0])}\n',
        '    return {"every": int(gaps[0]), "offset": 0}\n',
        "clock: offset lost",
    ),
    (
        "rawstore.py",
        '    return {"every": every, "offset": int(steps[0])}, rows\n',
        '    return {"every": every, "offset": 0}, rows\n',
        "clock: offset of a recorder lost",
    ),
    ("trajectory.py", "            x[moved] = x[moved] - images[moved] @ box\n", "", "trajectory: jumps stay"),
    (
        "trajectory.py",
        "            before, former = fractions - images, box\n",
        "            before, former = fractions, box\n",
        "trajectory: images do not add up",
    ),
    (
        "trajectory.py",
        "    universe = mda.Universe(str(topology), str(trajectory), convert_units=False)\n",
        "    universe = mda.Universe(str(topology), str(trajectory), convert_units=True)\n",
        "trajectory: read in Angstrom",
    ),
    (
        "trajectory.py",
        "        if has != kept or (frame.dimensions is None) != (boxes is None):\n",
        "        if False and (frame.dimensions is None) != (boxes is None):\n",
        "trajectory: mixed frames pass",
    ),
    (
        "trajectory.py",
        "    whole = steps[0] % 2**32 + np.cumsum([0, *(np.diff(steps) % 2**32)])  # 32-bit counts\n",
        "    whole = steps[0] % 2**32 + np.cumsum([0, *(np.diff(steps))])  # 32-bit counts\n",
        "trajectory: step counter wraps",
    ),
    (
        "colvar.py",
        "            earlier = values[:, 0] < piece.values[0, 0]\n",
        "            earlier = np.ones(len(values), bool)\n",
        "COLVAR: restart keeps both rows",
    ),
    (
        "colvar.py",
        "split_restarts(data[:whole], source)",
        "split_restarts(data, source)",
        "COLVAR: cut line read as whole",
    ),
    (
        "colvar.py",
        '            notes |= {"range": ends, "reduce": "circular"}\n',
        "            pass\n",
        "COLVAR: periodic domain lost",
    ),
    (
        "colvar.py",
        '            frame.write_csv(f, separator=" ", include_header=False, null_value="NAN")\n',
        '            frame.write_csv(f, separator=" ", include_header=False, null_value="nan")\n',
        "COLVAR: gap that PLUMED cannot read",
    ),
    (
        "colvar.py",
        "            time = t0 + (offset + every * np.arange(lo, hi)) * dt\n",
        "            time = (offset + every * np.arange(lo, hi)) * dt\n",
        "COLVAR: start time lost",
    ),
    (
        "windowpack.py",
        "    bad = ~np.isfinite(x) if ok is None else ok & ~np.isfinite(x)\n",
        "    bad = np.zeros(1, bool) if ok is None else ok & ~np.isfinite(x)\n",
        "COLVAR: unmarked gap written",
    ),
    (
        "configs.py",
        "            if squash(key) in seen:\n",
        "            if key in seen:\n",
        "MDP: spellings hide a duplicate",
    ),
    (
        "configs.py",
        '            if re.search(r"[;\\n]", value):\n',
        "            if False:\n",
        "MDP: value breaks its line",
    ),
    (
        "configs.py",
        "    if msgspec.json.decode(msgspec.json.encode(config)) != data:\n",
        "    if False:\n",
        "JSON: unknown field dropped",
    ),
    (
        "configs.py",
        '        braces = re.search(r"[\\s{}]", value)\n',
        "        braces = False\n",
        "PLUMED: braces lost",
    ),
    (
        "configs.py",
        "        elif key.upper() in options:\n",
        "        elif False:\n",
        "PLUMED: duplicate keyword passes",
    ),
    (
        "configs.py",
        "        if twice := sorted({n for n in names if names.count(n) > 1}):\n",
        "        if twice := []:\n",
        "splits: overlap passes",
    ),
    (
        "rawstore.py",
        "    rounding = 1e-12 * np.abs(since) + 2 * np.spacing(np.abs(times))\n",
        "    rounding = 1e-9 * np.abs(times) + 2 * np.spacing(np.abs(times))\n",
        "clock: tolerance grows with the date",
    ),
    ("rawstore.py", "    since = times - t0\n", "    since = times\n", "clock: t0 ignored"),
    (
        "trajectory.py",
        "                    f.write(frame, box, int(steps[n]), float(times[n]), 1000.0)\n",
        "                    f.write(frame, box, int(steps[n]), float(times[n]), 100.0)\n",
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
        '    times = (replica.attrs.get("t0", 0.0) + index * replica.attrs["dt"]) * unit\n',
        '    times = index * replica.attrs["dt"] * unit\n',
        "XTC: start time lost",
    ),
    (
        "trajectory.py",
        "    if mask_of(replica, positions) is not None:\n",
        "    if False:\n",
        "XTC: gaps written as positions",
    ),
    (
        "trajectory.py",
        "                if not all((np.abs(b) < FAR).all() for b in (block, *rest)):\n",
        "                if False:\n",
        "XTC: NaN written as positions",
    ),
    (
        "trajectory.py",
        "                if not all((np.abs(b) < FAR).all() for b in (block, *rest)):\n",
        "                if not all((np.abs(b) < FAR).all() for b in (block,)):\n",
        "XTC: NaN written as a box",
    ),
    ("trajectory.py", "FAR = 999 ", "FAR = 1e9 ", "XTC: far positions garbled"),
    (
        "trajectory.py",
        "    order = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]\n",
        "    order = [(0, 0), (1, 1), (2, 2), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2)]\n",
        "GRO: box transposed",
    ),
    (
        "trajectory.py",
        "    if boxes is not None:\n        molecule, towards",
        "    if True:\n        molecule, towards",
        "trajectory: no box, no import",
    ),
    (
        "trajectory.py",
        "            images = whole_images(fractions, towards, ways)\n",
        "            images = np.zeros_like(fractions)\n",
        "trajectory: molecules stay split",
    ),
    (
        "rawstore.py",
        "            ok = np.zeros((hi - lo, *(shape[1:]",
        "            ok = np.ones((hi - lo, *(shape[1:]",
        "series: absent rows read as zeros",
    ),
    (
        "rawstore.py",
        "        if bad.any():\n            raise ValueError(\n",
        "        if bad.any():\n            print(\n",
        "series: diverged run passes",
    ),
    ("rawstore.py", "        check_dimensions(group)\n", "", "groups: axes disagree"),
    (
        "rawstore.py",
        "    every = int(np.gcd.reduce(np.diff(steps)))\n",
        "    every = int(np.diff(steps)[-1])\n",
        "clock: a hole taken for the step",
    ),
    ("rawstore.py", "    if len(rows) < (rows[-1] + 1) / 2:\n", "    if False:\n", "clock: one wild stamp accepted"),
    (
        "rawstore.py",
        "STRAY = 0.01  # of a step: how far a recorder's time stamp may be off\n",
        "STRAY = 0.2  # of a step: how far a recorder's time stamp may be off\n",
        "clock: late samples accepted",
    ),
    (
        "rawstore.py",
        "STRAY = 0.01  # of a step: how far a recorder's time stamp may be off\n",
        "STRAY = 1e-9  # of a step: how far a recorder's time stamp may be off\n",
        "clock: accumulated rounding refused",
    ),
    ("rawstore.py", '    if times.dtype.kind != "f":\n', "    if True:\n", "clock: rounding of FP32 times ignored"),
    (
        "windowpack.py",
        "        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ, trackfd=False)\n",
        "        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ, trackfd=True)\n",
        "maps: one open file per replica",
    ),
    (
        "windowpack.py",
        '    if (axes := array.metadata.dimension_names) and axes[0] != "time":\n',
        "    if False:\n",
        "packs: static array taken for a series",
    ),
    ("cf.py", "    ok = seen.notnull().values\n", "    ok = np.ones(x.shape, bool)\n", "CF: fill value read as data"),
    (
        "cf.py",
        "    values = seen.values if any(k in x.attrs for k in PACKING) else x.values\n",
        "    values = x.values\n",
        "CF: packed values not unpacked",
    ),
    (
        "cf.py",
        '            if marker.dtype.kind not in "iuf":\n',
        '            if marker.dtype.kind in "":\n',
        "CF: gaps marked by text pass",
    ),
    ("cf.py", '    if dates and "t0" not in replica.attrs:\n', "    if False:\n", "CF: start time forgotten"),
    (
        "cf.py",
        "    for name, x in dataset.variables.items():\n",
        "    for name, x in ().__iter__():\n",
        "CF: ragged series joined",
    ),
    (
        "cf.py",
        "        if out := int((ok & wrong(within, limit)).sum()):\n",
        "        if out := 0 * int((ok & wrong(within, limit)).sum()):\n",
        "CF: invalid values pass",
    ),
    (
        "cf.py",
        'for k in ("bounds", "climatology")}',
        'for k in ("climatology",)}',
        "CF: time bounds taken for a signal",
    ),
    (
        "cf.py",
        '    masks = {f"{k}_ok" for k in series} & {k for k in series if dataset[k].dtype == bool}\n',
        "    masks = set() & {k for k in series if dataset[k].dtype == bool}\n",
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
        '    times = clock.get("t0", 0.0) + (steps + node.attrs.get("offset", 0)) * clock["dt"]\n',
        '    times = clock.get("t0", 0.0) + steps * clock["dt"]\n',
        "CF: view loses its offset",
    ),
    ("cf.py", '        rounding *= PICOSECONDS[unit] / PICOSECONDS["s"]\n', "", "CF: rounding in the wrong unit"),
    (
        "hdf5.py",
        "    if (x.is_virtual or x.external or not whole) and not told:\n",
        "    if (x.is_virtual or x.external) and not told:\n",
        "HDF5: unwritten parts read as zeros",
    ),
    (
        "hdf5.py",
        "    if (x.is_virtual or x.external or not whole) and not told:\n",
        "    if (x.external or not whole) and not told:\n",
        "HDF5: lost source file read as zeros",
    ),
    (
        "hdf5.py",
        "            values = x[start + lo : start + hi]\n",
        "            values = x[lo:hi]\n",
        "HDF5: wrong episode",
    ),
    ("hdf5.py", "    if len(set(lengths.values())) != 1:\n", "    if False:\n", "HDF5: lengths differ"),
    (
        "episodes.py",
        "    if len(frame) != found.length or (frame != np.arange(len(frame))).any():\n",
        "    if len(frame) != found.length:\n",
        "LeRobot: frames out of order",
    ),
    (
        "episodes.py",
        "    if (off := np.abs(stamps - frame / fps).max()) > allowed:\n",
        "    if (off := 0.0) > allowed:\n",
        "LeRobot: time stamps ignored",
    ),
    ("episodes.py", '        if f.read() != b"PAR1":\n', "        if False:\n", "LeRobot: cut file not named"),
    ("episodes.py", "    if (task != task[0]).any():\n", "    if False:\n", "LeRobot: change of task lost"),
    (
        "episodes.py",
        "    if column.null_count() or len(column) != rows * prod(shape):\n",
        "    if column.null_count() or False:\n",
        "LeRobot: ragged rows",
    ),
    (
        "episodes.py",
        '    if version not in ("v2.0", "v2.1", "v3.0") or storage not in (None, "lerobot"):\n',
        '    if version not in ("v2.0", "v2.1", "v3.0") or False:\n',
        "LeRobot: other storage",
    ),
    (
        "edit.py",
        '        notes["offset"] = offset - start if offset >= start else offset % every\n',
        '        notes["offset"] = offset\n',
        "cut: offset not moved",
    ),
    (
        "edit.py",
        '                notes["t0"] = notes.get("t0", 0.0) + start * notes["dt"]\n',
        "                pass\n",
        "cut: times start over",
    ),
    (
        "edit.py",
        "    lo, hi = (min(max(0, -((offset - step) // every)), array.shape[0]) for step in (start, stop))\n",
        "    lo, hi = (min(max(0, (step - offset) // every), array.shape[0]) for step in (start, stop))\n",
        "cut: a row too early",
    ),
    (
        "edit.py",
        "block[max(a, lo) - a : min(b, hi) - a]",
        "block[: min(b, hi) - max(a, lo)]",
        "cut: rows from the start of the shard",
    ),
    ("edit.py", "        if start % common:\n", "        if False:\n", "cut: start between readings"),
    ("edit.py", '    if not replica.attrs.get("complete"):\n', "    if False:\n", "cut: unfinished replica"),
    ("edit.py", 'OF_THE_WHOLE = {"absent_rows"}', "OF_THE_WHOLE = set()", "cut: count of the whole kept"),
    (
        "edit.py",
        "np.broadcast_to(wide, y.shape) if y.dtype.kind not in",
        "np.isfinite(y) | wide if y.dtype.kind not in",
        "derive: comparison with a gap passes for a reading",
    ),
    ("edit.py", "else ~np.isnan(y) | wide\n", "else ~np.isnan(y)\n", "derive: diverged result taken for a gap"),
    (
        "edit.py",
        "                check_steps_alone(name, alone, y[half:])\n",
        "                pass\n",
        "derive: steps mixed",
    ),
    ("edit.py", "len(whole) // 2, None", "0, None", "derive: running sum passes"),
    (
        "edit.py",
        "function(*(b[half:].copy() for b in blocks))",
        "function(*(b[half:] for b in blocks))",
        "derive: function works in place",
    ),
    ("edit.py", "                del group[leftover]\n", "                pass\n", "derive: failed result left behind"),
    (
        "edit.py",
        "    if clock_of(group) != tuple(clock.values()):\n",
        "    if False:\n",
        "derive: result on another clock",
    ),
    ("edit.py", "                check_dimensions(group)\n", "", "derive: axes disagree"),
    ("edit.py", "    if not replace_unfinished:\n", "    if False:\n", "derive: unfinished array replaced silently"),
    ("edit.py", "attributes | origin", "attributes", "derive: origin lost"),
    ("record.py", "np.array(value)", "np.asarray(value)", "recorder: views kept"),
    ("record.py", "        if kinds != self.kinds:\n", "        if False:\n", "recorder: dtype changes"),
    (
        "record.py",
        "            if unknown := set(self.attributes) - set(kinds):\n",
        "            if unknown := set():\n",
        "recorder: attributes of nothing",
    ),
    (
        "dynamics.py",
        "        if n:\n            simulation.step(every)\n",
        "        simulation.step(every)\n",
        "OpenMM: first frame skipped",
    ),
    (
        "dynamics.py",
        "        if abs(now - due) > 1e-6 * step + every * np.spacing(now):\n",
        "        if False:\n",
        "OpenMM: step size changes",
    ),
    ("dynamics.py", '["behind"] = step / 2', '["behind"] = step', "OpenMM: velocities at the wrong time"),
    ("dynamics.py", "bonds[np.isin(bonds, chosen).all(1)]", "bonds", "OpenMM: bonds to atoms left out"),
    ("dynamics.py", 'unit.nanometer), "f4")[None])', 'unit.nanometer), "f4").T[None])', "OpenMM: box transposed"),
    (
        "configs.py",
        "families.setdefault(family(name), [])",
        "families.setdefault(name, [])",
        "splits: families divided",
    ),
    (
        "configs.py",
        "    for name in sorted(set(replicas)):\n",
        "    for name in replicas:\n",
        "splits: order of the names matters",
    ),
    ("rawstore.py", "        if bad := verify(copy):\n", "        if bad := {}:\n", "archive: damage kept"),
    (
        "rawstore.py",
        '            codecs = {"compressors": (shuffle, Crc32cCodec())}\n',
        '            codecs = {"compressors": (shuffle,)}\n',
        "portable: no checksum",
    ),
    ("rawstore.py", "                self.fill_mask(self.steps)\n", "", "series: mask starts late"),
    ("__main__.py", "    return bool(damaged)\n", "    return 0\n", "command line: damage reported as success"),
    (
        "rawstore.py",
        '    group.update_attributes({"arrays": held, "complete": True})\n',
        '    group.update_attributes({"complete": True})\n',
        "lost: arrays not listed",
    ),
    (
        "rawstore.py",
        "for path in held if path not in paths}",
        "for path in held if False}",
        "lost: missing array verifies",
    ),
    (
        "rawstore.py",
        '                bad[group.path] = "unfinished"\n',
        "                pass\n",
        "lost: unfinished replica verifies",
    ),
    (
        "rawstore.py",
        '        bad |= dict.fromkeys(sync(folders_in(node, known)), "files without a zarr.json")\n',
        "        pass\n",
        "lost: folder without metadata",
    ),
    ("rawstore.py", "        sync(place.delete_dir())\n", "", "leftovers of a killed deletion stay"),
    (
        "rawstore.py",
        "    elif not sync((place := root.store_path / name).is_empty()):\n",
        "    elif False:\n",
        "leftovers of a killed deletion unnoticed",
    ),
    ("rawstore.py", "if array.shards is not None and any(", "if False and any(", "seal: chunk lost inside a shard"),
    (
        "rawstore.py",
        '        names = dimensions or dimension_names(name, len(shape))\n        self.new_mask = lambda ndim: ArrayWriter(group, f"{name}_ok", shape[:ndim]',
        '        names = dimensions or dimension_names(name, len(shape))\n        self.new_mask = lambda ndim: ArrayWriter(group, f"{name}_ok", shape',
        "mask: axes of its own lost",
    ),
    (
        "rawstore.py",
        "    if unknown := {unit, own} - set(PICOSECONDS):\n",
        "    if unknown := set():\n",
        "clock: unknown unit",
    ),
    ("rawstore.py", '    if path in replica.attrs.get("arrays", []):\n', "    if False:\n", "lost: mask of integers"),
    (
        "windowpack.py",
        "    if both := small.keys() & big.keys():\n",
        "    if both := set():\n",
        "packs: name of a moment taken",
    ),
    (
        "windowpack.py",
        "for name, p in sorted(plans.items()):",
        "for name, p in plans.items():",
        "packs: file depends on the order",
    ),
    (
        "windowpack.py",
        'single = window == 1 or p["rule"].get("reduce") == "last"',
        "single = window == 1",
        "packs: last value rounded",
    ),
    ("windowpack.py", '    if array.dtype.kind == "c":\n', "    if False:\n", "packs: imaginary part lost"),
    (
        "windowpack.py",
        "math.ceil(min_block * x.shape[1] - 1e-9)",
        "math.ceil(min_block * x.shape[1])",
        "packs: fraction rounded up",
    ),
    ("windowpack.py", "sum(width.values()) - 1e-9)", "sum(width.values()))", "windows: fraction rounded up"),
    (
        "windowpack.py",
        "    if not 0 <= min_block <= 1 or dtype not in KINDS:\n",
        "    if False:\n",
        "packs: options unchecked",
    ),
    (
        "windowpack.py",
        "        never = total.count == 0\n",
        "        never = total.count < 0\n",
        "statistics: channel never read",
    ),
    (
        "windowpack.py",
        '        if index.dtype.kind not in "iu" and index.size:\n',
        "        if False:\n",
        "windows: mask taken for indices",
    ),
    (
        "windowpack.py",
        "table = None if usable.all() else valid_starts(",
        "table = None if usable.any() else valid_starts(",
        "windows: gaps ignored",
    ),
    (
        "windowpack.py",
        "        first = clock[1] + clock[0] * (lo + int(np.argwhere(bad)[0, 0]))\n",
        "        first = lo + int(np.argwhere(bad)[0, 0])\n",
        "messages: row for step",
    ),
    (
        "windowpack.py",
        "    if wrong := [m.path for m in masks if m.shape != array.shape[: m.ndim]]:\n",
        "    if wrong := []:\n",
        "packs: mask of another length",
    ),
    (
        "trajectory.py",
        "    if len(far := np.flatnonzero(rest > shortest / 2)):\n",
        "    if len(far := np.flatnonzero(rest > np.inf)):\n",
        "trajectory: nearest by rounding",
    ),
    ("trajectory.py", "before @ same_lattice(former, box)", "before", "trajectory: deformed box"),
    (
        "trajectory.py",
        "    shifts, furthest = nearest_images(mean / np.bincount(molecule)[:, None], box)\n    return shifts[molecule], furthest\n",
        "    shifts, furthest = nearest_images(whole - before, box)\n    return shifts, furthest\n",
        "trajectory: atoms choose for themselves",
    ),
    (
        "trajectory.py",
        "    return np.concatenate([bonds, np.stack([first[residue[alone]], alone], 1)])\n",
        "    return bonds\n",
        "trajectory: virtual sites left behind",
    ),
    (
        "trajectory.py",
        "        if len(bare := chosen[(first[chosen] < 0) & (np.bincount(residue)[chosen] > 1)]):\n",
        "        if len(bare := []):\n",
        "trajectory: bonds missing",
    ),
    ("trajectory.py", "        images = images + images[way]\n", "        pass\n", "trajectory: long molecules"),
    ("trajectory.py", "    exact = exact + start\n", "", "trajectory: start time ignored"),
    ("trajectory.py", '    if sources[-1].attrs.get("units") != "nm":\n', "    if False:\n", "XTC: unit of the box"),
    (
        "trajectory.py",
        '    (resids,) = read_blocks(topology["resids"], [0, len(x)])\n',
        '    resids = topology["resids"][:]\n',
        "GRO: residues unchecked",
    ),
    ("colvar.py", "    if ok is not None:\n", "    if False:\n", "COLVAR: gap in integers written as 0"),
    (
        "colvar.py",
        '                x = x.astype("u1") if x.dtype == bool else x',
        "                x = x",
        "COLVAR: true and false as words",
    ),
    (
        "colvar.py",
        "        if gaps is not None and gaps.any():\n",
        "        if False:\n",
        "COLVAR: gaps come back unmasked",
    ),
    (
        "colvar.py",
        '        gaps = np.isnan(values) & ~np.isnan(np.loadtxt(io.BytesIO(data.replace(b"NAN", b"0")), ndmin=2))\n',
        "        gaps = np.isnan(values)\n",
        "COLVAR: diverged result taken for a gap",
    ),
    (
        "colvar.py",
        '        if cut and not cut.startswith(b"#"):\n',
        "        if False:\n",
        "COLVAR: header on a cut line",
    ),
    (
        "configs.py",
        '    for line in text.split("\\n"):  #',
        "    for line in text.splitlines():  #",
        "PLUMED: line ends at a form feed",
    ),
    (
        "configs.py",
        "            if (key, value) != (spelling(key), value.strip()):\n",
        "            if False:\n",
        "MDP: other spelling kept",
    ),
    (
        "configs.py",
        "            if [*read_actions(render_action(action))] != [action]:\n",
        "            if False:\n",
        "PLUMED: comment inside a value",
    ),
    (
        "cf.py",
        "                    x.attrs[key] = marker.astype(x.dtype)\n",
        "                    pass\n",
        "CF: marker in FP64",
    ),
    ("cf.py", "    if unwritten is not None and (seen", "    if False and (seen", "CF: rows nobody wrote"),
    ("cf.py", "    if any(k in axis.attrs for k in PACKING):\n", "    if False:\n", "CF: packed times"),
    (
        "cf.py",
        "return mask.isel(part).set_dims(x.isel(part).sizes).values",
        "return np.broadcast_to(mask.isel(part).values.reshape(mask.isel(part).shape + (1,) * (x.ndim - mask.ndim)), x.isel(part).shape)",
        "CF: mask matched by place",
    ),
    ("cf.py", "        packed = np.rint((values - shift) / scale)\n", "        pass\n", "CF: limits of decoded data"),
    ("cf.py", '((sign == "u" and limit < 0) -', "(False -", "CF: unsigned limits"),
    (
        "cf.py",
        "            constants[name] = value if ok else None\n",
        "            constants[name] = x.values\n",
        "CF: single value left packed",
    ),
    ("cf.py", ' and " since " in str(variables[k].attrs.get("units"))}', " and False}", "CF: dates taken for numbers"),
    (
        "hdf5.py",
        'timed = arrays | ({"the times": source[time]} if time is not None else {})',
        "timed = arrays",
        "HDF5: times of another length",
    ),
    ("hdf5.py", "np.asarray(missing).astype(x.dtype)[()]", "np.asarray(missing)[()]", "HDF5: marker in FP64"),
    ("hdf5.py", "(x.is_virtual or x.external or not whole)", "(x.is_virtual or not whole)", "HDF5: external file"),
    ("hdf5.py", "    if missing is None and all(", "    if False and all(", "HDF5: killed run unsuspected"),
    (
        "episodes.py",
        "        if info.get(key, count) != count:\n",
        "        if False:\n",
        "LeRobot: metadata incomplete",
    ),
    ("episodes.py", "if n > 1}):\n", "if n > 9}):\n", "LeRobot: episode listed twice"),
    ("episodes.py", "(state.st_mtime_ns, state.st_size)", "(0, 0)", "LeRobot: old file from the cache"),
    (
        "episodes.py",
        "        if column.null_count() or (lengths != size).any():\n",
        "        if column.null_count():\n",
        "LeRobot: rows even out",
    ),
    ("episodes.py", "min(TOLERANCE, STRAY / fps)", "TOLERANCE", "LeRobot: fast recorder"),
    ("edit.py", " else offset % every\n", " else 0\n", "cut: remainder of an offset lost"),
    (
        "edit.py",
        '            if "t0" in notes or start:\n',
        '            if "t0" in notes:\n',
        "cut: no start time without one before",
    ),
    (
        "edit.py",
        '    run = replica.attrs.get("cut_from", {}).get("run", replica.basename)\n',
        "    run = replica.basename\n",
        "cut: piece of a piece forgets its run",
    ),
    (
        "edit.py",
        "            if not whole or name != replica.basename:\n",
        "            if not whole:\n",
        "cut: copy under another name has no origin",
    ),
    (
        "edit.py",
        "                if not held or any(lo < hi for lo, hi in held):\n",
        "                if True:\n",
        "cut: empty group kept",
    ),
    (
        "edit.py",
        "                alone = np.array(function(",
        "                alone = np.asarray(function(",
        "derive: output reused in the check",
    ),
    (
        "edit.py",
        "            if writer is None or seen == steps:",
        "            if writer is None:",
        "derive: last block unchecked",
    ),
    (
        "edit.py",
        "        spread = np.abs(np.where(some, y - middle, 0)).max(0, initial=0)\n",
        "        spread = np.abs(np.where(some, y, 0)).max(initial=0)\n",
        "derive: tolerance of the largest channel",
    ),
    ("edit.py", "else ~np.isnan(y) | wide\n", "else np.isfinite(y) | wide\n", "derive: infinity taken for a gap"),
    ("edit.py", "    size = max(4, BLOCK // row)", "    size = max(1, BLOCK // row)", "derive: blocks of one step"),
    (
        "edit.py",
        "replica.create_group(parent, attributes=clock)",
        "replica.create_group(parent)",
        "derive: new group without a clock",
    ),
    (
        "edit.py",
        '        held = sorted({*now.attrs["arrays"], *add} - {*remove})\n',
        '        held = sorted({*replica.attrs["arrays"], *add} - {*remove})\n',
        "derive: list of an older handle",
    ),
    (
        "edit.py",
        "            del replica[created]\n",
        "            del replica[parent]\n",
        "derive: failed group left behind",
    ),
    (
        "record.py",
        'attributes={"every": every, "offset": offset}',
        'attributes={"every": every, "offset": 0}',
        "recorder: offset lost",
    ),
    (
        "record.py",
        "            if not np.isfinite(x).all():\n",
        "            if False:\n",
        "recorder: runs on after a NaN",
    ),
    ("record.py", "        if every < 1 or offset < 0:\n", "        if False:\n", "recorder: clock unchecked"),
    ("dynamics.py", "1e-6 * step + every * np.spacing(now):", "1e-6 * step:", "OpenMM: rounding of the clock"),
    (
        "dynamics.py",
        "if abs(before - done * step) <= 1e-6 * step + done * np.spacing(before) else before",
        "if False else before",
        "OpenMM: long run cannot go on",
    ),
    ("dynamics.py", '    if clock["offset"]:\n', "    if False:\n", "OpenMM: start time not given"),
    (
        "dynamics.py",
        "    if isinstance(integrator, openmm.CompoundIntegrator):\n",
        "    if False:\n",
        "OpenMM: integrator inside another",
    ),
    (
        "dynamics.py",
        'energies = replica.create_group("energies", attributes=clock)',
        'energies = replica.create_group("energies")',
        "OpenMM: energies without a clock",
    ),
    (
        "configs.py",
        "max(1, round(f * len(families)))",
        "max(1, int(f * len(families)))",
        "splits: fractions rounded down",
    ),
    (
        "rawstore.py",
        "    return zarr.open_group(raw, mode=mode, use_consolidated=False)\n",
        "    return zarr.open_group(raw, mode=mode)\n",
        "store: consolidated metadata believed",
    ),
    ("rawstore.py", 'raw.rglob("*", recurse_symlinks=True)', 'raw.rglob("*")', "archive: links not followed"),
    (
        "trajectory.py",
        "    return change if abs(round(np.linalg.det(change))) == 1 else np.eye(3)\n",
        "    return change\n",
        "trajectory: box that shrinks",
    ),
    (
        "trajectory.py",
        "np.flatnonzero(np.isin(molecule, molecule[atoms.indices]))",
        "np.union1d(atoms.indices, towards[atoms.indices])",
        "trajectory: only selected atoms tell where a molecule is",
    ),
    (
        "trajectory.py",
        "        chosen = np.unique(atoms.resindices)\n",
        "        chosen = np.arange(len(universe.residues))\n",
        "trajectory: bonds of what is not selected",
    ),
    (
        "trajectory.py",
        "    told = [np.rint(start / lap) * lap, t0]\n",
        "    told = [np.rint(start / lap) * lap]\n",
        "trajectory: start of the replica not used",
    ),
    ("rawstore.py", 'if key.startswith(f"{path}/")]', "if key]", "verify: files behind fsspec taken for folders"),
    (
        "edit.py",
        '    if lost := [path for path in replica.attrs.get("arrays", []) if path not in replica]:\n',
        "    if lost := []:\n",
        "cut: lost array",
    ),
    (
        "colvar.py",
        "np.concatenate([gaps[earlier], piece.gaps])",
        "np.concatenate([gaps[earlier] & False, piece.gaps])",
        "COLVAR: gaps before a restart forgotten",
    ),
    ("cf.py", 'UNWRITTEN |= {"u4": 2**32 - 1, "u8": 2**64 - 2}\n', "", "CF: unsigned rows nobody wrote"),
    ("cf.py", '- (sign == "i" and limit >= 2 ** (bits - 1)))', "- False)", "CF: signed limits"),
    ("cf.py", "    seen = ok if shown is None else ok & shown\n", "    seen = ok\n", "CF: hidden values judged"),
    ("cf.py", '        elif values.dtype.kind == "f":\n', "        elif False:\n", "CF: limits to the last digit"),
    (
        "hdf5.py",
        "    return marker if held else None\n",
        "    return marker\n",
        "HDF5: marker that the dtype cannot hold",
    ),
    ("hdf5.py", 'x.dtype.kind not in "iuf"', "False", "HDF5: marker of booleans"),
    (
        "hdf5.py",
        "    if missing is not None and all(m is None for m in markers.values()):\n",
        "    if False:\n",
        "HDF5: marker that no array holds",
    ),
    (
        "cf.py",
        "    found = {**x.encoding, **x.attrs}\n",
        "    found = {**x.attrs}\n",
        "CF: packing of decoded data not noted",
    ),
]


def outcome(fault):
    file, old, new, label = fault
    text = (SOURCE / file).read_text()
    if text.count(old) != 1:
        return f"  ERROR   {label}: its text occurs {text.count(old)} times"
    try:
        compile(text.replace(old, new), file, "exec")
    except SyntaxError as error:
        return f"  ERROR   {label}: {error}"
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "copy"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        (copy / SOURCE.relative_to(ROOT) / file).write_text(text.replace(old, new))
        env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
        env["PATH"] = tmp  # the tests must do without GROMACS and PLUMED
        own = f"tests/test_{file}"  # the likeliest to notice go first
        tests = sorted((copy / "tests").glob("test_*.py"), key=lambda path: (not own.endswith(path.name), path))
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-x", "-p", "no:cacheprovider", *tests],
            cwd=copy,
            env=env | {"PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
        )
    failed = [x for x in run.stdout.splitlines() if x.startswith("FAILED")]
    if run.returncode == 0:
        return f"  MISSED  {label}"
    if not failed:
        return f"  BROKEN  {label}: no test failed, exit status {run.returncode}"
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
