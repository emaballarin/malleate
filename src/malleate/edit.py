"""Make new replicas from finished ones: cut or copy them, and derive variables.

Raw is written once, so nothing here changes a sealed array. `cut` writes new replicas,
and `derive` adds an array beside those it was computed from. Both read through the
seals, so damage is not passed on, and both note what they started from.
"""

import hashlib
import json
import math
import operator
import os
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from contextlib import ExitStack
from itertools import accumulate
from itertools import pairwise
from pathlib import Path

import numpy as np
import zarr
from zarr.storage import LocalStore
from zarr.storage import StoreLike

from .rawstore import arrays
from .rawstore import ArrayWriter
from .rawstore import BLOCK
from .rawstore import check_dimensions
from .rawstore import mask_of
from .rawstore import members_of
from .rawstore import new_replica
from .rawstore import open_raw
from .rawstore import origins_of
from .rawstore import read_blocks
from .rawstore import run_of
from .rawstore import seal_of
from .rawstore import SeriesWriter
from .rawstore import shard_cuts
from .windowpack import check
from .windowpack import EXACT

ALIKE = 1e-3  # of what a channel varies: how closely a block and its half alone must agree
ROUNDING = 16  # units in the last place, on top
OWN = {"complete", "arrays"}  # attributes that every replica gets for itself
OF_THE_WHOLE = {"absent_rows"}  # attributes of a group that are false of a part of it


def fingerprint(replica: zarr.Group) -> str:
    """Return one digest for all arrays of a replica: their names and seals.

    Copies have the same one, wherever they are and however they are compressed.
    """
    root = len(replica.path) + 1 if replica.path else 0
    seals = {a.path[root:]: seal_of(a) for a in arrays(replica)}
    return hashlib.sha256(json.dumps(seals, sort_keys=True).encode()).hexdigest()


def is_series(array: zarr.Array) -> bool:
    """Tell arrays that change in time from those that do not, by their first axis."""
    names = array.metadata.dimension_names
    if not names:
        raise ValueError(f"{array.path}: its axes have no names, so it may or may not change in time")
    return names[0] == "time"


def clock_of(group: zarr.Group) -> tuple[int, int]:
    """Return the `every` and `offset` of a group."""
    every, offset = group.attrs.get("every", 1), group.attrs.get("offset", 0)
    if not (isinstance(every, int) and isinstance(offset, int) and every > 0 and offset >= 0):
        raise ValueError(f"{group.path}: every={every} and offset={offset} must be whole numbers of steps")
    return every, offset


def cut(
    replica: zarr.Group,
    raw: StoreLike | zarr.Group,
    pieces: Mapping[str, tuple[int, int | None]],
    *,
    portable: bool = False,
    replace_unfinished: bool = False,
) -> None:
    """Write pieces of a replica as new replicas, reading each array once.

    `pieces` maps new names to `(start, stop)` in base steps; `None` is the end. A piece
    keeps the times of its steps, through `t0`, and packs with the settings that suit the
    whole, which is why `start` must be a multiple of every group's `every`. Arrays that
    do not change in time are copied into each piece, and a group without a step in it is
    left out. `(0, None)` is a copy: same seals, same pack. `portable` writes codecs that
    other Zarr libraries read. `cut_from` notes the origin, unless a copy keeps its name.

    Pieces of one run are not independent. Leave steps out between two that go to
    different splits: several times the longest correlation time. See `families`.
    """
    replica = open_raw(replica)
    if not replica.attrs.get("complete"):
        raise ValueError(f"{replica.path} is unfinished")
    if lost := [path for path in replica.attrs.get("arrays", []) if path not in replica]:
        raise ValueError(f"{replica.path} has lost {lost}")
    check_dimensions(replica)
    # each array with its clock, or None if it does not change in time
    clocks = [(a, clock_of(parent_of(replica, a)) if is_series(a) else None) for a in arrays(replica)]
    series = [(a.shape[0], *clock) for a, clock in clocks if clock]
    if not series:
        raise ValueError(f"{replica.path} holds no time series")
    length = max(offset + (rows - 1) * every + 1 for rows, every, offset in series)
    common = math.lcm(*(every for _, every, _ in series))
    spans = {}
    for name, (start, stop) in pieces.items():
        start, stop = operator.index(start), length if stop is None else operator.index(stop)
        if not 0 <= start < stop <= length:
            raise ValueError(f"{name}: steps {start} to {stop} are not within the {length} of {replica.path}")
        if start % common:
            raise ValueError(
                f"{name} starts at step {start}: it must be a multiple of {common}, the clocks' common step"
            )
        spans[name] = start, stop

    groups = {path_in(replica, g): g for g in members_of(replica) if isinstance(g, zarr.Group)}
    name = name_of(replica)
    origin = {"replica": name, "run": run_of(replica) or name, "fingerprint": fingerprint(replica)}
    step = {k: replica.attrs[k] for k in ("dt", "dt_unit")}
    with ExitStack() as stack:
        targets = {}
        for name, (start, stop) in spans.items():
            piece = stack.enter_context(new_replica(raw, name, replace_unfinished=replace_unfinished, **step))
            whole = (start, stop) == (0, length)
            notes = notes_of_piece(replica, start, whole=whole)
            if "t0" in notes or start:
                notes["t0"] = notes.get("t0", 0.0) + start * notes["dt"]
            if not whole or name != replica.basename:
                notes["cut_from"] = origin | {"steps": [start, stop]}
            piece.update_attributes(notes)
            for path, group in groups.items():
                held = [
                    rows_within(a, clock, start, stop) for a, clock in clocks if a.path.startswith(f"{group.path}/")
                ]
                if not held or any(lo < hi for lo, hi in held):
                    piece.require_group(path).update_attributes(notes_of_piece(group, start, whole=whole))
            targets[name] = piece
        for array, clock in clocks:
            copy_array(array, clock, targets, spans, path_in(replica, array), portable=portable)


def families(root: zarr.Group) -> Callable[[str], str]:
    """Tell which run each replica of a store comes from, for `draw_splits`.

    Pieces, and pieces of pieces, belong to the run that they were cut from, and so does the
    run itself. Runs that continue one another are one, under the name of the first part.
    """
    leads = {}

    def first(name: str) -> str:
        """Follow the notes from one name to the next, and shorten the way."""
        while leads.setdefault(name, name) != name:
            leads[name] = name = leads[leads[name]]
        return name

    names = {name: origins_of(g) for name, g in sorted(open_raw(root).groups())}  # the same whatever the order
    for name, origins in names.items():
        for origin in origins:
            leads[first(name)] = first(origin)
    return {name: first(name) for name in names}.__getitem__


def path_in(replica: zarr.Group, node: zarr.Group | zarr.Array) -> str:
    """Return the path of a node below its replica."""
    return node.path[len(replica.path) :].lstrip("/")


def parent_of(replica: zarr.Group, array: zarr.Array) -> zarr.Group:
    """Return the group that holds an array: its clock."""
    parent = path_in(replica, array).rpartition("/")[0]
    return replica[parent] if parent else replica


def notes_of_piece(node: zarr.Group, start: int, *, whole: bool) -> dict[str, object]:
    """Return the attributes that a replica, or a group, hands to a piece starting at a step."""
    notes = {k: v for k, v in node.attrs.asdict().items() if k not in OWN and (whole or k not in OF_THE_WHOLE)}
    if "offset" in notes:
        every, offset = clock_of(node)
        notes["offset"] = offset - start if offset >= start else offset % every
    return notes


def rows_within(array: zarr.Array, clock: tuple[int, int] | None, start: int, stop: int) -> tuple[int, int]:
    """Return the first row of an array from step `start` on, and that from `stop` on."""
    if clock is None:
        return 0, array.shape[0]
    every, offset = clock
    lo, hi = (min(max(0, -((offset - step) // every)), array.shape[0]) for step in (start, stop))
    return lo, hi


def copy_array(
    array: zarr.Array,
    clock: tuple[int, int] | None,
    targets: Mapping[str, zarr.Group],
    spans: Mapping[str, tuple[int, int]],
    path: str,
    *,
    portable: bool,
) -> None:
    """Copy the rows of one array that fall in each span, in one pass checked by its seal."""
    parent, _, leaf = path.rpartition("/")
    notes = {k: v for k, v in array.attrs.asdict().items() if k != "sha256"}
    rows = {name: rows_within(array, clock, *span) for name, span in spans.items()}
    writers = {}
    cuts = shard_cuts(array)
    for (a, b), block in zip(pairwise(cuts), read_blocks(array, cuts), strict=True):
        for name, (lo, hi) in rows.items():
            if max(a, lo) >= min(b, hi):
                continue
            if name not in writers:  # opened late and closed early: each holds up to a shard
                group = targets[name][parent] if parent else targets[name]
                shape, names = (hi - lo, *array.shape[1:]), array.metadata.dimension_names
                writers[name] = ArrayWriter(group, leaf, shape, array.dtype, notes, names, portable=portable)
            writers[name].append(block[max(a, lo) - a : min(b, hi) - a])
            if hi <= b:
                writers.pop(name).close()


def derive(
    replica: zarr.Group,
    name: str,
    function: Callable[..., np.ndarray],
    inputs: Sequence[str],
    *,
    dimensions: Sequence[str] | None = None,
    replace_unfinished: bool = False,
    **attributes: object,
) -> zarr.Array:
    """Add a variable computed from others on the same clock, and return it.

    `function` gets one array per input, time first, and returns one with as many steps.
    It sees a block of steps at a time, so each step may depend on that step only. The
    first and the last block are checked for it, which finds most functions that mix steps,
    but not one whose mixing has no effect there. Its result is stored in the dtype it has.
    Units, `reduce` and the like go in `attributes`, and what it was computed from is noted.

    Missing readings reach `function` as NaN. In floating-point results, NaN marks a gap,
    allowed only at steps where a reading is missing. Other results are gaps at every such
    step, because a comparison with NaN is false and would pass for a reading. Beware of
    comparisons inside a floating-point result, such as a fraction of contacts.
    """
    parent, _, leaf = name.rpartition("/")
    if not parent or not leaf:
        raise ValueError(f"{name!r}: name a group and a variable in it")
    handle, replica = replica, open_raw(replica)
    clear_unfinished(replica, name, replace_unfinished=replace_unfinished)
    clock, steps = shared_clock(replica, inputs)
    created = next((p for p in accumulate(parent.split("/"), "{}/{}".format) if p not in replica), None)
    group = open_raw(replica[parent]) if created is None else replica.create_group(parent, attributes=clock)
    if clock_of(group) != tuple(clock.values()):
        raise ValueError(f"{name}: {parent} runs on another clock than {list(inputs)}, name another group")

    origin = {"derived_from": {v: seal_of(replica[v]) for v in inputs}}
    masked, listed = f"{name}_ok", {*reopened(replica).attrs.get("arrays", [])}
    try:
        writer, seen = None, 0
        for blocks, whole in read_together(replica, inputs, steps):
            seen, half, probes = seen + len(whole), len(whole) // 2, None
            if writer is None or seen == steps:  # before the function sees the block, which it may change
                parts = other_blocks(blocks, half, alone=writer is None)
                probes = [np.array(function(*part)) for part in parts]  # a copy: it may reuse its output
                varies = max((float(spread_of(b).max()) for b in blocks if b.size > len(b)), default=0.0)
            y = np.asarray(function(*blocks))
            if y.shape[:1] != whole.shape:
                raise ValueError(f"{name}: the function returned shape {y.shape} for {len(whole)} steps")
            if probes:
                check_steps_alone(name, y, half, probes, varies)
            if writer is None:
                same = y.shape[1:] == blocks[0].shape[1:]
                names = dimensions or (replica[inputs[0]].metadata.dimension_names if same else None)
                writer = SeriesWriter(group, leaf, (steps, *y.shape[1:]), y.dtype, attributes | origin, names)
                check_dimensions(group)
            wide = whole.reshape(whole.shape + (1,) * (y.ndim - 1))
            ok = np.broadcast_to(wide, y.shape) if y.dtype.kind not in "fc" else ~np.isnan(y) | wide
            writer.append(y, None if whole.all() else ok)
        with_mask = writer.mask is not None  # listed before they are sealed, and an earlier mask no more
        list_arrays(handle, add={name, masked} if with_mask else {name}, remove=set() if with_mask else {masked})
        return writer.close()
    except BaseException:
        for leftover in (leaf, f"{leaf}_ok"):
            if leftover in group:
                del group[leftover]
        if created is not None:
            del replica[created]
        list_arrays(handle, remove={name, masked} - listed)  # what was lost before is still missing
        raise


def reopened(replica: zarr.Group) -> zarr.Group:
    """Open a replica once more, with the attributes that are stored now."""
    return zarr.open_group(replica.store, path=replica.path, mode="r+", use_consolidated=False)


def list_arrays(
    replica: zarr.Group, add: AbstractSet[str] = frozenset(), remove: AbstractSet[str] = frozenset()
) -> None:
    """Keep the list of what a finished replica holds, by which `verify` misses what is gone.

    It is read again first, and nothing else that this handle remembers is written: another
    handle may have changed the attributes since it was opened.
    """
    now = reopened(replica)
    if "arrays" in now.attrs:
        held = sorted({*now.attrs["arrays"], *add} - remove)
        if held != now.attrs["arrays"]:
            now.update_attributes({"arrays": held})
        replica.metadata.attributes["arrays"] = held


def clear_unfinished(replica: zarr.Group, name: str, *, replace_unfinished: bool) -> None:
    """Refuse a name that is taken, unless a killed run left it and it may be replaced."""
    found = [replica[n] for n in (name, f"{name}_ok") if n in replica]
    if not found:
        return
    if all(isinstance(a, zarr.Array) and "sha256" in a.attrs for a in found) or not isinstance(found[0], zarr.Array):
        raise FileExistsError(f"{name} is already in {replica.path}")
    if not replace_unfinished:
        raise FileExistsError(f"{name} is unfinished: pass replace_unfinished")
    for array in found:
        del replica[path_in(replica, array)]
    list_arrays(replica, remove={name, f"{name}_ok"})


def shared_clock(replica: zarr.Group, variables: Sequence[str]) -> tuple[dict[str, int], int]:
    """Return the clock and the number of steps that variables have in common, or raise."""
    if not variables:
        raise ValueError("no input variables")
    found = {(clock_of(parent_of(replica, replica[v])), replica[v].shape[0]) for v in variables}
    if len(found) != 1 or not all(is_series(replica[v]) for v in variables):
        raise ValueError(f"{list(variables)} do not share a clock: pack them on one first")
    (((every, offset), steps),) = found
    return {"every": every, "offset": offset}, steps


def read_together(
    replica: zarr.Group, variables: Sequence[str], steps: int
) -> Iterator[tuple[list[np.ndarray], np.ndarray]]:
    """Yield blocks of several variables, NaN where missing, and which steps are complete.

    The seals are compared once the last block was used.
    """
    sources = [[a for a in (replica[v], mask_of(replica, v)) if a is not None] for v in variables]
    row = max(math.prod(a.shape[1:]) * a.dtype.itemsize for a, *_ in sources)
    size = max(4, BLOCK // row)  # fewer steps could not tell a function that mixes them
    cuts = [*range(0, steps, size), steps]
    readers = [[read_blocks(a, cuts) for a in source] for source in sources]
    for lo, parts in zip(cuts, zip(*(zip(*r, strict=True) for r in readers), strict=True)):
        blocks, whole = [], np.ones(len(parts[0][0]), bool)
        for (array, *_), (x, *masks) in zip(sources, parts, strict=True):
            ok = check(x, masks, array, lo, EXACT if masks else 2**64)
            if ok is not None and not ok.all():
                whole &= ok.reshape(len(ok), -1).all(1)
            blocks.append(
                x if ok is None else np.where(ok, x, x.dtype.type(np.nan) if x.dtype.kind in "fc" else np.nan)
            )
        yield blocks, whole


def spread_of(x: np.ndarray) -> np.ndarray:
    """Return how far each channel gets from its mean over the steps, in FP64: FP16 cannot hold a sum."""
    some = np.isfinite(x)
    x = np.where(some, x, 0).astype(np.result_type(x, "f8"))
    return np.abs(np.where(some, x - x.sum(0) / np.maximum(some.sum(0), 1), 0)).max(0, initial=0)


def other_blocks(blocks: Sequence[np.ndarray], half: int, *, alone: bool) -> Iterator[list[np.ndarray]]:
    """Yield copies of a block to try a function on.

    First the block itself, then with other steps in its first half and in its second, then
    its second half alone, if asked for.
    """
    steps = np.arange(len(blocks[0]))
    yield [b.copy() for b in blocks]
    for changed, taken in ((steps[:half], steps[half:]), (steps[half:], steps[:half])):
        place = steps.copy()
        if len(taken):
            place[changed] = np.resize(taken[::-1], len(changed))
        yield [b[place] for b in blocks]
    if alone:
        yield [b[half:].copy() for b in blocks]


def agree(one: np.ndarray, other: np.ndarray, noise: np.ndarray | float, varies: float | None = None) -> bool:
    """Tell whether two results for the same steps are the same but for rounding.

    In blocks of one shape, a step is rounded alike whatever its neighbours hold: one unit in
    the last place of the channel's largest number is ample, and some of the `noise` between
    two calls on one block, as of sums on a GPU. In blocks of two shapes a sum may be taken in
    another order. Then `varies`, how far the inputs vary, tells how much sums that cancel may
    differ, and a small part of what the channel varies is let through as well.
    """
    if one.shape != other.shape or other.dtype.kind not in "fc":
        return np.array_equal(one, other)
    some, eps = np.isfinite(other), np.finfo(other.dtype).eps
    allowed = eps * np.abs(np.where(some, other, 0)).max(0, initial=0).astype("f8")
    if varies is not None:
        allowed = ROUNDING * (allowed + min(eps, np.finfo("f4").eps) * varies) + ALIKE * spread_of(other)
    return np.array_equal(some, np.isfinite(one)) and bool((apart(one, other) <= allowed + ROUNDING * noise).all())


def apart(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Return how far two results are from one another, in FP64, and 0 where either is missing."""
    both = np.isfinite(one) & np.isfinite(other)
    return np.abs(np.where(both, one, 0).astype(np.result_type(other, "f8")) - np.where(both, other, 0))


def check_steps_alone(name: str, y: np.ndarray, half: int, probes: Sequence[np.ndarray], varies: float) -> None:
    """Refuse a function whose steps depend on their neighbours: its result would depend on the blocks.

    `y` is the result for a block, and `probes` are those for `other_blocks`. Other steps in
    one half must leave the results for the other as they are, and so must their absence.
    """
    again, early, late, *alone = probes
    good = again.shape == early.shape == late.shape == y.shape
    if good:
        noise = apart(again, y).max(0, initial=0) if y.dtype.kind in "fc" else 0.0
        good = agree(early[half:], y[half:], noise) and agree(late[:half], y[:half], noise)
        good = good and all(agree(part, y[half:], noise, varies) for part in alone)
    if not good:
        raise ValueError(
            f"{name}: steps depend on their neighbours, so the result would depend on how it is read. "
            "Or it rounds coarsely, as a sum of very many numbers does: compute it in FP64"
        )


def name_of(replica: zarr.Group) -> str:
    """Return the name of a replica, also if it was opened as a store of its own."""
    if replica.basename:
        return replica.basename
    store = replica.store
    names = {str(getattr(store, "path", store)).rstrip("/").rpartition("/")[2].removesuffix(".zip")}
    if isinstance(store, LocalStore):  # a link has a name, and what it leads to another
        names = {Path(os.path.abspath(store.root)).name, store.root.resolve().name}
    if len(names) > 1 or names == {""}:
        raise ValueError(f"{store}: the replica's name is not clear {sorted(names)}: open it through its store")
    return names.pop()
