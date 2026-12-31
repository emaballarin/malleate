"""Look at stores and packs, check them, and convert trajectories, from the shell."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import zarr

from .rawstore import archive
from .rawstore import arrays
from .rawstore import new_replica
from .rawstore import open_raw
from .rawstore import verify
from .windowpack import read_spec
from .windowpack import verify_pack


def is_pack(path: str) -> bool:
    """Tell a pack from a raw store."""
    return (Path(path) / "pack.json").exists()


def describe(root: zarr.Group) -> Iterator[str]:
    """Yield a line per replica, and one per series in it."""
    for name, replica in sorted(root.groups()):
        notes = replica.attrs
        if not notes.get("complete"):
            yield f"{name}  UNFINISHED"
            continue
        extra = {k: v for k, v in notes.asdict().items() if k not in {"dt", "dt_unit", "complete", "arrays"}}
        if isinstance(before := extra.get("continues"), dict):
            extra["continues"] = before.get("replica")
        about = ", ".join(f"{k}={v}" for k, v in extra.items() if isinstance(v, str | int | float))
        yield f"{name}  step {notes['dt']:g} {notes['dt_unit']}" + (f", {about}" if about else "")
        series = [a for a in arrays(replica) if (a.metadata.dimension_names or ("time",))[0] == "time"]
        paths = {a.path for a in series}
        for array in series:
            if array.dtype == bool and array.path.removesuffix("_ok") in paths - {array.path}:
                continue
            path = array.path[len(replica.path) + 1 :]
            every = replica[path.rpartition("/")[0]].attrs.get("every", 1)
            span = (array.shape[0] - 1) * every * notes["dt"]
            gaps = ", with gaps" if f"{array.path}_ok" in paths else ""
            unit = array.attrs.get("units", "no units")
            yield f"    {path}  {array.dtype} {array.shape}, every {every}, {span:g} {notes['dt_unit']}, {unit}{gaps}"


def show(args: argparse.Namespace) -> int:
    """List what a store or a pack holds."""
    if not is_pack(args.path):
        print("\n".join(describe(open_raw(args.path))) or "no replicas")
        return 0
    spec = read_spec(args.path)
    size = sum(e["bytes"] for e in spec["replicas"].values())
    settings = ", ".join(f"{k}={spec[k]}" for k in ("every", "offset", "average", "mask", "min_block"))
    print(
        f"{len(spec['replicas'])} replicas, {size / 2**20:.1f} MiB; {settings}\n"
        + "\n".join(f"{v}, {spec['dtype'][v]}" for v in spec["variables"])
    )
    return 0


def check(args: argparse.Namespace) -> int:
    """Compare a store with its seals, or a pack with its digests, which also caches it."""
    if is_pack(args.path):
        damaged, held = verify_pack(args.path), f"{len(read_spec(args.path)['replicas'])} replicas"
    else:
        root = open_raw(args.path)
        damaged = [f"{k}: {v}" for k, v in verify(root).items()]
        held = f"{len(arrays(root))} arrays in {len([*root.group_keys()])} replicas"
        if not arrays(root):
            damaged.append("the store is empty")
    print("\n".join(["damaged:", *damaged]) if damaged else f"{held}: everything matches")
    return bool(damaged)


def trajectory(args: argparse.Namespace) -> int:
    """Convert a GROMACS trajectory to a new replica."""
    from .trajectory import trajectory_to_raw  # needs MDAnalysis

    with new_replica(args.raw, args.replica, dt=args.dt, dt_unit="ps") as replica:
        trajectory_to_raw(args.topology, args.trajectory, replica, selection=args.selection, timestep=args.timestep)
    return 0


def bench(args: argparse.Namespace) -> int:
    """Time random batches from a pack: evicted from memory, with prefetch, and cached."""
    from .time_batches import time_pack

    options = {k: getattr(args, k) for k in ("n", "lag", "batch", "batches", "repeats")}
    time_pack(Path(args.path), args.seed, **options)
    return 0


def main() -> int:
    """Run the command named on the command line."""
    parser = argparse.ArgumentParser(prog="malleate", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    def add(name: str, run, *paths: str) -> argparse.ArgumentParser:
        """Add a command, described by the function that runs it."""
        command = commands.add_parser(name, help=run.__doc__, description=run.__doc__)
        command.set_defaults(run=run)
        for path in paths:
            command.add_argument(path)
        return command

    add("show", show, "path")
    add("verify", check, "path")
    add("archive", lambda args: print(archive(args.raw, args.target)) or 0, "raw", "target")
    convert = add("trajectory", trajectory, "raw", "replica", "topology", "trajectory")
    convert.add_argument("--dt", type=float, required=True, help="step of the replica, ps")
    convert.add_argument("--selection", default="protein")
    convert.add_argument("--timestep", type=float, help="MD step, ps, for exact times")
    timing = add("time", bench, "path")
    timing.add_argument("--seed", type=int, required=True)
    for name, default in (("n", 3), ("lag", 100), ("batch", 256), ("batches", 50), ("repeats", 3)):
        timing.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
