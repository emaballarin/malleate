"""Record a simulator, a robot or an environment step by step, from Python."""

from collections.abc import Mapping
from types import TracebackType
from typing import Self

import numpy as np
import zarr

from .rawstore import SeriesWriter


class Recorder:
    """Collect one value per variable and step, and write them as series on one clock.

    Values are copied at once, because simulators hand out views of a state that moves
    on: a list of MuJoCo's `data.qpos` holds the last state many times over. They stay in
    memory until the end, unless the number of `steps` is known: then they are written as
    they come. Use it as a context inside `new_replica`:

    ```python
    with new_replica(raw, "lift-0001", dt=20, dt_unit="ms") as replica:
        with Recorder(replica, "signals") as log:
            for action in actions:
                log.add(qpos=data.qpos, action=action)
                mujoco.mj_step(model, data, nstep=10)
    ```

    Row i then holds a state and the action that follows it. A last state without an
    action needs a recorder of its own, on another group. `attributes` are given by
    variable. Names, shapes and dtypes are those of the first step, and may not change.
    """

    def __init__(
        self,
        replica: zarr.Group,
        group: str,
        *,
        every: int = 1,
        offset: int = 0,
        steps: int | None = None,
        attributes: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        """Create the group; `every` and `offset` are in base steps of the replica."""
        self.group = replica.create_group(group, attributes={"every": every, "offset": offset})
        self.steps, self.attributes = steps, attributes or {}
        self.kinds: dict[str, tuple[np.dtype, tuple[int, ...]]] = {}
        self.kept: dict[str, list[np.ndarray]] = {}
        self.writers: dict[str, SeriesWriter] = {}
        self.count = 0

    def add(self, **values: object) -> None:
        """Record one step."""
        found = {name: np.array(value) for name, value in values.items()}  # a copy
        kinds = {name: (x.dtype, x.shape) for name, x in found.items()}
        if not self.count:
            if unknown := set(self.attributes) - set(kinds):
                raise ValueError(f"{self.group.path}: attributes for {sorted(unknown)}, which are not recorded")
            self.kinds, self.kept = kinds, {name: [] for name in kinds}
            if self.steps is not None:
                self.writers = {name: self.writer(name, self.steps) for name in kinds}
        if kinds != self.kinds:
            changed = {k: (self.kinds.get(k), kinds.get(k)) for k in {*kinds, *self.kinds}}
            changed = {k: v for k, v in changed.items() if v[0] != v[1]}
            raise ValueError(f"{self.group.path}: step {self.count} differs from the first one: {changed}")
        for name, x in found.items():
            if self.writers:
                self.writers[name].append(x[None])
            else:
                self.kept[name].append(x)
        self.count += 1

    def writer(self, name: str, steps: int) -> SeriesWriter:
        """Open the series of one variable."""
        dtype, shape = self.kinds[name]
        return SeriesWriter(self.group, name, (steps, *shape), dtype, self.attributes.get(name))

    def close(self) -> None:
        """Write what is in memory, and seal the arrays."""
        if not self.count:
            raise ValueError(f"{self.group.path}: nothing was recorded")
        for name, kept in self.kept.items():
            writer = self.writers.get(name) or self.writer(name, self.count)
            if kept:
                writer.append(np.stack(kept))
            writer.close()

    def __enter__(self) -> Self:
        """Return the recorder."""
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, at: TracebackType | None) -> None:
        """Close it, unless the block failed: `new_replica` then removes everything."""
        if kind is None:
            self.close()
