"""Write what does not change in time about the atoms of a replica."""

from collections.abc import Sequence

import numpy as np
import zarr

from .rawstore import write_array


def write_atoms(
    replica: zarr.Group,
    *,
    names: Sequence[str],
    resnames: Sequence[str],
    selection: str,
    bonds: np.ndarray,
    per_atom: dict[str, np.ndarray],
) -> None:
    """Write the group `topology`; bonds are pairs of positions among the stored atoms."""
    group = replica.create_group("topology")
    if len(bonds):
        write_array(group, "bonds", np.asarray(bonds), dimensions=("bond", "pair"))
    for name, values in per_atom.items():
        write_array(group, name, np.asarray(values), dimensions=("atom",))
    group.attrs.update({"names": [*names], "resnames": [*resnames], "selection": selection})
