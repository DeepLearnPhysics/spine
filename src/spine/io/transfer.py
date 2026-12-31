"""Worker-local serialization of large event particle lists."""

from __future__ import annotations

from multiprocessing.reduction import ForkingPickler
from typing import Any

import numpy as np

from spine.data import ObjectListData
from spine.data.larcv.particle import Particle


def enable_particle_transfer() -> None:
    """Register compact particle serialization in the current loader worker.

    This applies only to multiprocessing queues. Ordinary pickle files and
    dataset storage use their existing representations.
    """
    ForkingPickler.register(ObjectListData, _reduce_particles)


def _reduce_particles(objects: ObjectListData) -> tuple:
    """Pack homogeneous particle lists by field for multiprocessing.

    Parameters
    ----------
    objects : ObjectListData
        Event product supplied by the collator.

    Returns
    -------
    tuple
        Reconstruction function and arguments, or the ordinary list reduction
        for small products, repeated objects and nonuniform fields.
    """
    # Avoid column packing overhead for short lists and other product types.
    if len(objects) < 128 or type(objects[0]) is not Particle:
        return objects.__reduce_ex__(4)

    names = tuple(vars(objects[0]))
    if any(type(obj) is not Particle or tuple(vars(obj)) != names for obj in objects):
        return objects.__reduce_ex__(4)
    if len(set(map(id, objects))) != len(objects):
        return objects.__reduce_ex__(4)

    # Keep scalar types intact. The main saving is replacing hundreds of
    # thousands of separately pickled short vectors with a few dense arrays.
    columns = []
    offsets = None
    for name, values in zip(names, zip(*(vars(obj).values() for obj in objects))):
        first = values[0]
        if isinstance(first, np.ndarray):
            if any(
                type(v) is not np.ndarray or v.ndim != 1 or v.dtype != first.dtype
                for v in values
            ):
                return objects.__reduce_ex__(4)

            if name == "children_id":
                offsets = np.cumsum([0, *map(len, values)], dtype=np.int64)
                values = np.concatenate(values)
            else:
                if any(v.shape != first.shape for v in values):
                    return objects.__reduce_ex__(4)
                values = np.asarray(values)

        columns.append(values)

    return _restore_particles, (vars(objects), names, columns, offsets)


def _restore_particles(
    state: dict[str, Any],
    names: tuple[str, ...],
    columns: list[Any],
    offsets: np.ndarray | None,
) -> ObjectListData:
    """Reconstruct an event product from worker-supplied columns.

    Parameters
    ----------
    state : dict
        List metadata, including its default object and index shifts.
    names : tuple of str
        Particle attributes in their original order.
    columns : list
        Scalar sequences and vector matrices in particle order.
    offsets : np.ndarray, optional
        Boundaries of each particle's variable-length child ID array.

    Returns
    -------
    ObjectListData
        Event particles with disjoint views of each packed vector column.
    """
    if offsets is not None:
        index = names.index("children_id")
        flat = columns[index]
        columns[index] = (flat[a:b] for a, b in zip(offsets[:-1], offsets[1:]))

    # As with ordinary unpickling, restore cached metadata through __setstate__
    # without running dataclass initialization or casting the original arrays.
    objects = ObjectListData.__new__(ObjectListData)
    vars(objects).update(state)
    for row in zip(*columns):
        particle = Particle.__new__(Particle)
        particle.__setstate__(dict(zip(names, row)))
        objects.append(particle)

    return objects
