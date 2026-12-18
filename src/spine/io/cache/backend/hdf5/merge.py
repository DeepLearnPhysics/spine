"""Consolidate private, ordered V2 fragments without deserializing events."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from .reader import inspect_stage_shard, read_source_entry_index


def _append_dataset(target: h5py.Dataset, source: h5py.Dataset) -> None:
    """Stream rows, rebasing each level of the V2 offset representation."""
    if target.dtype != source.dtype or target.shape[1:] != source.shape[1:]:
        raise ValueError(f"Incompatible fragment dataset {source.name}.")

    name = source.name.rsplit("/", 1)[-1]
    offsets = name in ("event_offsets", "element_offsets")
    # Each offset array starts at zero. Keep the existing terminal offset
    # once and add its value to all subsequent boundaries.
    first = int(offsets)
    base = int(target[-1]) if offsets else 0
    start = len(target) - first
    target.resize(start + len(source), axis=0)

    # Object rows contain absolute offsets into dtype-specific variable
    # pools. Fixed rows are copied before appending the corresponding pools.
    pools = {}
    for field in source.dtype.names or ():
        if field.startswith("_var_offsets_"):
            index = field.removeprefix("_var_offsets_")
            pools[field] = len(target.parent[f"variables/pool_{index}/values"])

    row_bytes = source.dtype.itemsize * int(np.prod(source.shape[1:]))
    chunk = max(1, (8 << 20) // row_bytes)
    for pos in range(first, len(source), chunk):
        rows = source[pos : pos + chunk]
        if offsets:
            rows += base
        for field, offset in pools.items():
            rows[field] += offset
        target[start + pos : start + pos + len(rows)] = rows


def _append_products(target: h5py.Group, source: h5py.Group) -> None:
    """Require matching product trees, including typed auxiliary products."""
    if set(target) != set(source) or dict(target.attrs) != dict(source.attrs):
        raise ValueError(f"Incompatible fragment schema at {source.name}.")
    # Process datasets before subgroups so variable pools still have their
    # original lengths when rebasing the fixed records.
    for name in sorted(source, key=lambda key: isinstance(source[key], h5py.Group)):
        item = source[name]
        if isinstance(item, h5py.Group):
            _append_products(target[name], item)
        else:
            _append_dataset(target[name], item)


def merge_fragments(paths: list[Path], destination: Path, stage: str) -> None:
    """Combine private shards in source order without copying the first shard.

    Parameters
    ----------
    paths : list of Path
        Closed fragment paths in increasing entry order, consumed on success.
    destination : Path
        Unpublished path inside the launch transaction.
    stage : str
        Cache stage common to every fragment.
    """
    paths[0].rename(destination)
    if len(paths) == 1:
        return

    reference, _ = inspect_stage_shard(str(destination), stage)
    previous = -1
    for path in [destination, *paths[1:]]:
        source, _ = inspect_stage_shard(str(path), stage)
        axis = read_source_entry_index(str(path), stage)
        if (
            source.id != reference.id
            or len(axis) != source.num_entries
            or not len(axis)
            or axis[0] <= previous
            or np.any(np.diff(axis) <= 0)
        ):
            raise ValueError(
                "Cache fragments have inconsistent source identity or entry order."
            )
        previous = int(axis[-1])

    with h5py.File(destination, "r+") as output:
        target = output["stages"][stage]
        target["info"].attrs["complete"] = False
        for path in paths[1:]:
            with h5py.File(path, "r") as fragment:
                source_group = fragment["stages"][stage]
                _append_products(target["products"], source_group["products"])
                events = target["events"]
                start = len(events)
                stop = start + len(source_group["events"])
                events.resize(stop, axis=0)
                events[start:] = np.arange(start, stop, dtype=np.int64)
            path.unlink()
        target["info"].attrs["complete"] = True
