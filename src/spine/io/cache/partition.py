"""Contiguous entry ownership for distributed cache inference."""

from __future__ import annotations

import glob
import json
import uuid
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from itertools import accumulate
from typing import Any

import numpy as np

from spine.config.factory import resolve_module_provider

from ..dataset.mixed import ENTRY_SELECTION_KEYS
from ..factories import dataset_factory, reader_factory, writer_factory
from ..read.base import ReaderBase
from .backend.hdf5.common import source_id
from .backend.hdf5.merge import merge_fragments
from .backend.hdf5.reader import inspect_stage_shard
from .repository import CacheRepository


class IdleCacheRank(Exception):
    """This rank owns no sources and must not open a cache transaction."""


def is_cache_writer(writer: Mapping[str, Any] | None) -> bool:
    """Recognize cache writers before constructing any I/O resources.

    Parameters
    ----------
    writer : mapping or None
        Output configuration from the I/O block.

    Returns
    -------
    bool
        Whether the configured provider is the cache writer.
    """
    return writer is not None and resolve_module_provider(
        writer, warn_deprecated=False
    ) in ("cache", "CacheWriter")


def _options(block: dict) -> dict:
    """Locate inline or nested component options."""
    return block.get("config", block)


def validate_cache_pass(
    loader: Mapping | None, iterations: int | None, epochs: float | None
) -> None:
    """Require one ordered, complete pass before registering or writing a stage.

    Parameters
    ----------
    loader : mapping or None
        Loader settings, omitted for direct reader or dataset input.
    iterations : int or None
        Negative for a complete pass, omitted for an epoch-based run.
    epochs : float or None
        Exactly one for an epoch-based run, otherwise omitted.

    Raises
    ------
    ValueError
        If workers could reorder, repeat or skip entries.
    """
    if not (
        (iterations is not None and iterations < 0 and epochs is None)
        or (iterations is None and epochs == 1)
    ):
        raise ValueError(
            "Distributed caching requires one complete pass over the inputs."
        )
    if loader and (
        loader.get("shuffle")
        or loader.get("drop_last")
        or loader.get("sampler") is not None
        or loader.get("batch_sampler") is not None
        or not loader.get("in_order", True)
        or loader.get("entry_list") is not None
    ):
        raise ValueError(
            "Distributed caching requires an ordered loader without sampling or dropping entries."
        )


@contextmanager
def begin_cache_launch(
    io: dict, world_size: int, dtype: str = "float32"
) -> Iterator[None]:
    """Plan a local launch and publish only complete source shards.

    Parameters
    ----------
    io : dict
        Private launch configuration shared with spawned workers.
    world_size : int
        Number of independent local inference workers.
    dtype : str, default "float32"
        Precision used to construct the primary dataset parsers.
    """
    writer = _options(io["writer"])
    data = io.get("loader", io).get("dataset") or io.get("reader", {})
    dataset = _options(data)
    path = writer.get("path") or _options(dataset.get("cache", dataset)).get("path")
    if not path or not writer.get("stage"):
        raise ValueError("Distributed caching requires a repository path and stage.")

    expected = _plan_sources(data, "reader" in io, dtype)
    counts = list(expected.values())

    # A scheduler owns the publication across all its tasks. A delayed task
    # must never re-register an old ID and retire a newer submission.
    standalone = not writer.get("parallel")
    if standalone:
        if writer.get("publication_id") is not None:
            raise ValueError("CacheWriter publication_id requires parallel=True.")
        writer.update(
            parallel=True, expected_sources=len(counts), publication_id=uuid.uuid4().hex
        )
        repository = CacheRepository(path, create=True)
        repository.begin_publication(writer["stage"], writer["publication_id"])

    # An aligned boundary needs no temporary storage or post-processing.
    active = min(world_size, sum(counts))
    split = any(_entry_range(counts, rank, world_size)[2] for rank in range(1, active))
    writer["path"] = path
    coordinator = writer_factory(io["writer"]) if split else None
    try:
        generation = coordinator.transaction.generation if split else None
        io["_cache_plan"] = {"counts": counts, "generation": generation}
        yield
        if coordinator is not None:
            _consolidate(coordinator, active, expected)
    finally:
        io.pop("_cache_plan", None)
        if coordinator is not None:
            coordinator.close()

    if standalone:
        stage = writer["stage"]
        result = repository.load().stages.get(stage)
        if (
            result is None
            or not result.complete
            or result.publication_id != writer["publication_id"]
        ):
            raise RuntimeError(
                f"Distributed cache stage '{stage}' did not finish publication."
            )


def _consolidate(writer, active: int, expected: dict[str, int]) -> None:
    """Check all workers and publish a single contribution for this task."""
    transaction = writer.transaction
    root = transaction.pending_path
    fragments = {key: [] for key in expected}
    totals = dict.fromkeys(expected, 0)
    for rank in range(active):
        folder = root / str(rank)
        metadata = folder / "dependencies.json"
        if not metadata.is_file():
            raise RuntimeError(f"Cache rank {rank} did not finish.")
        dependencies = json.loads(metadata.read_text(encoding="utf-8"))
        if rank and dependencies != transaction.dependencies:
            raise RuntimeError("Cache workers read different upstream generations.")
        transaction.dependencies = dependencies
        for path in folder.glob("*.h5"):
            record, _ = inspect_stage_shard(str(path), writer.stage)
            if record.id not in expected:
                raise ValueError("Unexpected source in distributed cache output.")
            totals[record.id] += record.num_entries
            fragments[record.id].append(path)

    if totals != expected:
        raise ValueError("Cache fragment counts do not match the planned sources.")
    for key, paths in fragments.items():
        transaction.touch()
        merge_fragments(paths, root / f"{key}.h5", writer.stage)
    writer.finalize()


def partition_cache(
    data: dict,
    writer: dict,
    rank: int,
    world_size: int,
    counts: list[int] | None = None,
    direct: bool = False,
) -> None:
    """Restrict one worker's private input configuration to its entry window.

    Parameters
    ----------
    data : dict
        Reader or dataset configuration. Mixed inputs project the cache child
        automatically from the primary reader's local files.
    writer : dict
        Shared cache writer configuration for this launch.
    rank : int
        Global worker index.
    world_size : int
        Number of independent inference workers.
    counts : list of int, optional
        Eligible source lengths supplied by the coordinating launcher.
    direct : bool, default False
        Whether the input is a reader rather than a dataset.
    """
    options = _options(writer)
    if not options.get("parallel"):
        raise ValueError(
            "Externally launched cache workers require parallel: true and a "
            "shared publication registered with spine-cache begin."
        )
    if counts is None:
        _plan_sources(data, direct)
    dataset = _options(data)
    source = _options(dataset.get("primary", dataset))
    key = "source_ids" if "source_ids" in source else "file_keys"
    sources = source[key]
    # An array task only sees its own part of the global source roster.
    expected = options.get("expected_sources")
    if expected is None or expected < len(sources):
        raise ValueError(
            "expected_sources must cover at least the task's source count."
        )
    if counts is None:
        # External ranks have no common parent to consolidate fragments.
        source[key] = sources[rank::world_size]
        if not source[key]:
            raise IdleCacheRank
        return

    first, stop, skip, length = _entry_range(counts, rank, world_size)
    source[key] = sources[first:stop]
    dataset.update(n_skip=skip, n_entry=length)


def _entry_range(
    counts: list[int], rank: int, world_size: int
) -> tuple[int, int, int, int]:
    """Map a balanced contiguous interval onto its minimal source window."""
    size, extra = divmod(sum(counts), world_size)
    start = rank * size + min(rank, extra)
    length = size + int(rank < extra)
    if not length:
        raise IdleCacheRank

    ends = list(accumulate(counts))
    first = bisect_right(ends, start)
    stop = bisect_left(ends, start + length) + 1
    skip = start - (ends[first - 1] if first else 0)
    return first, stop, skip, length


def _plan_sources(data: dict, direct: bool, dtype: str = "float32") -> dict[str, int]:
    """Use the reader's actual eligible axis without fetching event payloads."""
    # A mixed dataset follows its primary. Its cache projection is resolved
    # later by each worker, after restricting the primary file window.
    dataset = _options(data)
    source = _options(dataset.get("primary", dataset))
    for block in (dataset, source, _options(dataset.get("cache", {}))):
        if any(block.get(key) is not None for key in ENTRY_SELECTION_KEYS):
            raise ValueError(
                "Distributed caching requires whole sources; use entry_filter instead of entry slicing."
            )

    primary = dict(dataset.get("primary", data))
    if dataset.get("entry_filter"):
        _options(primary)["entry_filter"] = dataset["entry_filter"]
    if direct:
        reader = reader_factory(primary)
    else:
        reader = dataset_factory(primary, dtype=dtype).reader
    try:
        # File offsets and the eligible axis are sorted, including when a
        # filter removes every entry from a file.
        starts = np.searchsorted(reader.entry_index, reader.file_offsets)
        counts = np.diff(starts, append=len(reader)).tolist()
        if hasattr(reader, "source_ids"):
            ids = reader.source_ids
            source["source_ids"] = [key for key, count in zip(ids, counts) if count]
        else:
            ids = []
            paths = []
            for i, path in enumerate(reader.file_paths):
                info = reader.get_source_provenance(i, 0)
                ids.append(
                    source_id(
                        {
                            key.removeprefix("source_"): value
                            for key, value in info.items()
                        }
                    )
                )
                if counts[i]:
                    paths.append(
                        path if ReaderBase.is_remote_path(path) else glob.escape(path)
                    )
            source.pop("file_list", None)
            source.pop("limit_num_files", None)
            source["file_keys"] = paths
        if len(set(ids)) != len(ids):
            raise ValueError("Distributed caching requires unique source identities.")
        return {key: count for key, count in zip(ids, counts) if count}
    finally:
        if hasattr(reader, "close"):
            reader.close()
