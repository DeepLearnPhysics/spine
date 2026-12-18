"""Contiguous entry ownership for distributed cache inference."""

from __future__ import annotations

import glob
import uuid
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping
from itertools import accumulate
from typing import Any

import numpy as np

from spine.config.factory import resolve_module_provider

from ..dataset.mixed import ENTRY_SELECTION_KEYS
from ..factories import dataset_factory, reader_factory
from ..filter.manager import accepted_source_counts
from ..read.base import ReaderBase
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


def begin_cache_launch(io: dict) -> Callable[[], None] | None:
    """Register one publication before spawning local workers.

    Scheduler-managed parallel jobs already own a fence spanning all array
    tasks. Never re-register it here: a delayed task could undo a newer retry.

    Parameters
    ----------
    io : dict
        Private launch configuration to populate with the resolved sources.

    Returns
    -------
    callable or None
        Check for a complete standalone publication after all workers join.
        Only the scheduler knows when every task in an array has finished.
    """
    writer = _options(io["writer"])
    data = io.get("loader", io).get("dataset") or io.get("reader", {})
    dataset = _options(data)
    path = writer.get("path") or _options(dataset.get("cache", dataset)).get("path")
    if not path or not writer.get("stage"):
        raise ValueError("Distributed caching requires a repository path and stage.")

    # Freeze glob expansion and filter membership once in the parent. Workers
    # should never discover a different roster if a source list changes.
    source, key, sources = _resolve_sources(data)
    source[key] = sources
    if writer.get("parallel"):
        return

    if writer.get("publication_id") is not None:
        raise ValueError("CacheWriter publication_id requires parallel=True.")
    publication = uuid.uuid4().hex
    repository = CacheRepository(path, create=True)
    stage = writer["stage"]
    repository.begin_publication(stage, publication)
    writer.update(
        parallel=True, expected_sources=len(sources), publication_id=publication
    )

    def verify_publication() -> None:
        """A missing source or a stale replacement must fail the launch."""
        result = repository.load().stages.get(stage)
        if (
            result is None
            or not result.complete
            or result.publication_id != publication
        ):
            raise RuntimeError(
                f"Distributed cache stage '{stage}' did not finish publication."
            )

    return verify_publication


def _resolve_sources(data: dict) -> tuple[dict, str, list[str]]:
    """Resolve the primary source roster before opening rank-local datasets."""
    provider = resolve_module_provider(data, warn_deprecated=False)
    dataset = _options(data)
    source = _options(dataset.get("primary", dataset))
    for block in (dataset, source, _options(dataset.get("cache", {}))):
        if any(block.get(key) is not None for key in ENTRY_SELECTION_KEYS):
            raise ValueError(
                "Distributed caching requires whole sources; use entry_filter instead of entry slicing."
            )

    if provider in ("cache", "CacheDataset", "CacheReader"):
        manifest = CacheRepository(source["path"]).load()
        available = [record.id for record in manifest.sources]
        sources = source.get("source_ids")
        if sources is None:
            sources = available
        if not set(sources).issubset(available):
            raise ValueError("Unknown source ID in distributed cache input.")
        key = "source_ids"
    else:
        paths = ReaderBase.resolve_file_paths(
            source.get("file_keys"),
            source.pop("file_list", None),
            source.pop("limit_num_files", None),
        )
        entry_filter = dataset.get("entry_filter") or source.get("entry_filter")
        if entry_filter:
            counts = accepted_source_counts(entry_filter, paths)
            paths = [path for path, count in zip(paths, counts) if count]

        # A resolved filename may itself contain glob metacharacters.
        sources = [
            path if ReaderBase.is_remote_path(path) else glob.escape(path)
            for path in paths
        ]
        key = "file_keys"

    if not sources or len(set(sources)) != len(sources):
        raise ValueError(
            "Distributed caching requires a nonempty list of unique sources."
        )
    return source, key, sources


def partition_cache(
    data: dict,
    writer: dict,
    rank: int,
    world_size: int,
) -> None:
    """Restrict one worker's private input configuration to complete sources.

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
    """
    options = _options(writer)
    if not options.get("parallel"):
        raise ValueError(
            "Externally launched cache workers require parallel: true and a "
            "shared publication registered with spine-cache begin."
        )
    source, key, sources = _resolve_sources(data)
    # An array task only sees its own part of the global source roster.
    expected = options.get("expected_sources")
    if expected is None or expected < len(sources):
        raise ValueError(
            "expected_sources must cover at least the task's source count."
        )
    source[key] = sources[rank::world_size]
    if not source[key]:
        raise IdleCacheRank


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


def _entry_counts(data: dict, direct: bool) -> list[int]:
    """Use the reader's actual eligible axis without fetching event payloads."""
    # A mixed dataset follows its primary. Its cache projection is resolved
    # later by each worker, after restricting the primary file window.
    dataset = _options(data)
    primary = dict(dataset.get("primary", data))
    if dataset.get("entry_filter"):
        _options(primary)["entry_filter"] = dataset["entry_filter"]
    if direct:
        reader = reader_factory(primary)
    else:
        reader = dataset_factory(primary, dtype="float32").reader
    try:
        # File offsets and the eligible axis are sorted, including when a
        # filter removes every entry from a file.
        starts = np.searchsorted(reader.entry_index, reader.file_offsets)
        return np.diff(starts, append=len(reader)).tolist()
    finally:
        if hasattr(reader, "close"):
            reader.close()
