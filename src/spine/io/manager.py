"""Input/output manager used by the central SPINE driver."""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from spine.config.factory import parse_module_config, resolve_module_provider
from spine.geo import GeoManager
from spine.utils.conditional import TORCH_AVAILABLE
from spine.utils.stopwatch import StopwatchManager

from .cache.partition import is_cache_writer, partition_cache, validate_cache_pass
from .factories import dataset_factory, loader_factory, reader_factory, writer_factory
from .unwrap import Unwrapper

__all__ = ["IOManager"]


class IOManager:
    """Central I/O setup manager.

    The manager owns the I/O-specific setup rules used by
    :class:`spine.driver.Driver`. It selects exactly one input path: a
    PyTorch-style loader, a framework-neutral event dataset, or an entry
    reader. It exposes the underlying reader used for event addressing,
    derives log/output prefixes from input file names, configures the optional
    writer and harmonizes ``iterations`` and ``epochs``.
    It also owns loader-batch unwrapping because that operation converts the
    loader I/O view into the per-entry view consumed by writers, builders,
    post-processors and analysis scripts.

    Attributes
    ----------
    loader : object or None
        Instantiated PyTorch DataLoader-like object. ``None`` when running from
        a dataset or reader.
    dataset : object or None
        Framework-neutral event dataset. For loader mode this is the dataset
        owned by the loader; for direct dataset mode it is traversed one event
        at a time. ``None`` in raw reader mode.
    loader_iter : iterator or None
        Loader iterator used for sequential batch access.
    watch : StopwatchManager
        Stopwatch manager for I/O-owned operations. The driver may merge this
        into its aggregate stopwatch manager after processing.
    unwrapper : Unwrapper or None
        Batch unwrapper initialized when requested for loader-based execution.
        This belongs to the I/O boundary: reader and direct dataset modes
        already yield one entry, while loader mode may need to convert batched
        values into per-entry value lists.
    reader : object
        Reader object backing the configured reader, direct dataset, or loader
        dataset.
    writer : object or None
        Optional writer object used to persist driver outputs.
    iter_per_epoch : int
        Number of batches or entries in one pass over the input.
    post_list : tuple[str, ...] or None
        Names of post-processors already recorded in the input file, if
        available from the reader metadata.
    log_prefix : str
        Compact input-derived prefix used for log file names.
    output_prefix : str or list[str]
        Output prefix passed to writers. This is a list when ``split_output``
        is enabled.
    iterations : int or None
        Number of driver iterations to run after harmonizing with ``epochs``.
    epochs : float or None
        Number of epochs to run after harmonizing with ``iterations``.
    """

    def __init__(
        self,
        loader: Mapping[str, Any] | None = None,
        dataset: Mapping[str, Any] | None = None,
        reader: Mapping[str, Any] | None = None,
        writer: Mapping[str, Any] | None = None,
        *,
        geo: Mapping[str, Any] | None = None,
        rank: int | None = None,
        dtype: str = "float32",
        world_size: int = 0,
        distributed: bool = False,
        unwrap: bool = False,
        iterations: int | None = None,
        epochs: float | None = None,
        split_output: bool = False,
        _cache_plan: dict | None = None,
    ) -> None:
        """Initialize the I/O manager.

        Parameters
        ----------
        loader : mapping, optional
            PyTorch DataLoader configuration mapping. Mutually exclusive
            with ``dataset`` and ``reader``.
        dataset : mapping, optional
            Event dataset configuration mapping. Direct dataset mode applies
            reader parsing and projection one event at a time without a
            PyTorch DataLoader, collation, or unwrapping. Mutually exclusive
            with ``loader`` and ``reader``.
        reader : mapping, optional
            Reader configuration mapping. Mutually exclusive with ``loader``
            and ``dataset``.
        writer : mapping, optional
            Writer configuration mapping. If provided with a loader, the
            loader output must be unwrapped before writing. This is enforced
            here because writer input shape depends on loader-batch unwrapping.
        geo : mapping, optional
            Geometry configuration propagated to loader worker processes.
        rank : int, optional
            Process rank used by distributed loaders.
        dtype : str, default 'float32'
            Data type passed to loader datasets.
        world_size : int, default 0
            Number of devices/processes used by distributed loading.
        distributed : bool, default False
            If ``True``, initialize distributed data loading hooks.
        unwrap : bool, default False
            If ``True`` and using a loader, initialize an ``Unwrapper``. This
            is ignored for reader and direct dataset modes, which already load
            one event at a time.
        iterations : int, optional
            Number of batches/entries to process. ``-1`` means one epoch.
        epochs : float, optional
            Number of epochs to process.
        split_output : bool, default False
            If ``True``, derive one output prefix per input file.
        _cache_plan : dict, optional
            Internal source lengths and pending launch generation for local ranks.

        Raises
        ------
        ValueError
            If exactly one of ``loader``, ``dataset`` and ``reader`` is not
            provided, or if both ``iterations`` and ``epochs`` are specified.
        """
        # Must provide exactly one input configuration.
        if sum(value is not None for value in (loader, dataset, reader)) != 1:
            raise ValueError(
                "Must provide exactly one input: `loader` or `reader`, or a "
                "direct `dataset`."
            )

        # A bounded run can be expressed in iterations or epochs, but not both.
        # Both can be omitted for loading through Driver.__next__ or direct
        # Driver.process calls.
        if iterations is not None and epochs is not None:
            raise ValueError(
                "Must specify either `iterations` or `epochs` parameters, not both."
            )

        fragment = None
        if distributed and is_cache_writer(writer):
            if rank is None or not 0 <= rank < world_size:
                raise ValueError("Distributed caching requires a valid rank.")
            validate_cache_pass(loader, iterations, epochs)

            # Preserve the global batch-size convention, but never apply an
            # event-level distributed sampler to a rank's private entry window.
            loader, dataset, reader = deepcopy((loader, dataset, reader))
            data = (
                loader["dataset"]
                if loader is not None
                else (dataset if dataset is not None else reader)
            )
            counts = (_cache_plan or {}).get("counts")
            generation = (_cache_plan or {}).get("generation")
            partition_cache(
                data, writer, rank, world_size, counts, direct=reader is not None
            )
            if generation is not None:
                fragment = (generation, rank)
            distributed = False

        # Initialize attributes to default values before calling setup methods.
        self.watch = StopwatchManager()
        self.loader = None
        self.dataset = None
        self._direct_joint = False
        self.loader_iter = None
        self.unwrapper = None
        self.reader = None
        self.writer = None
        self.post_list: tuple[str, ...] | None = None
        self.columnar = False
        self._resume_skip_batches = 0
        self._iteration_origin = 0
        self._epoch_origin = 0
        self._epoch_batch_offset = 0
        self.iterations = iterations
        self.epochs = epochs
        self.distributed = distributed

        # Initialize the loader or reader
        if loader is not None:
            self._initialize_loader(
                loader,
                geo=geo,
                rank=rank,
                dtype=dtype,
                world_size=world_size,
                distributed=distributed,
                unwrap=unwrap,
            )
        elif dataset is not None:
            self._initialize_dataset(dataset, dtype=dtype, geo=geo)
        else:
            self._initialize_reader(reader)

        # Harmonize iteration/epoch configuration into explicit iterations.
        self._harmonize_iteration_count()

        # Derive log and output prefixes from the input file names.
        if self.reader is None:
            raise RuntimeError("I/O initialization did not produce a reader.")
        output_suffix = self._get_output_suffix(writer)
        self.log_prefix, self.output_prefix = self.get_prefixes(
            self.reader.file_paths,
            split_output,
            output_suffix=output_suffix,
        )

        # Initialize the writer, if configured.
        self._initialize_writer(writer, split_output=split_output, unwrap=unwrap)
        if fragment is not None:
            self.writer.stage_fragment(*fragment)

    def _initialize_loader(
        self,
        loader: Mapping[str, Any],
        *,
        geo: Mapping[str, Any] | None,
        rank: int | None,
        dtype: str,
        world_size: int,
        distributed: bool,
        unwrap: bool,
    ) -> None:
        """Initialize the configured data loader.

        Parameters
        ----------
        loader : mapping
            Loader configuration mapping.
        geo : mapping, optional
            Geometry configuration propagated to loader worker processes.
        rank : int, optional
            Process rank used by distributed samplers.
        dtype : str
            Floating-point precision requested by the driver.
        world_size : int
            Number of devices/processes used by the run.
        distributed : bool
            If ``True``, initialize loader components for distributed use.
        unwrap : bool
            If ``True``, initialize an ``Unwrapper`` and register the unwrap
            timer. Unwrapping is coupled to loader-backed I/O because it turns
            batches into the event-level data view expected downstream.

        Raises
        ------
        ImportError
            If PyTorch is unavailable.
        """
        # Loader functionality requires PyTorch, so check for it before proceeding.
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required for loader functionality. "
                "Use the released SPINE container or install a compatible "
                "PyTorch ecosystem manually."
            )

        # Initialize the loader and reader attributes and register the load timer.
        self.watch.initialize("load")
        self.loader = loader_factory(
            **loader,
            geo=geo,
            rank=rank,
            dtype=dtype,
            world_size=world_size,
            distributed=distributed,
        )
        self.dataset = self.loader.dataset
        self.iter_per_epoch = len(self.loader)
        self.reader = self.dataset.reader

        # Initialize the unwrapper if requested. This stays with I/O because it
        # is only meaningful for loader-backed batches.
        if unwrap:
            self.watch.initialize("unwrap")
            self.unwrapper = Unwrapper()

        # If working from LArCV files, no post-processor was yet run.
        self.post_list = ()

    def _initialize_dataset(
        self,
        dataset: Mapping[str, Any],
        *,
        dtype: str,
        geo: Mapping[str, Any] | None,
    ) -> None:
        """Initialize direct event-dataset traversal.

        Direct datasets retain reader-side parsing and projection while
        deliberately omitting loader batching, collation and worker setup.
        Their scalar event products already match the representation consumed
        by builders, post-processors, analysis scripts and writers.

        Parameters
        ----------
        dataset : mapping
            Dataset configuration mapping.
        dtype : str
            Floating-point precision forwarded to parser construction.
        geo : mapping, optional
            Geometry configuration initialized before dataset construction.

        Raises
        ------
        ValueError
            If the configured dataset exposes columnar reader output.
        """
        self.watch.initialize("load")
        if geo is not None:
            GeoManager.initialize_or_get(**geo)
        self.dataset = dataset_factory(dataset, dtype=dtype)
        self._direct_joint = bool(getattr(self.dataset, "joint", False))

        self.reader = getattr(self.dataset, "reader", None)
        if self.reader is None:
            raise RuntimeError(
                "Direct dataset initialization did not produce a reader."
            )
        if bool(getattr(self.reader, "columnar", False)):
            raise ValueError("Columnar input must be configured through `io.reader`.")

        self.iter_per_epoch = len(self.dataset)
        self.post_list = self._reader_post_processors(default=())

    def _initialize_reader(self, reader: Mapping[str, Any] | None) -> None:
        """Initialize the configured reader.

        Parameters
        ----------
        reader : mapping
            Reader configuration mapping.
        """
        if reader is None:
            raise RuntimeError("Reader configuration is required in reader mode.")

        self.watch.initialize("read")
        self.reader = reader_factory(reader)
        self.columnar = bool(getattr(self.reader, "columnar", False))
        self.iter_per_epoch = (
            self.reader.num_chunks if self.columnar else len(self.reader)
        )

        # Prefer cumulative provenance. Legacy files fall back to their stored
        # configuration, preserving the historical two-generation behavior.
        self.post_list = self._reader_post_processors()

    def _reader_post_processors(
        self, default: tuple[str, ...] | None = None
    ) -> tuple[str, ...] | None:
        """Return cumulative or legacy post-processing provenance."""
        if self.reader is None:
            return default

        post_list = getattr(self.reader, "post_processors", None)
        reader_cfg = getattr(self.reader, "cfg", None)
        if post_list is None and reader_cfg is not None and "post" in reader_cfg:
            post_cfg = reader_cfg["post"]
            if isinstance(post_cfg, Mapping) and "stages" in post_cfg:
                parsed = parse_module_config(post_cfg, stages_key="stages")
                post_list = tuple(spec["name"] for spec in parsed.values())
            elif isinstance(post_cfg, Mapping):
                post_list = tuple(
                    (
                        resolve_module_provider(
                            spec, default=key, warn_deprecated=False
                        )
                        if isinstance(spec, Mapping)
                        else key
                    )
                    for key, spec in post_cfg.items()
                )
            else:
                post_list = tuple(post_cfg)

        return default if post_list is None else tuple(post_list)

    def _initialize_writer(
        self,
        writer: Mapping[str, Any] | None,
        *,
        split_output: bool,
        unwrap: bool,
    ) -> None:
        """Initialize the configured writer, if any.

        Parameters
        ----------
        writer : mapping, optional
            Writer configuration mapping.
        split_output : bool
            If ``True``, request one output file per input file.
        unwrap : bool
            If ``True``, loader batches are unwrapped before writing.

        Raises
        ------
        ValueError
            If writing loader output without unwrapping it first.
        """
        # No writer configured, skip initialization.
        if writer is None:
            return

        # Writers consume dictionaries with per-entry values; loader batches
        # must be unwrapped before they can be safely written.
        if self.loader is not None and not unwrap:
            raise ValueError("Must unwrap the model output to write it to file.")

        # A cache writer with no explicit destination extends its input
        # repository by publishing a new immutable stage generation.
        writer_cfg = dict(writer)
        if is_cache_writer(writer_cfg) and "config" in writer_cfg:
            writer_cfg = {"provider": "cache", **writer_cfg["config"]}
        cache_reader = self._get_cache_reader()
        if (
            resolve_module_provider(writer_cfg, warn_deprecated=False) == "cache"
            and cache_reader is not None
        ):
            if not writer_cfg.get("path"):
                writer_cfg["path"] = str(cache_reader.repository.path)
            if os.path.realpath(writer_cfg["path"]) == str(
                cache_reader.repository.path
            ):
                writer_cfg.setdefault(
                    "dependencies",
                    {
                        name: generation
                        for name, generation in cache_reader.stage_generations.items()
                        if name != writer_cfg.get("stage")
                    },
                )

        # Register the write timer and initialize the writer.
        self.watch.initialize("write")
        self.writer = writer_factory(
            writer_cfg, prefix=self.output_prefix, split=split_output
        )

    def _get_cache_reader(self) -> Any | None:
        """Locate the manifest-backed cache reader being extended.

        The cache may be the manager's primary reader or the aligned secondary
        source inside a :class:`MixedDataset`. In either case, its repository
        path becomes the default destination for a cache writer that omits an
        explicit ``path``.

        Returns
        -------
        object or None
            Cache reader owning the input repository, or `None` when this run
            does not consume a manifest-backed cache.
        """
        if getattr(self.reader, "name", None) == "cache":
            return self.reader

        dataset = getattr(self, "dataset", None)
        if dataset is None:
            loader = getattr(self, "loader", None)
            dataset = getattr(loader, "dataset", None)
        cache = getattr(dataset, "cache", None)
        cache_reader = getattr(cache, "reader", None)
        if getattr(cache_reader, "name", None) == "cache":
            return cache_reader

        return None

    def set_post_processors(self, post_processors: tuple[str, ...]) -> None:
        """Merge and propagate cumulative post-processing provenance.

        Parameters
        ----------
        post_processors : tuple[str, ...]
            Canonical processor names configured for the current run.
        """
        upstream = self.post_list or ()
        self.post_list = tuple(dict.fromkeys((*upstream, *post_processors)))

        # Not every writer persists post-processing provenance.
        setter = getattr(self.writer, "set_post_processors", None)
        if setter is not None:
            setter(self.post_list)

    def _harmonize_iteration_count(self) -> None:
        """Convert iteration/epoch configuration into explicit iterations.

        ``iterations`` is the canonical runtime quantity used by the driver.
        Negative ``iterations`` means one complete pass over the input, while
        ``epochs`` is converted to an integer number of iterations using
        ``iter_per_epoch``.
        """
        if self.iterations is not None:
            if self.iterations < 0:
                self.iterations = self.iter_per_epoch
                self.epochs = 1.0
        elif self.epochs is not None:
            self.iterations = int(self.epochs * self.iter_per_epoch)

    def __len__(self) -> int:
        """Returns the number of events in the underlying reader object.

        Returns
        -------
        int
            Number of elements in the underlying loader/reader.
        """
        if self.reader is None:
            raise RuntimeError("Cannot determine length without an initialized reader.")
        return self.iter_per_epoch if self.columnar else len(self.reader)

    @property
    def has_loader(self) -> bool:
        """Whether this manager is backed by a sequential loader."""
        return self.loader is not None

    @property
    def has_dataset(self) -> bool:
        """Whether this manager owns a parsed event dataset."""
        return self.dataset is not None

    @property
    def has_writer(self) -> bool:
        """Whether this manager owns an output writer."""
        return self.writer is not None

    def configure_columnar(
        self,
        requests: dict[str, tuple[tuple[str, ...] | None, bool]],
    ) -> None:
        """Pass an analyzer-derived projection to a columnar reader.

        Parameters
        ----------
        requests : dict
            Mapping from object-product names to requested fields and a flag
            indicating whether event offsets should also be returned.

        Raises
        ------
        RuntimeError
            If this manager is not configured for columnar reading.
        """
        if not self.columnar or self.reader is None:
            raise RuntimeError("I/O is not configured for columnar reading.")
        self.reader.configure_columnar(requests)

    def _name_max(self, path: str = ".") -> int:
        """Return the maximum filename component length for a path."""
        try:
            return os.pathconf(path, "PC_NAME_MAX")
        except (AttributeError, OSError, ValueError):
            return 255

    def _truncate_prefix(self, prefix: str, max_length: int) -> str:
        """Truncate a generated prefix while retaining both ends."""
        marker = "---"
        if len(prefix) <= max_length:
            return prefix

        if max_length <= len(marker):
            return marker[:max_length]

        keep = max_length - len(marker)
        head = (keep + 1) // 2
        tail = keep // 2
        return f"{prefix[:head]}{marker}{prefix[-tail:]}"

    def _get_output_suffix(self, writer: Mapping[str, Any] | None) -> str:
        """Return the suffix appended by a prefix-derived writer filename."""
        if writer is None or writer.get("file_name"):
            return ""

        writer_name = resolve_module_provider(writer, warn_deprecated=False)
        default_suffixes = {"hdf5": "spine"}
        if writer_name not in default_suffixes:
            return ""

        suffix = writer.get("suffix", default_suffixes[writer_name])
        return f"_{suffix}.h5"

    def format_log_name(self, log_name: str, log_dir: str) -> str:
        """Prefix and truncate a driver log name using the input-derived stem.

        Parameters
        ----------
        log_name : str
            Baseline log filename, such as ``spine_log.csv`` or
            ``train_log-0000001.csv``.
        log_dir : str
            Directory in which the log will be created. This is used to query
            the filesystem filename-component limit.

        Returns
        -------
        str
            Log filename prefixed by ``self.log_prefix`` and truncated, if
            needed, to fit the target filesystem constraints.
        """
        suffix = f"_{log_name}"
        max_length = max(1, self._name_max(log_dir) - len(suffix))
        log_prefix = self._truncate_prefix(self.log_prefix, max_length)
        return f"{log_prefix}{suffix}"

    def load(
        self,
        entry: int | None = None,
        run: int | None = None,
        subrun: int | None = None,
        event: int | None = None,
    ) -> dict[str, Any]:
        """Load one batch or reader entry.

        Parameters
        ----------
        entry : int, optional
            Entry number to load from a reader. This is not valid when using a
            loader.
        run : int, optional
            Run number to load from a reader.
        subrun : int, optional
            Subrun number to load from a reader.
        event : int, optional
            Event number to load from a reader.

        Returns
        -------
        dict[str, Any]
            Loaded batch or entry data. Loader-backed execution still returns
            one batched dictionary; per-entry lists are produced later by
            :meth:`unwrap`.

        Raises
        ------
        ValueError
            If direct entry addressing is requested from a loader, or if a
            reader request is incomplete.
        """
        self.watch.reset_if_active()

        if self.loader is not None:
            if (
                entry is not None
                or run is not None
                or subrun is not None
                or event is not None
            ):
                raise ValueError(
                    "When calling the loader, there is no way to request a "
                    "specific entry or run/subrun/event triplet, because the loader "
                    "is designed to load batches sequentially. Use the apply_filter "
                    "method to restrict the list of entries to load."
                )

            if self.loader_iter is None:
                self.loader_iter = iter(self.loader)

            self.watch.start("load")
            data = next(self.loader_iter)
            self.watch.stop("load")
            return data

        if self.dataset is not None:
            if entry is None and (run is None or subrun is None or event is None):
                raise ValueError(
                    "Provide either the entry number or the run, subrun "
                    "and event number to load from a dataset."
                )
            if self.reader is None:
                raise RuntimeError("Cannot load dataset data without a reader.")

            if entry is None:
                entry = self.reader.get_run_event_index(run, subrun, event)
            dataset_index: int | tuple[int, int] = entry
            if self._direct_joint:
                dataset_index = self.dataset.sequential_pair_index(entry)
            self.watch.start("load")
            data = self.dataset[dataset_index]
            self.watch.stop("load")
            return data

        if entry is None and (run is None or subrun is None or event is None):
            raise ValueError(
                "Provide either the entry number or the run, subrun "
                "and event number to read."
            )

        if self.reader is None:
            raise RuntimeError("Cannot load data without an initialized reader.")

        self.watch.start("read")
        if self.columnar:
            if (
                entry is None
                or run is not None
                or subrun is not None
                or event is not None
            ):
                raise ValueError(
                    "Columnar readers accept only a sequential chunk index."
                )
            data = self.reader.get_columnar(entry)
        elif entry is not None:
            data = self.reader.get(entry)
        else:
            data = self.reader.get_run_event(run, subrun, event)
        self.watch.stop("read")
        return data

    def reset_loader(self) -> None:
        """Reset the loader iterator, if this manager owns a loader."""
        if self.loader is not None:
            self.loader_iter = iter(self.loader)

            # Generic samplers cannot expose their generated epoch order. In
            # that case, replay batches up to the checkpoint cursor.
            for _ in range(self._resume_skip_batches):
                next(self.loader_iter)
            self._resume_skip_batches = 0

    def checkpoint_state(self, next_iteration: int) -> dict[str, Any] | None:
        """Return loader state needed to continue at ``next_iteration``.

        Parameters
        ----------
        next_iteration : int
            First global iteration which will run after the checkpoint.

        Returns
        -------
        dict or None
            Loader cursor and optional checkpointable sampler state. Reader
            mode has no training iterator and returns ``None``.
        """
        if self.loader is None:
            return None

        batch_offset = next_iteration % self.iter_per_epoch
        sampler = self.loader.sampler
        sampler_state = None
        if hasattr(sampler, "state_dict"):
            sample_offset = batch_offset * int(self.loader.batch_size)
            try:
                sampler_state = sampler.state_dict(offset=sample_offset)
            except TypeError:
                sampler_state = sampler.state_dict()

        return {
            "next_iteration": int(next_iteration),
            "batch_offset": int(batch_offset),
            "batch_size": int(self.loader.batch_size),
            "sampler": sampler_state,
            "num_workers": int(self.loader.num_workers),
        }

    def restore_checkpoint_state(self, state: Mapping[str, Any]) -> None:
        """Restore a loader cursor and checkpointable sampler state.

        Parameters
        ----------
        state : mapping
            Loader state produced by :meth:`checkpoint_state`.

        Notes
        -----
        Worker-process RNG and prefetch queues cannot be serialized by a
        PyTorch DataLoader. Runs with workers replay the same sample indexes,
        but stochastic worker-side augmentation may not be bit-for-bit exact.
        """
        if self.loader is None:
            raise ValueError("Cannot restore loader state without a loader.")

        checkpoint_batch_size = int(state.get("batch_size", self.loader.batch_size))
        if checkpoint_batch_size != int(self.loader.batch_size):
            warnings.warn(
                "Training batch size changed from "
                f"{checkpoint_batch_size} to {self.loader.batch_size}; sample "
                "order is retained, but resumed batch boundaries will differ.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Interpret the saved cursor using the batch size that produced it.
        batch_offset = int(state.get("batch_offset", 0))
        sampler_state = state.get("sampler")
        sampler = self.loader.sampler
        if sampler_state is not None and hasattr(sampler, "load_state_dict"):
            sample_offset = batch_offset * checkpoint_batch_size
            sampler.load_state_dict(sampler_state, offset=sample_offset)
        elif batch_offset:
            self._resume_skip_batches = batch_offset
            warnings.warn(
                "The checkpoint loader used a sampler without resumable state; "
                "replaying batches to the saved cursor.",
                RuntimeWarning,
                stacklevel=2,
            )

        if int(state.get("num_workers", 0)) > 0:
            warnings.warn(
                "DataLoader worker RNG and prefetch queues cannot be restored; "
                "sample order is preserved but stochastic worker transforms may "
                "not resume bit-for-bit.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.loader_iter = None

    def set_resume_progress(self, iteration: int, epoch: float) -> None:
        """Anchor loader epoch boundaries to restored checkpoint progress.

        Parameters
        ----------
        iteration : int
            First global iteration to execute in the resumed process.
        epoch : float
            Completed epoch progress stored in the checkpoint.
        """
        self._iteration_origin = int(iteration)
        self._epoch_origin = int(epoch)

        # Preserve a fractional checkpoint position in the new loader cadence.
        fraction = epoch - self._epoch_origin
        self._epoch_batch_offset = int(round(fraction * self.iter_per_epoch))

    def dataset_provenance(self) -> dict[str, Any] | None:
        """Describe resolved dataset sources owned by this manager."""
        if self.loader is None:
            if getattr(self, "dataset", None) is not None:
                return self._dataset_provenance(self.dataset)
            if self.reader is None:
                return None
            return {
                "type": type(self.reader).__name__,
                "files": list(self.reader.file_paths),
            }
        return self._dataset_provenance(self.loader.dataset)

    @classmethod
    def _dataset_provenance(cls, dataset: Any) -> dict[str, Any]:
        """Recursively describe ordinary, joint and mixed dataset sources."""
        result: dict[str, Any] = {
            "type": getattr(dataset, "name", type(dataset).__name__),
            "entries": len(dataset),
        }
        if getattr(dataset, "joint", False):
            result["sources"] = {
                "primary": cls._dataset_provenance(dataset.primary),
                "secondary": cls._dataset_provenance(dataset.secondary),
            }
        elif hasattr(dataset, "primary") and hasattr(dataset, "cache"):
            result["sources"] = {
                "primary": cls._dataset_provenance(dataset.primary),
                "cache": cls._dataset_provenance(dataset.cache),
            }
        elif getattr(dataset, "reader", None) is not None:
            result["files"] = list(dataset.reader.file_paths)
        return result

    def prepare_iteration(self, iteration: int) -> None:
        """Prepare loader state for a driver iteration.

        Parameters
        ----------
        iteration : int
            Global driver iteration number. Loader-backed execution uses this
            to reset the iterator at epoch boundaries and to seed distributed
            samplers with their epoch number.
        """
        if self.loader is None:
            return

        # Work in checkpoint-relative coordinates when batch size has changed.
        relative_iteration = iteration - self._iteration_origin
        epoch_iteration = self._epoch_batch_offset + relative_iteration
        if self.loader_iter is None or epoch_iteration % self.iter_per_epoch == 0:
            if self.distributed:
                epoch_cnt = self._epoch_origin + epoch_iteration // self.iter_per_epoch
                self.loader.sampler.set_epoch(epoch_cnt)
            self.reset_loader()

    def unwrap(self, data: dict[str, Any]) -> dict[str, Any]:
        """Convert loader-batched values to per-entry values, if configured.

        Parameters
        ----------
        data : dict[str, Any]
            Loaded and optionally model-processed batch data.

        Returns
        -------
        dict[str, Any]
            Original data when no unwrapper is configured, otherwise unwrapped
            data products. The result remains a dictionary, but individual
            values may be converted from batched arrays/tensors into per-entry
            lists. This is a no-op for reader-backed I/O.
        """
        if self.unwrapper is None:
            return data

        self.watch.reset_if_active()
        self.watch.start("unwrap")
        result = self.unwrapper(data)
        self.watch.stop("unwrap")
        return result

    def write(
        self,
        data: dict[str, Any],
        cfg: Mapping[str, Any],
    ) -> None:
        """Write processed output, if a writer was configured.

        Parameters
        ----------
        data : dict[str, Any]
            Processed data products.
        cfg : Mapping[str, Any]
            Resolved driver configuration.
        """
        if self.writer is None:
            return

        self.watch.reset_if_active()
        self.watch.start("write")
        writer_data = data
        if self._direct_joint:
            # A joint event carries vector-valued source indexes. Writers use
            # the outer index dimension as the event axis, so add the one-entry
            # batch boundary explicitly without collating downstream products.
            writer_data = {key: [value] for key, value in data.items()}
        self.writer(writer_data, cfg)
        self.watch.stop("write")

    def close(self, finalize: bool = True) -> None:
        """Close the output writer, finalizing only a successful run.

        Parameters
        ----------
        finalize : bool, default True
            If `True`, mark writer outputs complete before closing them. Failed
            runs pass `False` so partial outputs remain recoverable.
        """
        if self.writer is not None:
            try:
                if finalize:
                    self.writer.finalize()
            finally:
                self.writer.close()

    def apply_filter(
        self,
        n_entry: int | None = None,
        n_skip: int | None = None,
        entry_list: list[int] | None = None,
        skip_entry_list: list[int] | None = None,
        run_event_list: list[tuple[int, int, int]] | None = None,
        skip_run_event_list: list[tuple[int, int, int]] | None = None,
        entry_fraction_range: Sequence[float] | None = None,
    ) -> None:
        """Restrict the reader entry list.

        Parameters
        ----------
        n_entry : int, optional
            Maximum number of entries to load.
        n_skip : int, optional
            Number of entries to skip at the beginning.
        entry_list : list[int], optional
            Entry IDs to keep.
        skip_entry_list : list[int], optional
            Entry IDs to skip.
        run_event_list : list[tuple[int, int, int]], optional
            Run/subrun/event triplets to keep.
        skip_run_event_list : list[tuple[int, int, int]], optional
            Run/subrun/event triplets to skip.
        entry_fraction_range : sequence[float], optional
            Half-open fractional range of the resolved entry order to keep.
        """
        if self.reader is None:
            raise RuntimeError("Cannot filter entries without an initialized reader.")

        self.reader.process_entry_list(
            n_entry,
            n_skip,
            entry_list,
            skip_entry_list,
            run_event_list,
            skip_run_event_list,
            False,
            entry_fraction_range,
        )
        if self.loader is None:
            source = self.dataset if self.dataset is not None else self.reader
            self.iter_per_epoch = len(source)
        self.loader_iter = None

    def get_prefixes(
        self,
        file_paths: list[str] | tuple[str, ...],
        split_output: bool,
        output_suffix: str = "",
    ) -> tuple[str, str | list[str]]:
        """Build log and output prefixes from the list of input files.

        The log prefix summarizes the input set without trying to infer a
        shared semantic name from character-level common prefixes. For one
        unique input stem, use that stem. For two distinct stems, join the first
        and last stem. For larger sets, include the total number of files
        between the first and last stem. When ``split_output`` is enabled, the
        output prefix remains one stem per input file.

        Parameters
        ----------
        file_paths : list[str] or tuple[str, ...]
            List of input file paths. Directory names are ignored.
        split_output : bool
            If ``True``, return one output prefix per input file.
        output_suffix : str, default ''
            Suffix appended to each output prefix when deriving writer file
            names. Used to cap prefixes against the filesystem component limit.

        Returns
        -------
        log_prefix : str
            Shared input summary string used to prefix logs.
        output_prefix : str or list[str]
            Shared output prefix, or one prefix per input file when
            ``split_output`` is enabled.
        """
        if not file_paths:
            raise ValueError("Must provide at least one input file path.")

        file_names = [os.path.splitext(os.path.basename(f))[0] for f in file_paths]
        unique_file_names = tuple(dict.fromkeys(file_names))

        sep = "--"
        if len(unique_file_names) == 1:
            log_prefix = unique_file_names[0]
        elif len(file_names) == 2:
            log_prefix = sep.join((file_names[0], file_names[-1]))
        else:
            log_prefix = sep.join(
                (file_names[0], f"{len(file_names)}files", file_names[-1])
            )

        raw_log_prefix = log_prefix
        max_length = self._name_max()
        output_max_length = max(1, max_length - len(output_suffix))
        log_prefix = self._truncate_prefix(raw_log_prefix, max_length)
        output_prefix = self._truncate_prefix(raw_log_prefix, output_max_length)
        output_prefixes = [
            self._truncate_prefix(file_name, output_max_length)
            for file_name in file_names
        ]

        if not split_output:
            return log_prefix, output_prefix
        return log_prefix, output_prefixes
