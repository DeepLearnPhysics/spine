"""Contains the data reader base class.

Data readers are used to extract specific entries from files and store their
data products into dictionaries to be used downstream.
"""

import glob
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from numbers import Real
from typing import Any

import numpy as np

from spine.logging import logger
from spine.utils.docstring import merge_ancestor_docstrings


class ReaderBase(ABC):
    """Parent reader class which provides common functions between all readers.

    This class resolves requested files into existing paths and validates the
    selected entry list. It also supplies :meth:`__len__` and
    :meth:`__getitem__`; concrete readers implement :meth:`get` to make those
    methods operational.

    Attributes
    ----------
    name : str
        Name of the reader, as requested in the configuration
    num_entries : int
        Total number of entries in the files provided
    entry_index : List[int]
        List of global indexes to cycle through
    file_paths : List[str]
        List of files to read data from
    file_offsets : List[int]
        Offsets between the global index and each individual file start index
    file_index : List[int]
        Index of the file each entry in entry_index lives in
    run_info : np.ndarray
        (run, subrun, event) triplets associated with each entry in the file list
    run_map : Dict[Tuple[int], int]
        Maps each available (run, subrun, event) triplet onto an entry_index index
    """

    name: str
    file_paths: list[str]
    file_index: np.ndarray
    file_offsets: np.ndarray
    entry_index: np.ndarray
    num_entries: int
    run_info: list[tuple[int, int, int]] | None = None
    run_map: dict[tuple[int, int, int], int] | None = None
    source_keys: tuple[str, str, str, str] = (
        "source_file_name",
        "source_file_size",
        "source_file_mtime_ns",
        "source_file_entry_index",
    )

    def __init_subclass__(cls, **kwargs):
        """Automatically merge docstrings from parent classes.

        This hook is called whenever a class inherits from ReaderBase. It
        automatically merges the Attributes sections from all parent class
        docstrings into the child class docstring.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments passed to super().__init_subclass__
        """
        super().__init_subclass__(**kwargs)
        merge_ancestor_docstrings(cls)

    def __len__(self) -> int:
        """Returns the number of entries in the file(s).

        Returns
        -------
        int
            Number of entries in the file
        """
        return len(self.entry_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Returns a specific entry in the file.

        Parameters
        ----------
        idx : int
            Integer entry ID to access

        Returns
        -------
        dict
            One entry-worth of data from the loaded files
        """
        return self.get(idx)

    def get_many(self, indices: Sequence[int]) -> list[dict[str, Any]]:
        """Load multiple entries using the scalar reader fallback.

        Backends may override this method to share physical I/O across the
        requested entries while preserving their order and scalar semantics.

        Parameters
        ----------
        indices : sequence[int]
            Reader entry indexes to load.

        Returns
        -------
        list[dict]
            Decoded entries in the same order as ``indices``.
        """
        return [self.get(int(idx)) for idx in indices]

    @abstractmethod
    def get(self, idx: int) -> dict[str, Any]:
        """Load one entry from the concrete reader backend.

        Parameters
        ----------
        idx : int
            Reader entry index.

        Returns
        -------
        dict
            One entry-worth of decoded data products and metadata.
        """
        raise NotImplementedError

    def get_run_event(self, run: int, subrun: int, event: int) -> dict[str, Any]:
        """Returns an entry corresponding to a specific (run, subrun, event)
        triplet.

        Parameters
        ----------
        run : int
            Run number
        subrun : int
            Subrun number
        event : int
            Event number

        Returns
        -------
        data_blob : dict
            Ditionary of input data products corresponding to one event
        """
        return self.get(self.get_run_event_index(run, subrun, event))

    def get_source_provenance(
        self, file_idx: int, file_entry_idx: int
    ) -> dict[str, Any]:
        """Return lightweight source-file provenance for one entry.

        Parameters
        ----------
        file_idx : int
            Index of the file in `self.file_paths`
        file_entry_idx : int
            Entry index within that file

        Returns
        -------
        dict
            Dictionary containing source-file identity fields.
        """
        file_path = self.file_paths[file_idx]
        provenance = {
            "source_file_name": os.path.basename(file_path),
            "source_file_size": -1,
            "source_file_mtime_ns": -1,
            "source_file_entry_index": int(file_entry_idx),
        }
        if not self.is_remote_path(file_path):
            stat_result = os.stat(file_path)
            provenance["source_file_size"] = int(stat_result.st_size)
            provenance["source_file_mtime_ns"] = int(stat_result.st_mtime_ns)

        return provenance

    @staticmethod
    def is_remote_path(path: str) -> bool:
        """Checks whether a path points to a remote resource.

        Parameters
        ----------
        path : str
            Path string to inspect

        Returns
        -------
        bool
            `True` if the path is a supported remote URI
        """
        return isinstance(path, str) and (
            path.startswith("root://") or path.startswith("xroot://")
        )

    def process_file_paths(
        self,
        file_keys: str | list[str] | None = None,
        file_list: str | None = None,
        limit_num_files: int | None = None,
        max_print_files: int = 10,
    ) -> None:
        """Process list of files.

        Parameters
        ----------
        file_keys : Union[str, List[str]], optional
            Path or list of paths to the files to be read
        file_list : str, optional
            Path to a text file containing a list of file paths to be read
        limit_num_files : int, optional
            Integer limiting number of files to be taken per data directory
        max_print_files : int, default 10
            Maximum number of loaded file names to be printed
        """
        self.file_paths = self.resolve_file_paths(file_keys, file_list, limit_num_files)

        # Print out the list of loaded files
        num_files = len(self.file_paths)
        file_list = " - " + "\n - ".join(self.file_paths[:max_print_files])
        file_list += "\n ... \n" if num_files > max_print_files else "\n"
        logger.info("Will load %d file(s):\n%s", num_files, file_list)

    @classmethod
    def resolve_file_paths(
        cls,
        file_keys: str | list[str] | None = None,
        file_list: str | None = None,
        limit_num_files: int | None = None,
    ) -> list[str]:
        """Resolve the ordered input roster without opening any event files.

        Parameters
        ----------
        file_keys : str or list of str, optional
            File names or glob patterns.
        file_list : str, optional
            Text file containing one input pattern per line.
        limit_num_files : int, optional
            Maximum number of matches to keep before sorting.

        Returns
        -------
        list of str
            Sorted input paths.
        """
        # Some basic checks
        if file_keys is None and file_list is None:
            raise ValueError(
                "Must provide one of `file_keys` or `file_list` to process files."
            )
        if file_keys is not None and file_list is not None:
            raise ValueError(
                "Cannot provide both `file_keys` and `file_list`; provide only one."
            )
        if limit_num_files is not None and limit_num_files <= 0:
            raise ValueError(
                "If `limit_num_files` is provided, it must be larger than 0."
            )

        # When using a file list in text format, read it and parse to a list
        if file_list is not None:
            # If the file list is a text file, extract the list of paths
            if not os.path.isfile(file_list):
                raise FileNotFoundError(
                    "If the `file_list` arguments is provided, it must point to a "
                    "valid path to a text file with a file list."
                )
            with open(file_list, "r", encoding="utf-8") as f:
                file_keys = f.read().splitlines()

        # Convert the file keys to a list of file paths with glob
        assert file_keys is not None  # For the linter's sake
        paths = []
        if isinstance(file_keys, str):
            file_keys = [file_keys]
        for file_key in file_keys:
            if cls.is_remote_path(file_key):
                file_paths = [file_key]
            else:
                file_paths = glob.glob(file_key)
                if not file_paths:
                    raise FileNotFoundError(
                        f"File key {file_key} yielded no compatible path."
                    )
            for path in file_paths:
                if limit_num_files is not None and len(paths) >= limit_num_files:
                    break
                paths.append(path)

        return sorted(paths)

    def process_run_info(self) -> None:
        """Process the run information.

        Check the run information for duplicates and initialize a dictionary
        which map (run, subrun, event) triplets onto entry index.
        """
        # Check for duplicates
        if self.run_info is not None:
            if len(self.run_info) != self.num_entries:
                raise ValueError(
                    "Run information length must match the number of entries."
                )
            num_unique = len(np.unique(self.run_info, axis=0))
            if num_unique != len(self.run_info):
                raise ValueError(
                    "Cannot create a run map if (run, subrun, event) triplets "
                    "are not unique in the dataset. Abort."
                )

        # If run_info is set, flip it into a map from info to entry
        self.run_map = None
        if self.run_info is not None:
            self.run_map = {v: i for i, v in enumerate(self.run_info)}

    def process_entry_list(
        self,
        n_entry: int | None = None,
        n_skip: int | None = None,
        entry_list: str | list[int] | None = None,
        skip_entry_list: str | list[int] | None = None,
        run_event_list: str | list[list[int]] | None = None,
        skip_run_event_list: str | list[list[int]] | None = None,
        allow_missing: bool = False,
        entry_fraction_range: Sequence[float] | None = None,
        eligible_entries: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Create a list of entries that can be accessed by :meth:`__getitem__`.

        Parameters
        ----------
        n_entry : int, optional
            Maximum number of entries to load
        n_skip : int, optional
            Number of entries to skip at the beginning
        entry_list : Union[str, List[int]], optional
            List of integer entry IDs to add to the index. Can be passed
            as a file path or a list of integers
        skip_entry_list : Union[str, List[int]], optional
            List of integer entry IDs to skip from the index. Can be passed
            as a file path or a list of integers
        run_event_list: Union[str, List[List[int]]], optional
            List of (run, subrun, event) triplets to add to the index. Can be passed
            as a file path or a list of triplets
        skip_run_event_list: Union[str, List[List[int]]], optional
            List of (run, subrun, event) triplets to skip from the index. Can be passed
            as a file path or a list of triplets
        allow_missing : bool, default False
            If `True`, allows missing entries in the entry or event list
        entry_fraction_range : sequence[float], optional
            Half-open fractional range ``[start, stop)`` of the resolved entry
            order to select. Bounds must satisfy ``0 <= start < stop <= 1``.
        eligible_entries : sequence[int], optional
            Global source-domain entries eligible for ordinary selection.
            Format-specific filters use this initial constraint before numeric,
            fractional, explicit-entry or run/event selection is applied.

        Returns
        -------
        list
            List of integer entry IDs in the index
        """
        # Make sure the parameters are sensible
        selection_modes = (
            n_entry is not None or n_skip is not None,
            entry_list is not None or skip_entry_list is not None,
            run_event_list is not None or skip_run_event_list is not None,
            entry_fraction_range is not None,
        )
        if sum(selection_modes) > 1:
            raise ValueError(
                "Numerical, explicit-entry, run/event and fractional entry "
                "selection modes are mutually exclusive."
            )

        if entry_list and skip_entry_list:
            raise ValueError(
                "Cannot specify both `entry_list` and `skip_entry_list` at the same time."
            )

        if run_event_list and skip_run_event_list:
            raise ValueError(
                "Cannot specify both `run_event_list` and "
                "`skip_run_event_list` at the same time."
            )

        # A format-specific filter defines the ordered population on which
        # positional selectors operate. Explicit selectors remain expressed in
        # the original global source domain and are intersected below.
        available = np.arange(self.num_entries, dtype=np.int64)
        if eligible_entries is not None:
            eligible = np.asarray(eligible_entries)
            if eligible.dtype == bool:
                if eligible.shape != (self.num_entries,):
                    raise ValueError(
                        "Boolean `eligible_entries` must match `num_entries`."
                    )
                available = np.flatnonzero(eligible).astype(np.int64)
            else:
                available = eligible.astype(np.int64, copy=False)
                if available.ndim != 1:
                    raise ValueError("`eligible_entries` must be one-dimensional.")
                if np.any((available < 0) | (available >= self.num_entries)):
                    raise ValueError("Values in `eligible_entries` outside of bounds.")
                if len(np.unique(available)) != len(available):
                    raise ValueError("Values in `eligible_entries` must be unique.")

        # Retain the complete eligibility domain independently of any later
        # positional selection. Composite datasets use it to translate raw
        # source indexes onto compact caches.
        self.eligible_entry_index = available.copy()

        entry_index = available
        if entry_fraction_range is not None:
            try:
                if isinstance(entry_fraction_range, (str, bytes)):
                    raise TypeError
                start_value, stop_value = entry_fraction_range
            except (TypeError, ValueError):
                raise TypeError(
                    "`entry_fraction_range` must contain exactly two real numbers."
                ) from None
            if not all(isinstance(value, Real) for value in (start_value, stop_value)):
                raise TypeError(
                    "`entry_fraction_range` must contain exactly two real numbers."
                )

            start, stop = float(start_value), float(stop_value)
            if not np.isfinite([start, stop]).all() or not 0.0 <= start < stop <= 1.0:
                raise ValueError(
                    "`entry_fraction_range` must satisfy 0 <= start < stop <= 1."
                )

            # Flooring both boundaries produces adjacent, non-overlapping
            # partitions whose union covers the original entry order.
            lower = int(start * len(available))
            upper = int(stop * len(available))
            entry_index = available[lower:upper]

        elif n_entry or n_skip:
            resolved_skip = n_skip if n_skip else 0
            resolved_count = n_entry if n_entry else len(available) - resolved_skip
            if resolved_skip + resolved_count > len(available):
                raise ValueError(
                    f"Incompatibility between `n_entry` ({resolved_count}), "
                    f"`n_skip` ({resolved_skip}) and the number of eligible "
                    f"entries ({len(available)})."
                )
            entry_index = available[resolved_skip : resolved_skip + resolved_count]

        elif entry_list:
            requested = self.parse_entry_list(entry_list)
            if np.any((requested < 0) | (requested >= self.num_entries)):
                raise ValueError("Values in entry_list outside of bounds.")
            entry_index = requested[np.isin(requested, available)]

        elif run_event_list:
            self.process_run_info()
            if self.run_map is None:
                raise ValueError(
                    "Must build a run map to get entries by (run, subrun, event)."
                )
            run_event_list_tuple = self.parse_run_event_list(run_event_list)
            entry_list = []
            for r, s, e in run_event_list_tuple:
                if not allow_missing or (r, s, e) in self.run_map:
                    entry_list.append(self.get_run_event_index(r, s, e))

            requested = np.unique(entry_list).astype(np.int64)
            entry_index = requested[np.isin(requested, available)]

        elif skip_entry_list or skip_run_event_list:
            skip_entry_list_arr = None
            if skip_entry_list:
                skip_entry_list_arr = self.parse_entry_list(skip_entry_list)
                if np.any(
                    (skip_entry_list_arr < 0)
                    | (skip_entry_list_arr >= self.num_entries)
                ):
                    raise ValueError("Values in skip_entry_list outside of bounds.")

            elif skip_run_event_list:
                self.process_run_info()
                if self.run_map is None:
                    raise ValueError(
                        "Must build a run map to skip entries by (run, subrun, event)."
                    )
                skip_run_event_list_tuple = self.parse_run_event_list(
                    skip_run_event_list
                )
                skip_entry_list = []
                for r, s, e in skip_run_event_list_tuple:
                    if not allow_missing or (r, s, e) in self.run_map:
                        skip_entry_list.append(self.get_run_event_index(r, s, e))

                skip_entry_list_arr = np.array(skip_entry_list, dtype=int)

            if skip_entry_list_arr is not None:
                entry_index = available[~np.isin(available, skip_entry_list_arr)]

        if self.run_info is not None:
            run_info = [self.run_info[i] for i in entry_index]
            self.run_map = {value: i for i, value in enumerate(run_info)}

        if len(entry_index) == 0:
            raise IndexError(
                "No entries selected to load. Check the entry selection parameters."
            )

        logger.info("Total number of entries selected: %d\n", len(entry_index))

        self.entry_index = entry_index

    def get_run_event_index(self, run: int, subrun: int, event: int) -> int:
        """Returns an entry index corresponding to a specific
        (run, subrun, event) triplet.

        Parameters
        ----------
        run : int
            Run number
        subrun : int
            Subrun number
        event : int
            Event number

        Returns
        -------
        int
            Reader index associated with the requested event identifier.

        Raises
        ------
        ValueError
            If the reader was initialized without a run map.
        KeyError
            If the requested event identifier is absent from the map.
        """
        # Get the appropriate entry index
        if self.run_map is None:
            raise ValueError(
                "Must build a run map to get entries by (run, sunrun, event)."
            )
        if (run, subrun, event) not in self.run_map:
            raise KeyError(
                f"Could not find (run={run}, subrun={subrun}, event={event})."
            )

        return self.run_map[(run, subrun, event)]

    def get_file_path(self, idx: int) -> str:
        """Returns the path to the file corresponding to a specific entry.

        Parameters
        ----------
        idx : int
            Integer entry ID to access

        Returns
        -------
        str
            Path to the file
        """
        return self.file_paths[self.get_file_index(idx)]

    def get_file_index(self, idx: int) -> int:
        """Returns the index of the file corresponding to a specific entry.

        Parameters
        ----------
        idx : int
            Integer entry ID to access

        Returns
        -------
        int
            Index of the file in the file list
        """
        return int(self.file_index[self.entry_index[idx]])

    def get_file_entry_index(self, idx: int) -> int:
        """Returns the index of an entry within the file it lives in,
        provided a global index over the list of files.

        Parameters
        ----------
        idx : int
            Integer entry ID to access

        Returns
        -------
        int
            Index of the entry in the file
        """
        file_idx = self.get_file_index(idx)
        offset = self.file_offsets[file_idx]
        return int(self.entry_index[idx] - offset)

    @staticmethod
    def parse_entry_list(list_source: str | list[int]) -> np.ndarray:
        """Parses a list into an np.ndarray.

        The list can be passed as a simple python list or a path to a file
        which contains space or comma separated numbers (can be on multiple
        lines or not)

        Parameters
        ----------
        list_source : Union[str, List[int]]
            List as a python list or a text file path

        Returns
        -------
        np.ndarray
            List as a numpy array
        """
        if list_source is None:
            return np.empty(0, dtype=np.int64)

        if not np.isscalar(list_source):
            return np.asarray(list_source, dtype=int)

        if isinstance(list_source, str):
            if not os.path.isfile(list_source):
                raise FileNotFoundError("The list source file does not exist.")
            with open(list_source, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
                line_list = [l.replace(",", " ").split() for l in lines]
                list_source = [int(w) for l in line_list for w in l]

            return np.array(list_source, dtype=int)

        raise ValueError("List format not recognized. Must be a list or a file path.")

    @staticmethod
    def parse_run_event_list(
        list_source: str | list[list[int]],
    ) -> list[tuple[int, int, int]]:
        """Parses a list of (run, subrun, event) triplets into an np.ndarray.

        The list can be passed as a simple python list or a path to a file
        which contains one (run, subrun, event) pair per line.

        Parameters
        ----------
        list_source : Union[str, List[List[int]]]
            List as a python list or a text file path

        Returns
        -------
        List[Tuple[int, int, int]]
            List as a numpy array
        """
        if list_source is None:
            return []

        if isinstance(list_source, list):
            if not all(len(val) == 3 for val in list_source):
                raise ValueError(
                    "Each entry in the run-event list must have three integers."
                )
            return [(int(r), int(s), int(e)) for r, s, e in list_source]

        if isinstance(list_source, str):
            if not os.path.isfile(list_source):
                raise FileNotFoundError("The list source file does not exist.")
            with open(list_source, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
                line_list = [l.replace(",", " ").split() for l in lines]
                if not all(len(l) == 3 for l in line_list):
                    raise ValueError(
                        "Each line in the run-event list file must have three integers."
                    )
                return [(int(r), int(s), int(e)) for r, s, e in line_list]

        raise ValueError("List format not recognized.")
