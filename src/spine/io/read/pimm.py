"""Event access to aligned PIMM detector hits and label tables."""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, ClassVar

import h5py
import numpy as np

from .base import ReaderBase

__all__ = ["PIMMReader"]


class PIMMReader(ReaderBase):
    """Delegate detector decoding and truth associations to ``pimm-data``.

    The upstream dataset joins readout and label files by task and event identity.
    SPINE reads its untransformed NumPy products, preserving particle-table
    row indexes until SPINE collation.
    """

    name: ClassVar[str] = "pimm"

    # Public discovery options mirror the upstream dataset API.
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        data_root: str = ".",
        tasks: str | list[str] = "*",
        input_mode: str = "hits",
        volume: int | None = None,
        on_sensor_only: bool = True,
        keys: Sequence[str] | None = None,
        file_keys: str | list[str] | None = None,
        file_list: str | None = None,
        **selection: Any,
    ) -> None:
        """Index paired detector-hit and label shards.

        Parameters
        ----------
        data_root : str, default "."
            Production campaign data directory, containing jaxtpc_pixel,
            supera_pixel and optionally edepsim subdirectories.
        tasks : str or list[str], default "*"
            Task tokens or glob patterns, such as j000000-000004.
        input_mode : str, default "hits"
            Actual sensor image (sensor) or per-group contributions (hits).
        volume : int, optional
            Restrict input to one detector volume.
        on_sensor_only : bool, default True
            For hits input, delegate selection of contributions on retained
            sensor cells to PIMM. Disable only for contribution diagnostics.
        keys : sequence[str], optional
            Only ``pimm`` is supported: it is one aligned upstream event.
        file_keys : str or list[str], optional
            Hit shard paths or globs within the campaign, instead of tasks.
        file_list : str, optional
            Text file listing the hit shards assigned to this process.
        **selection : dict
            Standard ReaderBase entry selection. No run/subrun is invented.
        """
        if keys is not None and set(keys) != {"pimm"}:
            raise ValueError("PIMMReader exposes the aligned 'pimm' event product.")
        if input_mode not in ("sensor", "hits"):
            raise ValueError("input_mode must be sensor or hits.")
        self.input_mode = input_mode
        try:
            backend = import_module("pimm_data")
        except ImportError as err:
            raise ImportError(
                "PIMM input requires the optional spine[pimm] extra."
            ) from err

        selected = None
        if file_keys is not None or file_list is not None:
            if tasks != "*":
                raise ValueError("Select PIMM inputs by tasks or hit files, not both.")
            self.process_file_paths(file_keys=file_keys, file_list=file_list)
            selected = [Path(p).resolve() for p in self.file_paths]
            tasks = []
            for path in selected:
                folder = path.parent.parent.name
                if path.parent.name != "hits" or not folder.startswith("jaxtpc_pixel_"):
                    raise ValueError(f"Expected a PIMM pixel hits shard, got {path}.")
                tasks.append(folder.removeprefix("jaxtpc_pixel_"))
            if not tasks or len(set(tasks)) != len(tasks):
                raise ValueError("Expected one hits shard per distinct PIMM task.")

        # Keep LE ownership. PID and interaction come from the particle table,
        # so they need no additional per-hit arrays.
        self.dataset = backend.JAXTPCDataset(
            data_root=data_root,
            readout="pixel",
            tasks=tasks,
            modalities=("hits" if input_mode == "hits" else "sensor",),
            hits_on_sensor_only=input_mode == "hits" and on_sensor_only,
            sensor_group=input_mode == "sensor",
            labels=(
                "segment_fragment",
                "segment_motif",
                "instance_fragment",
                "instance_particle",
            ),
            le_is_stuff=False,
            volume=volume,
            allow_partial=False,
        )
        reader = self.dataset.hits_reader
        self.file_paths = list(reader.h5_files)
        if selected is not None and selected != [
            Path(p).resolve() for p in self.file_paths
        ]:
            self.close()
            raise ValueError(
                "Resolved PIMM files differ from the requested hit shards."
            )
        counts = np.array([len(index) for index in reader.indices])
        self.num_entries = int(counts.sum())
        self.file_offsets = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)
        self.file_index = np.repeat(np.arange(len(counts)), counts)
        self.process_entry_list(**selection)

        self.metadata = [
            self._read_metadata(path) for path in self.dataset.label_reader.h5_files
        ]

    @staticmethod
    def _read_metadata(path: str) -> dict[str, Any]:
        """Read the small detector-geometry attributes from a label shard.

        Parameters
        ----------
        path : str
            Production Supera label shard path.

        Returns
        -------
        dict
            Pixel geometry and coordinate/value conventions.
        """
        with h5py.File(path, "r") as file:
            attrs: dict[str, Any] = dict(file.attrs)
        geometry = attrs.get("pixel_geometry")
        return {
            "pixel_geometry": json.loads(geometry) if geometry is not None else None,
            "hit_x_from": attrs.get("hit_x_from"),
            "hit_energy": attrs.get("hit_energy"),
        }

    def get(self, idx: int) -> dict[str, Any]:
        """Read one aligned event and its physical source identity.

        Parameters
        ----------
        idx : int
            Index in SPINE's selected entry list.

        Returns
        -------
        dict
            Nested ``pimm`` event and standard source provenance.
        """
        entry = int(self.entry_index[idx])
        file_index, event_num = self.dataset.hits_reader.locate(entry)
        label_index, label_entry = self.dataset.label_reader.locate(entry)
        event = self.dataset.get_data(entry)
        # Parsers consume one aligned pixel image regardless of its source.
        event["image"] = event.pop("hits" if self.input_mode == "hits" else "sensor")
        event["metadata"] = self.metadata[label_index]
        identity = self.dataset.hits_reader.event_id_of(entry)
        event["identity"] = {"entry": event_num}
        if identity is not None:
            event["identity"]["event_id"] = identity
        # PIMM exposes the truth tables but not the per-event job attributes.
        # Preserve the stored identities without deriving run/subrun numbers.
        with h5py.File(self.dataset.label_reader.h5_files[label_index], "r") as file:
            attrs: dict[str, Any] = dict(file[f"entry_{label_entry:06d}"].attrs)
            for key in ("job_id", "job_event"):
                if key in attrs:
                    event["identity"][key] = int(attrs[key])
        result = {
            "index": idx,
            "file_index": file_index,
            "file_entry_index": event_num,
            "pimm": event,
        }
        result.update(self.get_source_provenance(file_index, event_num))
        return result

    def close(self) -> None:
        """Release upstream HDF5 handles before leaving a worker."""
        self.dataset.hits_reader.close()
        self.dataset.label_reader.close()
        self.dataset.step_deposit_reader.close()
        if self.dataset.sensor_reader is not None:
            self.dataset.sensor_reader.close()

    def __getstate__(self) -> dict[str, Any]:
        """Drop live handles before pickling for spawned loader workers."""
        self.close()
        return self.__dict__.copy()
