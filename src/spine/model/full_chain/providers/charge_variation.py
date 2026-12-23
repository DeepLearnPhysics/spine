"""Apply a local detector response variation to deghosted charge."""

from __future__ import annotations

from typing import Any

import numpy as np

from spine.calib import CalibrationManager
from spine.calib.selection import VariationSelection
from spine.calib.variation import ChargeVariation

from ..label import ClusterLabelAdapter
from ..registry import ProviderSpec, register_provider
from ..stage import ChainStage
from ..state import ChainState, StageResult


class ChargeVariationStage(ChainStage):
    """Scale input charge before nominal calibration and segmentation."""

    requires = frozenset({"point_data", "meta"})
    optional = frozenset({"run_info"})
    provides = replaces = frozenset({"point_data"})

    def __init__(
        self,
        name: str,
        calibration: dict[str, Any],
        use_labels: bool = False,
        selection: str = "all",
        **variation: Any,
    ) -> None:
        """Build the auxiliary charge calibration and local response.

        Parameters
        ----------
        name : str
            Stage name.
        calibration : dict
            Corrections taking the input charge to electrons for estimation.
        use_labels : bool, default False
            Restrict neighborhoods using deghosting-only truth adaptation.
        selection : str, default "all"
            Select "all", "truth" or "unassigned" input voxels using original
            particle associations.
        **variation : dict
            Options for :class:`spine.calib.variation.ChargeVariation`.
        """
        super().__init__(name)
        self.selection = VariationSelection(selection)
        if self.selection is not VariationSelection.ALL:
            self.requires = self.requires.union({"clust_label"})
        self.calibrator = CalibrationManager(**calibration)
        modules = list(self.calibrator.module_names.values())
        if (
            set(modules) - {"gain", "lifetime", "transparency"}
            or modules.count("gain") + int(calibration.get("gain_applied", False)) != 1
        ):
            raise ValueError(
                "Estimate electrons with gain or gain_applied and optional lifetime/transparency corrections."
            )
        self.variation = ChargeVariation(**variation)
        self.adapter = ClusterLabelAdapter() if use_labels else None
        if use_labels:
            self.requires = self.requires.union({"clust_label", "seg_label"})
        elif "proton" in self.variation.responses:
            raise ValueError("Proton variations require use_labels=True.")

    def forward(self, state: ChainState) -> StageResult:
        """Estimate density on corrected charge and scale only the input charge."""
        points = state.require("point_data")
        if points.orig_index is None or points.data_calib is not None:
            raise ValueError(
                "Place charge_variation after deghosting and before calibration."
            )
        original = None
        if self.selection is not VariationSelection.ALL:
            original = state.require("clust_label").to_numpy()
        labels = None
        if self.adapter is not None:
            labels = self.adapter(
                state.require("clust_label"),
                state.require("seg_label"),
                orig_index=points.orig_index,
            ).to_numpy()
            if labels.particles is None or "pid" not in labels.particles:
                raise ValueError(
                    "Charge variation requires cluster labels with particle information."
                )

        data = points.data_q.to_numpy()
        sources = None if points.sources is None else points.sources.to_numpy()
        meta = state.require("meta")
        if len(meta) == 0 or data.batch_size % len(meta):
            raise ValueError("Metadata must evenly cover the charge batch.")
        repeat = data.batch_size // len(meta)
        run_info = state.get("run_info")
        geo = self.calibrator.geo
        coords = data.coords
        values = data.values
        varied = values.tensor.copy()
        for i in range(data.batch_size):
            event_id, module_id = divmod(i, repeat)
            image = meta[event_id]
            if not np.allclose(image.size, image.size[0]):
                raise ValueError("Local charge variation requires cubic voxels.")
            if len(values[i]) == 0:
                continue
            source = None if sources is None else sources[i]
            run_id = None if run_info is None else run_info[event_id].run
            xyz = geo.translate(
                image.to_cm(coords[i].astype(np.float64), center=True), 0, module_id
            )
            _, electrons = self.calibrator(xyz, values[i], source, run_id)
            chambers = (
                geo.get_chambers(source)
                if source is not None
                else geo.get_closest_tpc(xyz)
            )
            selected = self.selection.mask(
                coords[i], None if original is None else original[i], image
            )
            event_labels = None if labels is None else labels[i]
            start = data.edges[i]
            for tpc in np.unique(chambers):
                index = np.flatnonzero(chambers == tpc)
                scale = self.variation.scales(
                    xyz[index],
                    electrons[index],
                    geo.tpc.chambers[tpc].drift_dir,
                    image.size[0],
                    (
                        None
                        if event_labels is None
                        else event_labels.particle_indexes[index]
                    ),
                    None if event_labels is None else event_labels.pids[index],
                    selected=None if selected is None else selected[index],
                )
                varied[start + index] *= scale

        return StageResult({"point_data": points.with_charge(varied)})


def build_charge_variation_stage(
    name: str, config: dict[str, Any], _owner: Any
) -> ChainStage:
    """Build a charge variation without adding trainable modules.

    Parameters
    ----------
    name : str
        Stage name.
    config : dict
        Auxiliary calibration and charge response settings.
    _owner : object
        Unused full-chain module owner.

    Returns
    -------
    ChainStage
        Configured charge variation stage.
    """
    return ChargeVariationStage(name, **config)


PROVIDER_SPEC = register_provider(
    ProviderSpec("charge_variation", build_charge_variation_stage)
)
