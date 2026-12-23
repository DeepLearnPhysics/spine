"""Spatial diffusion on deghosted voxel images."""

from typing import Any

import numpy as np

from spine.calib.diffusion import GaussianDiffusion, diffuse_event
from spine.calib.selection import VariationSelection
from spine.data import ClusterLabelBatch, TensorBatch, TensorData

from ..point import PointBatch
from ..registry import ProviderSpec, register_provider
from ..stage import ChainStage
from ..state import ChainState, StageResult


class DiffusionStage(ChainStage):
    """Apply a fixed detector variation before calibration and segmentation."""

    requires = frozenset({"point_data", "meta"})
    optional = frozenset({"seg_label", "clust_label", "energy_label"})
    provides = frozenset({"point_data"})
    replaces = provides | optional

    def __init__(self, name: str, selection: str = "all", **config: Any) -> None:
        """Configure the diffusion stage.

        Parameters
        ----------
        name : str
            Stage name.
        selection : str, default "all"
            Select "all", "truth" or "unassigned" input voxels using original
            particle associations.
        **config : dict
            GaussianDiffusion parameters.
        """
        super().__init__(name)
        self.selection = VariationSelection(selection)
        if self.selection is not VariationSelection.ALL:
            self.requires = self.requires.union({"clust_label"})
        self.kernel = GaussianDiffusion(**config)

    def forward(self, state: ChainState) -> StageResult:
        """Transport charge and truth while preserving original inputs.

        Parameters
        ----------
        state : ChainState
            Deghosted charge and optional original truth.

        Returns
        -------
        StageResult
            New point domain, aligned truth and sparse transport triplets.
        """
        points = state.require("point_data")
        if (
            points.orig_index is None
            or points.data_calib is not None
            or "seg_pred" in state
        ):
            raise ValueError(
                "Place diffusion after deghosting and before calibration and segmentation."
            )
        meta = state.require("meta")
        data = points.data_q.to_numpy()
        if len(meta) == 0 or data.batch_size % len(meta):
            raise ValueError("Metadata must evenly cover the charge batch.")
        repeat = data.batch_size // len(meta)
        original = points.orig_index.to_numpy()
        tensors = {key: state.require(key) for key in self.optional if key in state}
        if points.sources is not None:
            tensors["sources"] = points.sources
        arrays = {key: value.to_numpy() for key, value in tensors.items()}
        events, links = [], []
        for i in range(data.batch_size):
            labels = {}
            for key, batch in arrays.items():
                if key == "clust_label":
                    labels[key] = batch[i]
                else:
                    product = batch.event(i)
                    if (
                        key != "sources"
                        and product.coords is None
                        and len(product) != len(data[i])
                    ):
                        product.features = product.features[original[i]]
                    labels[key] = product
            # The new image has charge only. Wire-hit IDs have no meaning
            # for a site formed from several original voxels.
            image = TensorData(data.values[i], coords=data.coords[i])
            event, matrix = diffuse_event(
                self.kernel,
                meta[i // repeat],
                image,
                module_id=i % repeat,
                selection=self.selection,
                **labels,
            )
            events.append(event)
            edges = matrix.tocoo()
            links.append(
                np.column_stack((edges.row, original[i][edges.col], edges.data))
            )

        def pack(key, reference):
            rows = [event[key] for event in events]
            if key == "clust_label":
                rows = [TensorData(row.features, coords=row.coords) for row in rows]
            batch = TensorBatch.from_data_list(rows)
            return batch.to_tensor(device=reference.device, dtype=reference.dtype)

        charge = pack("data", points.data_q)
        products = {}
        outputs = {
            "diffusion_map": TensorBatch.from_list(links).to_tensor(
                device=charge.device
            )
        }
        for key, reference in tensors.items():
            if key == "sources":
                continue
            if key == "clust_label":
                value = ClusterLabelBatch(
                    pack(key, reference.data), reference.particles, reference.meta
                )
            else:
                value = pack(key, reference)
            products[key] = value
            outputs[key + "_diffused"] = value
        sources = None if points.sources is None else pack("sources", points.sources)
        # A selection index cannot represent a many-to-many transformation.
        products["point_data"] = PointBatch(
            charge, charge, sources=sources, adapted=True
        )
        return StageResult(products, outputs)


def build_diffusion_stage(name: str, config: dict[str, Any], _owner: Any) -> ChainStage:
    """Build the spatial diffusion provider.

    Parameters
    ----------
    name : str
        Stage name.
    config : dict
        Kernel settings.
    _owner : object
        Unused full-chain owner.

    Returns
    -------
    ChainStage
        Configured detector variation.
    """
    return DiffusionStage(name, **config)


PROVIDER_SPEC = register_provider(ProviderSpec("diffusion", build_diffusion_stage))
