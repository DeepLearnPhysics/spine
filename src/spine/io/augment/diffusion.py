"""Spatial diffusion augmentation for sparse charge images."""

import numpy as np

from spine.calib.diffusion import GaussianDiffusion, diffuse_event
from spine.calib.selection import VariationSelection

from .base import AugmentBase
from .spatial import discover_spatial_products


class DiffusionAugment(AugmentBase):
    """Spread charge and propagate truth on an event's voxel grid."""

    name = "diffusion"

    def __init__(
        self, sigma, sigma_max=None, p=1.0, data_key="data", selection="all", **options
    ):
        """Configure fixed or uniformly sampled additional Gaussian widths.

        Parameters
        ----------
        sigma : float or list
            Fixed widths in cm or lower bounds when sampling.
        sigma_max : float or list, optional
            Upper bounds in cm. One uniform draw interpolates both endpoints.
        p : float, default 1
            Application probability per event.
        data_key : str, default 'data'
            Input charge image key.
        selection : str, default "all"
            Select "all", "truth" or "unassigned" input voxels using original
            particle associations.
        **options : dict
            Additional GaussianDiffusion options.
        """
        self.selection = VariationSelection(selection)
        self.kernel = GaussianDiffusion(sigma, **options)
        self.upper = None
        if sigma_max is not None:
            self.upper = GaussianDiffusion(sigma_max).sigma
            if np.any(self.upper < self.kernel.sigma):
                raise ValueError("sigma_max must be at least sigma.")
        if not 0 <= p <= 1:
            raise ValueError("Expected a probability in [0, 1].")
        self.p = p
        self.options = options
        self.data_key = data_key

    def apply(self, data, meta, keys, context):
        """Diffuse a reduced charge image and refresh spatial adapters.

        Parameters
        ----------
        data : dict
            Event products.
        meta : Meta
            Image geometry.
        keys : list
            Discovered spatial keys.
        context : dict
            Shared augmentation state.

        Returns
        -------
        tuple
            Updated products and unchanged metadata.
        """
        if self.p < 1 and np.random.random() >= self.p:
            return data, meta
        image = data[self.data_key]
        if image.features.ndim == 2 and image.features.shape[1] != 1:
            raise ValueError("Diffuse a single charge channel after hit rescaling.")
        kernel = self.kernel
        if self.upper is not None:
            width = kernel.sigma + np.random.random() * (self.upper - kernel.sigma)
            kernel = GaussianDiffusion(width, **self.options)
        labels = {
            key: data[key]
            for key in (
                "sources",
                "seg_label",
                "clust_label",
                "energy_label",
                "charge_label",
            )
            if key in data
        }
        result, _ = diffuse_event(
            kernel, meta, image, selection=self.selection, **labels
        )
        data[self.data_key] = result.pop("data")
        data.update(result)
        context["spatial"] = discover_spatial_products(data)
        return data, meta
