"""Voxel eligibility for detector-response variations."""

from enum import Enum

import numpy as np


def voxel_lookup(coords, other, count):
    """Map image rows into a possibly compact, reordered voxel product.

    Parameters
    ----------
    coords, other : np.ndarray
        Image and product voxel coordinates in the same grid.
    count : np.ndarray
        Grid dimensions.

    Returns
    -------
    np.ndarray
        Product row for each image voxel, or -1 for a missing label.
    """
    ids = np.ravel_multi_index(other.astype(np.int64).T, count)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Expected unique label coordinates.")
    if not len(ids):
        return np.full(len(coords), -1, dtype=int)
    target = np.ravel_multi_index(coords.astype(np.int64).T, count)
    order = np.argsort(ids)
    index = order[np.searchsorted(ids[order], target).clip(max=len(ids) - 1)]
    return np.where(ids[index] == target, index, -1)


class VariationSelection(str, Enum):
    """Select input voxels using original, unpropagated particle associations."""

    ALL = "all"
    TRUTH = "truth"
    UNASSIGNED = "unassigned"

    def mask(self, coords, labels, meta, lookup=None):
        """Resolve eligibility independently of the response estimator.

        Parameters
        ----------
        coords : np.ndarray
            Current voxel coordinates.
        labels : ClusterLabelData, optional
            Original compact cluster labels with particle indexes.
        meta : Meta
            Image geometry.
        lookup : np.ndarray, optional
            Precomputed coordinate match to the original label rows.

        Returns
        -------
        np.ndarray or None
            Boolean input mask, or None for unrestricted variations.
        """
        if self is self.ALL:
            return None
        if labels is None or labels.particles is None:
            raise ValueError(
                f"selection={self.value} requires original clust_label with particle information."
            )
        if lookup is None:
            lookup = voxel_lookup(coords, labels.coords, meta.count)
        assigned = lookup >= 0
        assigned[assigned] = labels.particle_indexes[lookup[assigned]] >= 0
        return assigned if self is self.TRUTH else ~assigned
