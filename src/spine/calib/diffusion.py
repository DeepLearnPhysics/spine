"""Sparse charge transport on a bounded voxel grid."""

from __future__ import annotations

from copy import copy

import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.special import ndtr

from spine.constants import GHOST_SHP
from spine.geo import GeoManager

from .selection import VariationSelection, voxel_lookup


class GaussianDiffusion:
    """Distribute charge with a voxel-integrated Gaussian kernel."""

    def __init__(
        self,
        sigma: float | list[float],
        truncate: float = 3.0,
        threshold: float | None = None,
        expand: bool = True,
        normalize: bool = False,
    ) -> None:
        """Configure an additional spatial spread.

        Parameters
        ----------
        sigma : float or list
            Gaussian standard deviation in cm, scalar or one per axis.
            Zero disables spreading along that axis.
        truncate : float, default 3
            Cut each Gaussian at this many standard deviations.
        threshold : float, optional
            Drop voxels below this charge after summing all contributions.
        expand : bool, default True
            Allow previously unoccupied destinations.
        normalize : bool, default False
            Rescale all surviving voxels together to restore the input
            charge of this image after thresholding.
        """
        self.sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (3,))
        if not np.all(np.isfinite(self.sigma) & (self.sigma >= 0)):
            raise ValueError("Expected finite nonnegative diffusion widths.")
        if not 0 < truncate < np.inf:
            raise ValueError("Expected finite positive truncation.")
        if threshold is not None and not 0 <= threshold < np.inf:
            raise ValueError("Expected finite nonnegative threshold.")
        self.truncate = truncate
        self.threshold = threshold
        self.expand = expand
        self.normalize = normalize

    def _kernel(self, size, count):
        # Integrate each axis over voxel faces, including partial end bins.
        axes = []
        for width, n in zip(self.sigma / size, count):
            radius = min(n - 1, int(np.ceil(width * self.truncate - 0.5)))
            if radius == 0:
                axes.append(np.ones(1))
                continue
            faces = (np.arange(-radius, radius + 2) - 0.5) / width
            axes.append(np.diff(ndtr(faces.clip(-self.truncate, self.truncate))))
        kernel = np.einsum("i,j,k->ijk", *axes)
        offsets = np.argwhere(kernel > 0) - np.array(kernel.shape) // 2
        return offsets, kernel[kernel > 0]

    def __call__(self, coords, charge, meta, sources=None, module_id=0, selected=None):
        """Compute the sparse destination-by-source transport matrix.

        Parameters
        ----------
        coords : np.ndarray
            Distinct integer voxel coordinates, shape (N, 3).
        charge : np.ndarray
            Nonnegative source charges.
        meta : Meta
            Voxel pitch and grid dimensions.
        sources : np.ndarray, optional
            Detector IDs per voxel. New sites inherit the source of the
            largest kernel weight and cannot mix different source IDs.
        module_id : int, default 0
            Target detector module for an image translated during collation.
        selected : np.ndarray, optional
            Boolean mask of charge donors to diffuse. Other donors have
            identity transport, including through the charge cut.

        Returns
        -------
        np.ndarray
            Destination voxel coordinates.
        np.ndarray
            Resulting charge per destination.
        scipy.sparse.csr_matrix
            Transfer weights including any post-threshold normalization.

        Raises
        ------
        ValueError
            If normalization is requested but thresholding removes all
            charge from a nonempty signal.
        """
        count = np.asarray(meta.count, dtype=np.int64)
        size = np.asarray(meta.size, dtype=float)
        xyz = np.asarray(coords, dtype=np.int64)
        q = np.asarray(charge, dtype=float)
        if xyz.shape != (len(q), 3) or q.ndim != 1 or not np.array_equal(xyz, coords):
            raise ValueError("Expected one integer voxel coordinate per charge.")
        if not np.all(np.isfinite(q) & (q >= 0)):
            raise ValueError("Diffusion requires finite nonnegative charge.")
        if not np.all(np.isfinite(size) & (size > 0)) or np.any(count <= 0):
            raise ValueError("Invalid voxel grid.")
        if sources is not None and len(sources) != len(q):
            raise ValueError("Expected one detector source per voxel.")
        ids = np.ravel_multi_index(xyz.T, count)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Merge duplicate input voxels before diffusion.")
        if selected is not None:
            selected = np.asarray(selected)
            if selected.dtype != bool or selected.shape != q.shape:
                raise ValueError("Expected one boolean selection per input voxel.")
            if not selected.any():
                return xyz, q, eye(len(q), format="csr")
            if selected.all():
                selected = None
        offsets, weights = self._kernel(size, count)
        if len(offsets) == 1 or not len(q):
            matrix = eye(len(q), format="csr")
            dest = xyz
        else:
            # Generate only kernel-local pairs. Bound temporary coordinate
            # storage independently of the size of the detector image.
            blocks = []
            step = max(1, 500000 // len(offsets))
            for start in range(0, len(q), step):
                targets = xyz[start : start + step, None] + offsets
                i, k = np.nonzero(((targets >= 0) & (targets < count)).all(axis=2))
                flat = np.ravel_multi_index(targets[i, k].T, count)
                # Preserve background sites even for fixed occupancy and
                # source-boundary arbitration, but never spread their charge.
                if selected is not None:
                    keep = selected[i + start] | (flat == ids[i + start])
                    flat, i, k = flat[keep], i[keep], k[keep]
                blocks.append((flat, i + start, weights[k]))
            flat, col, weight = (np.concatenate(a) for a in zip(*blocks))
            del blocks
            if self.expand:
                sites, row = np.unique(flat, return_inverse=True)
                dest = np.column_stack(np.unravel_index(sites, count))
            else:
                order = ids.argsort()
                pos = np.searchsorted(ids[order], flat).clip(max=len(ids) - 1)
                keep = ids[order[pos]] == flat
                row, col, weight = order[pos[keep]], col[keep], weight[keep]
                dest = xyz

            # Apply the same position-based chamber assignment as calibration.
            # Test both ends so the center contribution is always retained.
            if GeoManager.is_initialized():
                geo = GeoManager.get_instance()
                cm = geo.translate(meta.to_cm(dest, center=True), 0, module_id)
                chamber = geo.get_closest_tpc(cm)
                center = (
                    np.searchsorted(sites, ids) if self.expand else np.arange(len(ids))
                )
                keep = chamber[row] == chamber[center[col]]
                row, col, weight = row[keep], col[keep], weight[keep]
                if self.expand:
                    used, row = np.unique(row, return_inverse=True)
                    dest = dest[used]

            if sources is not None:
                _, group = np.unique(sources, axis=0, return_inverse=True)
                group = group.reshape(-1)
                if group.max() > 0:
                    # Only actual kernel contributors can claim a new site.
                    # Break equal-weight ties by input order.
                    best = np.zeros(len(dest))
                    np.maximum.at(best, row, weight)
                    candidate = weight == best[row]
                    parent = np.full(len(dest), len(q))
                    np.minimum.at(parent, row[candidate], col[candidate])
                    keep = group[parent[row]] == group[col]
                    row, col, weight = row[keep], col[keep], weight[keep]
            # Normalize each input independently after all boundary cuts.
            weight /= np.bincount(col, weights=weight)[col]
            matrix = csr_matrix((weight, (row, col)), shape=(len(dest), len(q)))
        values = matrix @ q
        if self.threshold is not None:
            # At mixed destinations only selected contributions participate
            # in the cut and rescaling. Add back the identity columns intact.
            signal = q if selected is None else np.where(selected, q, 0)
            varied = values if selected is None else matrix @ signal
            keep = varied >= self.threshold
            if not np.all(keep):
                factor = 1.0
                total = signal.sum()
                if self.normalize and total > 0:
                    retained = varied[keep].sum()
                    if retained == 0:
                        raise ValueError(
                            "Cannot normalize diffusion after removing all charge. "
                            "Lower the threshold."
                        )
                    factor = total / retained
                if selected is None:
                    dest, matrix = dest[keep], matrix[keep]
                    matrix.data *= factor
                    values = values[keep] * factor
                else:
                    rows = np.repeat(np.arange(len(dest)), np.diff(matrix.indptr))
                    active = selected[matrix.indices]
                    matrix.data[active] *= factor * keep[rows[active]]
                    matrix.eliminate_zeros()
                    occupied = np.diff(matrix.indptr) > 0
                    dest, matrix = dest[occupied], matrix[occupied]
                    values = matrix @ q
        return dest, values, matrix


def _winner(matrix, charge, owners):
    """Select the strongest donor within the highest-charge particle."""
    if not matrix.shape[0]:
        return np.empty(0, dtype=np.int64)
    col = matrix.indices
    scores = matrix.data * charge[col]
    starts = matrix.indptr[:-1]
    if owners is not None:
        # Unassigned donors compete individually rather than as one particle.
        groups = np.where(owners >= 0, owners, -1 - np.arange(len(owners)))
        _, groups = np.unique(groups, return_inverse=True)
        groups = groups.reshape(-1)
        assignment = csr_matrix(
            (np.ones(len(groups)), (np.arange(len(groups)), groups))
        )
        votes = matrix @ assignment.multiply(charge[:, None])
        votes.sort_indices()
        best = np.asarray(votes.argmax(axis=1)).ravel()
        eligible = groups[col] == np.repeat(best, np.diff(matrix.indptr))
        scores = np.where(eligible, scores, -1)
    maxima = np.maximum.reduceat(scores, starts)
    tied = scores == np.repeat(maxima, np.diff(matrix.indptr))
    return col[
        np.minimum.reduceat(np.where(tied, np.arange(len(col)), len(col)), starts)
    ]


def diffuse_event(
    kernel,
    meta,
    data,
    sources=None,
    seg_label=None,
    clust_label=None,
    energy_label=None,
    charge_label=None,
    module_id=0,
    selection="all",
):
    """Transport a charge image and its aligned event products together.

    Parameters
    ----------
    kernel : GaussianDiffusion
        Configured charge transport.
    meta : Meta
        Event grid.
    data : TensorData
        Voxel image with charge in the first feature.
    sources : TensorData, optional
        Source identifiers aligned with the charge rows.
    seg_label : TensorData, optional
        Semantic truth including ghosts.
    clust_label : ClusterLabelData, optional
        Compact truth for non-ghost voxels.
    energy_label : TensorData, optional
        Energy values to transport with the same weights.
    charge_label : TensorData, optional
        Charge truth to transport with the same weights.
    module_id : int, default 0
        Target module for translated images.
    selection : str, default "all"
        Choose all, truth-associated or unassigned input voxels.

    Returns
    -------
    dict
        New event products on the destination grid.
    scipy.sparse.csr_matrix
        Destination-by-input transport fractions.
    """
    coords = data.coords
    if coords is None or not np.issubdtype(data.features.dtype, np.floating):
        raise ValueError("Expected voxel coordinates and floating-point charge.")
    q = data.features if data.features.ndim == 1 else data.features[:, 0]
    source_ids = None if sources is None else sources.features
    if (
        sources is not None
        and sources.coords is not None
        and not np.array_equal(sources.coords, coords)
    ):
        raise ValueError("Detector sources must align with input voxels.")
    lookup = None
    owners = None
    if clust_label is not None:
        lookup = voxel_lookup(coords, clust_label.coords, meta.count)
        valid = lookup >= 0
        owners = np.full(len(coords), -1, dtype=int)
        ids = (
            clust_label.particle_indexes
            if clust_label.particles is not None
            else clust_label.cluster_ids
        )
        owners[valid] = ids[lookup[valid]]
    selected = VariationSelection(selection).mask(coords, clust_label, meta, lookup)
    dest, values, matrix = kernel(coords, q, meta, source_ids, module_id, selected)
    donor = _winner(matrix, q, owners)

    def transfer(product, index, value=None):
        output = copy(product)
        output.features = product.features[index].copy()
        if product.coords is not None:
            output.coords = dest.astype(product.coords.dtype)
        if value is not None:
            if output.features.ndim == 1:
                output.features[:] = value
            else:
                output.features[:, 0] = value
        return output

    result = {"data": transfer(data, donor, values)}
    if sources is not None:
        result["sources"] = transfer(sources, donor)
    for name, product in (
        ("seg_label", seg_label),
        ("energy_label", energy_label),
        ("charge_label", charge_label),
    ):
        if product is None:
            continue
        if product.coords is None:
            if len(product) != len(coords):
                raise ValueError(f"{name} must align with input voxels.")
            index = np.arange(len(coords))
        else:
            index = voxel_lookup(coords, product.coords, meta.count)
            if np.any(index < 0):
                raise ValueError(f"Missing {name} rows for input voxels.")
        value = None
        if name != "seg_label":
            energy = product.features[index]
            value = matrix @ (energy if energy.ndim == 1 else energy[:, 0])
        elif clust_label is not None:
            shapes = product.features[index]
            if not np.array_equal(
                (shapes if shapes.ndim == 1 else shapes[:, 0]) < GHOST_SHP, valid
            ):
                raise ValueError("Cluster labels must match non-ghost semantic rows.")
        result[name] = transfer(product, index[donor], value)
    if clust_label is not None:
        keep = valid[donor]
        labels = copy(clust_label)
        labels.data = clust_label.data[lookup[donor[keep]]].copy()
        labels.data[:, :3] = dest[keep]
        labels.data[:, 3] = matrix[keep][:, valid] @ clust_label.values[lookup[valid]]
        result["clust_label"] = labels
    return result, matrix
