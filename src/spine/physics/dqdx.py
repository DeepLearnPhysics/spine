"""Estimate local charge density on a sparse voxel image."""

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from spine.math.graph import CSRGraph, csr_graph

__all__ = ["get_local_dqdx"]


def get_local_dqdx(
    points: np.ndarray,
    values: np.ndarray,
    particle_ids: np.ndarray | None = None,
    radius: float = 0.52,
    voxel_size: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate charge per unit length using a local principal axis.

    Parameters
    ----------
    points : np.ndarray
        (N, 3) distinct voxel centers in cm for one image.
    values : np.ndarray
        (N,) voxel charges. The output uses the same charge unit per cm.
    particle_ids : np.ndarray, optional
        (N,) particle indexes. Prefer neighbors with the same nonnegative
        index. Fall back to the full neighborhood if none are available.
    radius : float, default 0.52
        Inclusive neighborhood radius in cm.
    voxel_size : float, default 0.3
        Cubic voxel pitch in cm.

    Returns
    -------
    np.ndarray
        (N,) local charge densities. Isolated voxels and tied principal
        axes have NaN density.
    np.ndarray
        (N, 3) unoriented unit axes, NaN where unresolved.
    np.ndarray
        (N,) mask indicating use of same-particle neighbors.
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if points.shape != (len(points), 3) or values.shape != (len(points),):
        raise ValueError("Expected (N, 3) points and (N,) values.")
    if not (0 < radius < np.inf and 0 < voxel_size < np.inf):
        raise ValueError("Radius and voxel size must be finite and positive.")
    if particle_ids is None:
        particle_ids = np.full(len(points), -1, dtype=np.int64)
    particle_ids = np.asarray(particle_ids, dtype=np.int64)
    if particle_ids.shape != values.shape:
        raise ValueError("Expected one particle index per voxel.")

    edges = cKDTree(points).query_pairs(radius, output_type="ndarray")
    graph = csr_graph(edges, len(points), directed=False)
    return _local_dqdx(points, values, particle_ids, graph, voxel_size)


@nb.njit(cache=True)
def _local_dqdx(
    points: np.ndarray,
    values: np.ndarray,
    particle_ids: np.ndarray,
    graph: CSRGraph,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate one unweighted PCA per resolved voxel on a shared graph."""
    density = np.full(len(points), np.nan)
    axes = np.full(points.shape, np.nan)
    matched = np.zeros(len(points), dtype=np.bool_)
    for i in range(len(points)):
        neighbors = graph[i]
        if not len(neighbors):
            continue
        if particle_ids[i] >= 0:
            same = neighbors[particle_ids[neighbors] == particle_ids[i]]
            if len(same):
                neighbors = same
                matched[i] = True

        # The central voxel contributes a zero displacement to both moments.
        offsets = points[neighbors] - points[i]
        sums = offsets.sum(axis=0)
        scatter = offsets.T @ offsets - np.outer(sums, sums) / (len(neighbors) + 1)
        eigenvalues, vectors = np.linalg.eigh(scatter)
        # A tied leading eigenvalue has no stable direction relative to drift.
        if eigenvalues[2] - eigenvalues[1] <= 1e-10 * eigenvalues[2]:
            continue
        axis = vectors[:, 2]
        projection = offsets @ axis
        span = max(0.0, projection.max()) - min(0.0, projection.min())
        # Extend the center-to-center span by one mean voxel crossing length.
        length = span + voxel_size / np.abs(axis).sum()
        density[i] = (values[i] + values[neighbors].sum()) / length
        axes[i] = axis
    return density, axes, matched
