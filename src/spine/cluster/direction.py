"""Cluster direction and local energy-deposition measurements."""

# Numerical kernels intentionally expose their scalar controls directly and
# keep intermediate quantities named alongside the derivation.
# pylint: disable=not-an-iterable,too-many-arguments
# pylint: disable=too-many-positional-arguments,too-many-locals

from __future__ import annotations

from collections.abc import Sequence

import numba as nb
import numpy as np

import spine.math as sm
from spine.data import ArrayLike, ClusterLabelBatch, IndexBatch, TensorBatch
from spine.utils.jit import numbafy

__all__ = [
    "cluster_dedx",
    "cluster_dedx_dir",
    "cluster_direction",
    "get_cluster_dedxs",
    "get_cluster_dedxs_batch",
    "get_cluster_directions",
    "get_cluster_directions_batch",
    "get_cluster_endpoint_features",
]


def get_cluster_directions_batch(
    data: ClusterLabelBatch | TensorBatch,
    starts: TensorBatch,
    clusts: IndexBatch,
    max_dist: float = -1.0,
    optimize: bool = False,
) -> TensorBatch:
    """Batched version of :func:`get_cluster_directions`.

    Parameters
    ----------
    data : TensorBatch
        Batch of cluster label data tensor
    starts : TensorBatch
        (C, 3) Start points w.r.t. which to estimate the direction
    clusts : IndexBatch
        (C) List of cluster indexes
    max_dist : float, default -1.0
        Neighborhood radius around the point used to estimate the direction
    optimize : bool, default False
        If `True`, the neighborhood radius is optimized on the fly for
        each cluster.

    Returns
    -------
    TensorBatch
        (C, 3) List of cluster directions
    """
    dirs = get_cluster_directions(
        data.coords.tensor, starts.tensor, clusts.index_list, max_dist, optimize
    )

    return TensorBatch(dirs, clusts.counts)


def get_cluster_dedxs_batch(
    data: ClusterLabelBatch | TensorBatch,
    starts: TensorBatch,
    clusts: IndexBatch,
    max_dist: float = -1.0,
) -> TensorBatch:
    """Batched version of :func:`get_cluster_dedxs`.

    Parameters
    ----------
    data : TensorBatch
        Batch of cluster label data tensor
    starts : TensorBatch
        (C, 3) Start points w.r.t. which to estimate the direction
    clusts : IndexBatch
        (C) List of cluster indexes
    max_dist : float, default -1.0
        Neighborhood radius around the point used t compute the dE/dx

    Returns
    -------
    TensorBatch
        (C) List of cluster dE/dx value close to the start points
    """
    dedxs = get_cluster_dedxs(
        data.coords.tensor,
        data.values.tensor,
        starts.tensor,
        clusts.index_list,
        max_dist,
    )

    return TensorBatch(dedxs, clusts.counts)


@numbafy(
    cast_args=["coords", "starts"],
    list_args=["clusts"],
    keep_torch=True,
    ref_arg="coords",
)
def get_cluster_directions(
    coords: ArrayLike,
    starts: ArrayLike,
    clusts: Sequence[ArrayLike],
    max_dist: float = -1.0,
    optimize: bool = False,
) -> ArrayLike:
    """Estimates the direction of each cluster.

    Parameters
    ----------
    coords : np.ndarray
        Voxel coordinates.
    starts : np.ndarray
        (C, 3) Start points w.r.t. which to estimate the direction
    clusts : List[np.ndarray]
        (C) List of cluster indexes
    max_dist : float, default -1.0
        Neighborhood radius around the point used to estimate the direction
    optimize : bool, default False
        If `True`, the neighborhood radius is optimized on the fly for
        each cluster.

    Returns
    -------
    torch.tensor:
        (C, 3) Direction vector of each cluster, with the same dtype as
        ``starts``
    """
    if len(clusts) == 0:
        return np.empty(starts.shape, dtype=starts.dtype)
    if coords.shape[1] != 3:
        raise ValueError("Cluster directions require three-dimensional coordinates.")
    return _get_cluster_directions(coords, starts, clusts, max_dist, optimize)


@nb.njit(parallel=True, cache=True)
def _get_cluster_directions(
    voxels: np.ndarray,
    starts: np.ndarray,
    clusts: Sequence[np.ndarray],
    max_dist: float = -1.0,
    optimize: bool = False,
) -> np.ndarray:

    dirs = np.empty(starts.shape, starts.dtype)
    ids = np.arange(len(clusts)).astype(np.int64)
    for k in nb.prange(len(clusts)):
        dirs[k] = cluster_direction(
            voxels[clusts[ids[k]]], starts[k], max_dist, optimize
        )

    return dirs


@nb.njit(cache=True)
def _largest_eigenvalue(a: np.ndarray, trace: float) -> float:
    """Find the largest eigenvalue of a symmetric three-dimensional covariance.

    Parameters
    ----------
    a : np.ndarray
        (3, 3) Covariance matrix. Only the lower triangle is read.
    trace : float
        Sum of the diagonal entries of the matrix.

    Returns
    -------
    float
        Largest eigenvalue of the covariance matrix.
    """
    # Center the spectrum on zero and scale the squared Frobenius norm
    # to six. An isotropic covariance has three equal eigenvalues.
    q = trace / 3.0
    x, y, z = a[0, 0] - q, a[1, 1] - q, a[2, 2] - q
    b, c, d = a[1, 0], a[2, 0], a[2, 1]
    p = np.sqrt((x * x + y * y + z * z + 2.0 * (b * b + c * c + d * d)) / 6.0)
    if p == 0.0:
        return q

    # Solve the depressed cubic for the largest root. At repeated roots
    # roundoff can take the inverse cosine argument outside its domain.
    det = x * y * z + 2.0 * b * c * d - x * d * d - y * c * c - z * b * b
    r = det / (2.0 * p * p * p)
    return q + 2.0 * p * np.cos(np.arccos(min(1.0, max(-1.0, r))) / 3.0)


@nb.njit(cache=True)
def cluster_direction(
    voxels: np.ndarray,
    start: np.ndarray,
    max_dist: float = -1.0,
    optimize: bool = False,
) -> np.ndarray:
    """Estimates the orientation of a cluster.

    By default, this is the normalized mean direction from the cluster start
    to its voxels. A positive ``max_dist`` restricts the estimate to a local
    neighborhood. With ``optimize=True``, the function selects the
    neighborhood that minimizes transverse spread about the direction.

    Parameters
    ----------
    voxels : np.ndarray
        (N, 3) Voxel coordinates
    start : np.ndarray
        ``(3,)`` point from which to estimate the direction.
    max_dist : float, default -1.0
        Neighborhood radius around the point used to estimate the direction
    optimize : bool, default False
        If `True`, the neighborhood radius is optimized on the fly for
        each cluster.

    Returns
    -------
    np.ndarray
        (3) Direction vector
    """
    if voxels.shape[1] != 3:
        raise ValueError("Input must contain three-dimensional coordinates.")

    # ``start`` may be a non-contiguous view of a batched point array. Numba
    # requires a contiguous view before reshaping it into a one-row matrix.
    start_row = np.ascontiguousarray(start).reshape(1, -1)

    # Reuse the distances when ordering points inside a fixed radius.
    if max_dist > 0 or (optimize and len(voxels) > 2):
        dist_mat = sm.distance.cdist(start_row, voxels)[0]

    if max_dist > 0:
        keep = dist_mat <= max(max_dist, np.min(dist_mat))
        voxels = voxels[keep]
        if optimize:
            dist_mat = dist_mat[keep]

    # If optimize is set, select the radius by minimizing the transverse spread
    if optimize and len(voxels) > 2:
        # Order the cluster points by increasing distance to the start point
        order = np.argsort(dist_mat)
        voxels = voxels[order]

        # Accumulate in double precision. Small changes in transverse
        # spread can change which radius maximizes the score.
        labels = -np.ones(len(voxels), dtype=np.float64)
        initial = voxels[:3].astype(np.float64)
        meank = sm.mean(initial, 0)
        covk = (np.transpose(initial - meank) @ (initial - meank)) / 3
        delta = np.empty(3, dtype=np.float64)
        for i in range(2, len(voxels)):
            # The sum of all eigenvalues is the trace.
            trace = covk[0, 0] + covk[1, 1] + covk[2, 2]
            longitudinal = _largest_eigenvalue(covk, trace)
            transverse = trace - longitudinal
            labels[i] = (
                np.sqrt(longitudinal / transverse)
                if longitudinal > 0.0 and transverse > 1e-6 * longitudinal
                else 0.0
            )

            # If the value is the same as the previous, choose this one
            if labels[i] == labels[i - 1]:
                labels[i - 1] = -1.0

            # Update the mean and lower triangle in place. The residual
            # is measured from the updated mean, hence the divisor count.
            if i != len(voxels) - 1:
                count = float(i + 1)
                size = float(i + 2)
                for j in range(3):
                    meank[j] = (count * meank[j] + voxels[i + 1, j]) / size
                    delta[j] = voxels[i + 1, j] - meank[j]

                for j in range(3):
                    for k in range(j + 1):
                        covk[j, k] = (
                            count * covk[j, k] / size + delta[j] * delta[k] / count
                        )

        # Subselect voxels that are most track-like
        max_id = np.argmax(labels)
        voxels = voxels[: max_id + 1]

    # If no voxels were selected, return dummy value
    if len(voxels) == 0 or (len(voxels) == 1 and np.all(voxels[0] == start)):
        return np.array([1.0, 0.0, 0.0], dtype=voxels.dtype)

    # Compute mean direction with respect to start point, normalize it
    rel_voxels = np.empty((len(voxels), 3), dtype=voxels.dtype)
    for i, voxel in enumerate(voxels):
        rel_voxels[i] = voxel - start

    mean = sm.mean(rel_voxels, 0)
    norm = np.sqrt(np.sum(mean**2))
    if norm:
        return mean / norm

    return mean


@numbafy(
    cast_args=["coords", "values", "starts"],
    list_args=["clusts"],
    keep_torch=True,
    ref_arg="coords",
)
def get_cluster_dedxs(
    coords: ArrayLike,
    values: ArrayLike,
    starts: ArrayLike,
    clusts: Sequence[ArrayLike],
    max_dist: float = -1.0,
    anchor: bool = False,
) -> ArrayLike:
    """Computes the initial local dE/dxs of each cluster.

    Parameters
    ----------
    coords : np.ndarray
        Voxel coordinates.
    values : np.ndarray
        Value deposited at each voxel.
    starts : np.ndarray
        (C, 3) Start points w.r.t. which to estimate the local dE/dxs
    clusts : List[np.ndarray]
        (C) List of cluster indexes
    max_dist : float, default -1.0
        Neighborhood radius around the point used to compute the dE/dx
    anchor : bool, default False
        If true, anchor the start point to the closest cluster point

    Returns
    -------
    np.ndarray
        (C) Local dE/dx values for each cluster
    """
    if len(clusts) == 0:
        return np.empty(0, dtype=coords.dtype)

    return _get_cluster_dedxs(
        coords,
        values,
        starts,
        clusts,
        max_dist,
        anchor,
    )


@nb.njit(parallel=True, cache=True)
def _get_cluster_dedxs(
    voxels: np.ndarray,
    values: np.ndarray,
    starts: np.ndarray,
    clusts: Sequence[np.ndarray],
    max_dist: float = -1.0,
    anchor: bool = False,
) -> np.ndarray:

    dedxs = np.empty(len(clusts), voxels.dtype)
    ids = np.arange(len(clusts)).astype(np.int64)
    for k in nb.prange(len(clusts)):
        dedxs[k] = cluster_dedx(
            voxels[clusts[ids[k]]],
            values[clusts[ids[k]]],
            starts[k],
            max_dist,
            anchor,
        )

    return dedxs


@nb.njit(cache=True)
def cluster_dedx(
    voxels: np.ndarray,
    values: np.ndarray,
    start: np.ndarray,
    max_dist: float = 5.0,
    anchor: bool = False,
) -> float:
    """Computes the initial local dE/dx of a cluster.

    Parameters
    ----------
    voxels : np.ndarray
        (N, 3) Voxel coordinates
    values : np.ndarray
        (N) Voxel values
    start : np.ndarray
        (3) Start point w.r.t. which to compute the local dE/dx
    max_dist : float, default 5.0
        Neighborhood radius around the point used to compute the dE/dx
    anchor : bool, default False
        If true, project the start point onto the cluster before measuring.
    anchor : bool, default False
        If true, anchor the start point to the closest cluster point

    Returns
    -------
    float
        Local dE/dx value around the start point
    """
    # Sanity check
    if voxels.shape[1] != 3:
        raise ValueError("Input must contain three-dimensional coordinates.")

    start = start.astype(voxels.dtype)

    # If necessary, anchor start point to the closest cluster point
    if anchor:
        dists = sm.distance.cdist(start.reshape(1, -1), voxels).flatten()
        start = voxels[np.argmin(dists)].astype(start.dtype)  # Dirty

    # If max_dist is set, limit the set of voxels to those within a sphere of
    # radius max_dist around the start point
    dists = sm.distance.cdist(start.reshape(1, -1), voxels).flatten()
    if max_dist > 0.0:
        index = np.where(dists <= max_dist)[0]
        if len(index) < 2:
            return 0.0

        values, dists = values[index], dists[index]

    # Compute the total energy in the neighborhood and the max distance, return ratio
    if np.max(dists) == 0.0:
        return 0.0

    return np.sum(values) / np.max(dists)


@nb.njit(cache=True)
def cluster_dedx_dir(
    voxels: np.ndarray,
    values: np.ndarray,
    start: np.ndarray,
    start_dir: np.ndarray,
    max_dist: float = 3.0,
    anchor: bool = False,
) -> tuple[float, float, float, float, int]:
    """Computes the initial local dE/dx of a cluster by leveraging an
    existing cluster direction estimate.

    Parameters
    ----------
    voxels : np.ndarray
        (N, 3) Voxel coordinates
    values : np.ndarray
        (N) Voxel values
    start : np.ndarray
        (3) Start point w.r.t. which to compute the local dE/dx
    start_dir : np.ndarray
        (3) Start direction of the cluster
    max_dist : float, default 5.0
        Neighborhood radius around the point used to compute the dE/dx
    anchor : bool, default False
        Project the supplied start point onto the cluster before measuring.

    Returns
    -------
    float
        Local dE/dx value around the start point
    float
        Energy deposited around the start point (dE)
    float
        Length around the start point (dx)
    float
        Relative spread around the cluster direction (quality metric)
    int
        Number of voxels in the neighborhood around the start poin
    """
    # Sanity check
    if voxels.shape[1] != 3:
        raise ValueError("Input must contain three-dimensional coordinates.")

    start = start.astype(voxels.dtype)

    # If necessary, anchor start point to the closest cluster point
    if anchor:
        dists = sm.distance.cdist(start.reshape(1, -1), voxels).flatten()
        start = voxels[np.argmin(dists)].astype(start.dtype)  # Dirty

    # If max_dist is set, limit the set of voxels to those within a sphere of
    # radius max_dist around the start point
    dists = sm.distance.cdist(start.reshape(1, -1), voxels).flatten()
    if max_dist > 0.0:
        index = np.where(dists <= max_dist)[0]
        if len(index) < 2:
            return 0.0, 0.0, 0.0, -1.0, len(index)

        voxels, values, dists = voxels[index], values[index], dists[index]

    # Project the voxels within the sphere onto the reco direction
    voxels_proj = np.dot(voxels - start, start_dir)

    # Mask the voxels to only include the top hemisphere
    index = np.where((voxels_proj >= -1e-3) & (voxels_proj <= max_dist))[0]
    if len(index) < 2:
        return 0.0, 0.0, 0.0, -1.0, len(index)

    voxels, voxels_proj, values = voxels[index], voxels_proj[index], values[index]

    # Compute length as the length along the start direction
    energy = np.sum(values)
    dx = np.max(voxels_proj) - np.min(voxels_proj)

    # Calculate the mean spread from the reco direction (quality metric)
    voxels_sp = voxels - start
    vectors_to_axis = voxels_sp - np.outer(voxels_proj, start_dir)
    spreads = np.sqrt(np.sum(vectors_to_axis**2, axis=1))
    spread = np.sum(spreads) / len(index)

    dedx = energy / dx if dx > 0.0 else 0.0

    return dedx, energy, dx, spread, len(index)


@numbafy(
    cast_args=["coords", "values", "points"],
    list_args=["clusts"],
    keep_torch=True,
    ref_arg="coords",
)
def get_cluster_endpoint_features(
    coords: ArrayLike,
    values: ArrayLike,
    points: ArrayLike,
    clusts: Sequence[ArrayLike],
    dir_radius: float,
    optimize: bool,
    dedx_radius: float,
) -> ArrayLike:
    """Compute both endpoint directions and dE/dx values in one CPU pass.

    Parameters
    ----------
    coords : ArrayLike
        (N, 3) Voxel coordinates.
    values : ArrayLike
        (N) Deposited energy per voxel.
    points : ArrayLike
        (C, 6) Start and end coordinates in cluster order.
    clusts : Sequence[ArrayLike]
        (C) Voxel indexes for each cluster.
    dir_radius : float
        Radius around each endpoint used to estimate the direction.
    optimize : bool
        Whether to optimize the direction neighborhood independently
        at each endpoint.
    dedx_radius : float
        Radius around each endpoint used to estimate dE/dx.

    Returns
    -------
    ArrayLike
        (C, 8) Start direction, end direction, start dE/dx and end dE/dx.

    Raises
    ------
    ValueError
        If voxels do not have three coordinates or the endpoint array
        does not provide two 3D points per cluster.
    """
    if points.shape != (len(clusts), 6) or coords.shape[1] != 3:
        raise ValueError("Expected 3D voxels and two 3D endpoints per cluster.")
    if not len(clusts):
        return np.empty((0, 8), dtype=coords.dtype)
    return _endpoint_features(
        coords, values, points, clusts, dir_radius, optimize, dedx_radius
    )


@nb.njit(parallel=True, cache=True)
def _endpoint_features(
    coords: np.ndarray,
    values: np.ndarray,
    points: np.ndarray,
    clusts: Sequence[np.ndarray],
    dir_radius: float,
    optimize: bool,
    dedx_radius: float,
) -> np.ndarray:
    """Gather each cluster once for both direction and dE/dx estimates.

    Parameters
    ----------
    coords : np.ndarray
        (N, 3) Voxel coordinates.
    values : np.ndarray
        (N) Deposited energy per voxel.
    points : np.ndarray
        (C, 6) Start and end coordinates in cluster order.
    clusts : Sequence[np.ndarray]
        (C) Voxel indexes for each cluster.
    dir_radius : float
        Radius around each endpoint used to estimate the direction.
    optimize : bool
        Whether to optimize the direction neighborhood independently
        at each endpoint.
    dedx_radius : float
        Radius around each endpoint used to estimate dE/dx.

    Returns
    -------
    np.ndarray
        (C, 8) Start direction, end direction, start dE/dx and end dE/dx.
    """
    features = np.empty((len(clusts), 8), dtype=coords.dtype)
    for k in nb.prange(len(clusts)):
        index = clusts[np.int64(k)]
        voxels = coords[index]
        charge = values[index]
        for end in range(2):
            start = 3 * end
            point = points[k, start : start + 3]
            features[k, start : start + 3] = cluster_direction(
                voxels, point, dir_radius, optimize
            )
            features[k, 6 + end] = cluster_dedx(voxels, charge, point, dedx_radius)
    return features
