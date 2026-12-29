"""Complete graph constructor for GNNs."""

from collections.abc import Sequence

import numba as nb
import numpy as np

from spine.data import ClusterLabelBatch, EdgeIndexBatch, IndexBatch, TensorBatch
from spine.math.distance import farthest_pair, sqeuclidean
from spine.utils.jit import numbafy

from .base import GraphBase

__all__ = ["CompleteGraph"]


class CompleteGraph(GraphBase):
    """Generates graphs that connect each node with every other node.

    If two nodes belong to separate batches, they cannot be connected.

    See :class:`GraphBase` for attributes/methods shared
    across all graph constructors.
    """

    # Name of the graph constructor (as specified in the configuration)
    name = "complete"

    def restricted_edges(
        self,
        data: ClusterLabelBatch | TensorBatch,
        clusts: IndexBatch,
        classes: TensorBatch | None,
        groups: TensorBatch | None,
    ) -> tuple[EdgeIndexBatch, np.ndarray]:
        """Build a length-limited graph for legacy iterative voxel searches.

        Apply the strict distance cut before adding reciprocal edges. Use
        the standard constructor when all pairwise distances are required.

        Parameters
        ----------
        data : ClusterLabelBatch or TensorBatch
            NumPy-backed voxel coordinates.
        clusts : IndexBatch
            Cluster membership for each event.
        classes : TensorBatch or None
            Node classes for class-dependent cuts.
        groups : TensorBatch or None
            Optional node group restrictions.

        Returns
        -------
        EdgeIndexBatch
            Edges in the same order as the unrestricted construction and cut.
        numpy.ndarray
            Symmetric matrix of shape ``(C, C)`` for the C nodes in the batch.
            Only entries for retained edges are valid. Both orientations
            store the flattened voxel pair in ascending node order.
        """
        # Generate each pair once, with the lower node index first.
        clusts = clusts.to_numpy()
        edges, counts = self.generate(data=data, clusts=clusts, dist_mat=None)
        num_nodes = len(clusts.index_list)
        closest = np.zeros((num_nodes, num_nodes), dtype=np.int64)

        # A nonpositive class cut rules out the pair before voxel search.
        if edges.shape[1]:
            limits = self.max_length
            if isinstance(limits, np.ndarray):
                if classes is None:
                    raise ValueError(
                        "Class-dependent edge cuts require cluster classes."
                    )
                left, right = classes.numpy_tensor()[edges]
                cuts = limits[left, right]
            else:
                cuts = np.full(edges.shape[1], limits, dtype=float)

            distances = _pair_distances(
                data.coords.numpy_tensor(), clusts.index_list, edges, cuts, closest
            )
            mask = np.flatnonzero(distances < cuts)
            edges = edges[:, mask]
            counts = self.update_counts(counts, mask)

        return self._finalize(edges, counts, clusts, groups), closest

    def generate(
        self,
        *,
        data: ClusterLabelBatch | TensorBatch,
        clusts: IndexBatch,
        dist_mat: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generates a complete graph on a set of batched nodes.

        Parameters
        ----------
        clusts : IndexBatch
            (C) Cluster indexes
        data : ClusterLabelBatch or TensorBatch
            Batched voxel/value table, unused by this graph.
        dist_mat : np.ndarray, optional
            Pairwise distance matrix, unused by this graph.

        Returns
        -------
        np.ndarray
            (2, E) Tensor of edges
        np.ndarray
            (B) Number of edges in each entry of the batch
        """
        return self._generate(clusts.counts)

    @staticmethod
    @nb.njit(cache=True)
    def _generate(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Emit the strict upper triangle directly in row-major order.
        edge_counts = counts * (counts - 1) // 2
        edge_index = np.empty((2, np.sum(edge_counts)), dtype=np.int64)
        offset, index = 0, 0
        for count in counts:
            for source in range(offset, offset + count):
                for target in range(source + 1, offset + count):
                    edge_index[0, index] = source
                    edge_index[1, index] = target
                    index += 1
            offset += count

        return edge_index, edge_counts


@nb.njit(cache=True)
def _nearest(point: np.ndarray, points: np.ndarray) -> tuple[int, float]:
    """Find the nearest voxel in a nonempty cluster.

    Parameters
    ----------
    point : np.ndarray
        Query coordinates of shape ``(3,)``.
    points : np.ndarray
        Candidate coordinates of shape ``(N, 3)`` in cluster order.

    Returns
    -------
    int
        Index of the first voxel attaining the minimum.
    float
        Squared Euclidean distance to that voxel.
    """
    best = sqeuclidean(point, points[0])
    index = 0
    for candidate in range(1, len(points)):
        distance = sqeuclidean(point, points[candidate])
        if distance < best:
            best, index = distance, candidate
    return index, best


@nb.njit(cache=True)
def _legacy_pair(
    first: np.ndarray,
    second: np.ndarray,
    first_seeds: np.ndarray,
    second_seeds: np.ndarray,
) -> tuple[int, int, float]:
    """Reproduce the legacy closest-pair approximation using cached seeds.

    Search from the two endpoints of the first cluster, then from those
    of the second. Strict comparisons preserve the first match on ties.
    The historical refinement keeps the winning anchor fixed.

    Parameters
    ----------
    first, second : np.ndarray
        Voxel coordinates of two nonempty clusters, each with three columns.
    first_seeds, second_seeds : np.ndarray
        Two local voxel indexes per cluster from the farthest-pair search.

    Returns
    -------
    int
        Local voxel index in the first cluster.
    int
        Local voxel index in the second cluster.
    float
        Euclidean distance between the selected voxels.
    """
    # Keep the original squared-distance sentinel for distant clusters.
    best = 1.0e9
    anchor = 0
    on_first = True
    for seed in first_seeds:
        second_id, distance = _nearest(first[seed], second)
        if distance < best:
            on_first, anchor, best = False, second_id, distance
    for seed in second_seeds:
        first_id, distance = _nearest(second[seed], first)
        if distance < best:
            on_first, anchor, best = True, first_id, distance

    # A second refinement from the same anchor would repeat this search.
    if on_first:
        second_id, distance = _nearest(first[anchor], second)
        return anchor, second_id, np.sqrt(float(distance))
    first_id, distance = _nearest(second[anchor], first)
    return first_id, anchor, np.sqrt(float(distance))


@numbafy(list_args=["clusts"])
@nb.njit(cache=True, parallel=True)
def _pair_distances(
    voxels: np.ndarray,
    clusts: Sequence[np.ndarray],
    edges: np.ndarray,
    cuts: np.ndarray,
    closest: np.ndarray,
) -> np.ndarray:
    """Evaluate candidate edges using the legacy voxel-distance approximation.

    Parameters
    ----------
    voxels : np.ndarray
        Batched voxel coordinates of shape ``(N, 3)``.
    clusts : sequence of np.ndarray
        Voxel row indexes for each of the C clusters.
    edges : np.ndarray
        Candidate pairs of shape ``(2, E)``, each listed once with source
        index less than target index.
    cuts : np.ndarray
        Maximum distance for each of the E pairs, in voxel units.
    closest : np.ndarray
        Integer matrix of shape ``(C, C)`` updated in place. For a searched
        pair, both entries store ``i * target_size + j``, where ``i`` and
        ``j`` index the source and target voxels. Skipped entries are untouched.

    Returns
    -------
    np.ndarray
        Distances in edge order. Skipped pairs have infinite distance.
        The caller applies the strict cut to the remaining distances.
    """
    # Reuse the same voxel order, endpoint seeds and bounds for every
    # edge incident on a cluster.
    points = [voxels[index] for index in clusts]
    seeds = np.zeros((len(points), 2), dtype=np.int64)
    bounds = np.zeros((len(points), 2, 3), dtype=voxels.dtype)
    for first_id in nb.prange(len(points)):
        x = points[first_id]
        if len(x) > 0:
            start, end, _ = farthest_pair(x, True)
            seeds[first_id, 0] = start
            seeds[first_id, 1] = end
            for axis in range(3):
                bounds[first_id, 0, axis] = x[:, axis].min()
                bounds[first_id, 1, axis] = x[:, axis].max()

    # Separation along any single axis bounds the Euclidean distance
    # from below, even for long tracks with distant centroids.
    distances = np.full(edges.shape[1], np.inf, dtype=voxels.dtype)
    for edge_id in nb.prange(edges.shape[1]):
        first_id, second_id = edges[0, edge_id], edges[1, edge_id]
        limit = cuts[edge_id]
        skip = limit <= 0 or len(points[first_id]) == 0 or len(points[second_id]) == 0
        for axis in range(3):
            if (
                bounds[first_id, 0, axis] - bounds[second_id, 1, axis] > limit
                or bounds[second_id, 0, axis] - bounds[first_id, 1, axis] > limit
            ):
                skip = True
        if skip:
            continue

        first_voxel, second_voxel, distance = _legacy_pair(
            points[first_id], points[second_id], seeds[first_id], seeds[second_id]
        )
        distances[edge_id] = distance
        closest[first_id, second_id] = closest[second_id, first_id] = (
            first_voxel * len(points[second_id]) + second_voxel
        )
    return distances
