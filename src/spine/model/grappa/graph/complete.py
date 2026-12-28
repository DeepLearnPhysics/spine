"""Complete graph constructor for GNNs."""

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

        The closest-point matrix is guaranteed only for retained pairs.
        The standard constructor still returns the complete distance matrix.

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
            Flattened closest voxel pair for each surviving edge.
        """
        clusts = clusts.to_numpy()
        edges, counts = self.generate(data=data, clusts=clusts, dist_mat=None)
        num_nodes = len(clusts.index_list)
        closest = np.zeros((num_nodes, num_nodes), dtype=np.int64)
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
        data : TensorBatch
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
        # Loop over the batches, define the adjacency matrix for each
        edge_counts = counts * (counts - 1) // 2
        num_edges = np.sum(edge_counts)
        edge_index = np.empty((2, num_edges), dtype=np.int64)
        offset, index = 0, 0
        for batch_id in range(len(counts)):
            # Build a list of edges
            node_count = counts[batch_id]
            adj_mat = np.triu(
                np.ones((node_count, node_count)),
                k=1,
            )
            edges = np.vstack(np.where(adj_mat))
            num_edges_b = edges.shape[1]

            edge_index[:, index : index + num_edges_b] = offset + edges
            index += num_edges_b
            offset += node_count

        return edge_index, edge_counts


@nb.njit(cache=True)
def _nearest(point, points):
    """Return the first minimum without allocating a row of distances."""
    best = sqeuclidean(point, points[0])
    index = 0
    for candidate in range(1, len(points)):
        distance = sqeuclidean(point, points[candidate])
        if distance < best:
            best, index = distance, candidate
    return index, best


@nb.njit(cache=True)
def _legacy_pair(first, second, first_seeds, second_seeds):
    """Match closest_pair_legacy with precomputed farthest-point seeds."""
    # Preserve the original sentinel, search order and first-minimum ties.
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

    # Legacy refinement never switches sides, so repeating it would
    # compare the same point against the same set.
    if on_first:
        second_id, distance = _nearest(first[anchor], second)
        return anchor, second_id, np.sqrt(float(distance))
    first_id, distance = _nearest(second[anchor], first)
    return first_id, anchor, np.sqrt(float(distance))


@numbafy(list_args=["clusts"])
@nb.njit(cache=True, parallel=True)
def _pair_distances(voxels, clusts, edges, cuts, closest):
    """Cache per-cluster geometry and reject distant boxes before searching."""
    points = [voxels[index] for index in clusts]
    seeds = np.zeros((len(points), 2), dtype=np.int64)
    bounds = np.zeros((len(points), 2, 3), dtype=voxels.dtype)
    for first_id in nb.prange(len(points)):
        x = points[first_id]
        if len(x):
            start, end, _ = farthest_pair(x, True)
            seeds[first_id, 0] = start
            seeds[first_id, 1] = end
            for axis in range(3):
                bounds[first_id, 0, axis] = x[:, axis].min()
                bounds[first_id, 1, axis] = x[:, axis].max()

    distances = np.full(edges.shape[1], np.inf, dtype=voxels.dtype)
    for edge_id in nb.prange(edges.shape[1]):
        first_id, second_id = edges[0, edge_id], edges[1, edge_id]
        limit = cuts[edge_id]
        skip = limit <= 0 or not len(points[first_id]) or not len(points[second_id])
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
