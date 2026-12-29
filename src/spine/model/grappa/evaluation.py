"""Module used to label or evaluate GNNs.

It contains two classes of functions:
- Functions used in GNN losses
- Functions used to quantify the performance of GNNs
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numba as nb
import numpy as np
from numba.typed import List as NumbaList  # pylint: disable=no-name-in-module
from numpy.typing import NDArray
from scipy.sparse.csgraph import minimum_spanning_tree

import spine.math as sm
from spine.data import ArrayLike, EdgeIndexBatch, TensorBatch
from spine.math.metrics import ami, ari, pur_eff, sbd


def _node_counts_numpy(node_counts: Sequence[int] | ArrayLike) -> np.ndarray:
    """Normalize graph-node partition metadata to a CPU integer array.

    Parameters
    ----------
    node_counts : sequence[int] or torch.Tensor
        Number of graph nodes associated with each event.

    Returns
    -------
    np.ndarray
        One-dimensional ``int64`` event counts suitable for NumPy grouping
        utilities.
    """
    # Cached batch metadata may follow its feature payload onto an accelerator.
    detach = getattr(node_counts, "detach", None)
    if detach is not None:
        node_counts = detach().cpu().numpy()

    return np.asarray(node_counts, dtype=np.int64)


def edge_assignment_batch(
    edge_index: EdgeIndexBatch, group_ids: TensorBatch
) -> TensorBatch:
    """Batched version of :func:`edge_assignment`.

    Parameters
    ----------
    edge_index: EdgeIndexBatch
        (2, E) Sparse incidence matrix
    group_ids : TensorBatch
        (C) Cluster group IDs

    Returns
    -------
    TensorBatch
        (E) Array specifying on/off edges
    """
    edge_assn = edge_assignment(edge_index.index.T, group_ids.tensor)

    return TensorBatch(edge_assn, edge_index.counts)


def edge_assignment_from_graph_batch(
    edge_index: EdgeIndexBatch,
    true_edge_index: EdgeIndexBatch,
    part_ids: TensorBatch,
) -> TensorBatch:
    """Batched version of :func:`edge_assignment_from_graph`.

    Parameters
    ----------
    edge_index : EdgeIndexBatch
        (2, E) Input sparse incidence matrix (on clusters)
    true_edge_index : TensorBatch
        (2, E') Label sparse incidence matrix (on particles)
    part_ids : TensorBatch
        (C) Particle IDs of the clusters

    Returns
    -------
    TensorBatch
        (E) Array specifying on/off edges
    """
    # Compare each event-local cluster graph with its particle-level truth graph
    edge_assn = np.zeros(edge_index.index.shape[1], dtype=np.int64)
    for b in range(edge_index.batch_size):
        lower, upper = edge_index.edges[b], edge_index.edges[b + 1]
        edge_assn[lower:upper] = edge_assignment_from_graph(
            edge_index[b], true_edge_index[b], part_ids[b]
        )

    return TensorBatch(edge_assn, edge_index.counts)


def edge_assignment_forest_batch(
    edge_index: EdgeIndexBatch,
    edge_pred: TensorBatch,
    group_ids: TensorBatch,
) -> tuple[TensorBatch, TensorBatch]:
    """Batched version of :func:`edge_assignment_forest`.

    Parameters
    ----------
    edge_index : EdgeIndexBatch
        (2, E) Input sparse incidence matrix (on clusters)
    edge_pred : TensorBatch
        (E, 2) Logits associated with each edge
    group_ids : TensorBatch
        (C) Cluster group IDs

    Returns
    -------
    TensorBatch
        (E) Array specifying on/off edges
    TensorBatch
        (E) Array specifying edges to apply the loss to
    """
    # Forest construction is NumPy/SciPy based, while cached targets may have
    # been moved to Torch together with the other model inputs.
    edge_index = edge_index.to_numpy()
    edge_pred = edge_pred.to_numpy()
    group_ids = group_ids.to_numpy()

    # Loop over the list of entries in the batch
    edge_assn = np.empty(edge_index.index.shape[1], dtype=np.int64)
    valid_mask = np.empty(edge_index.index.shape[1], dtype=bool)
    for b in range(edge_index.batch_size):
        # Get the list of labels and the list of nodes to apply the loss to
        lower, upper = edge_index.edges[b], edge_index.edges[b + 1]
        edge_assn_b, edge_valid_b = edge_assignment_forest(
            edge_index[b],
            edge_pred[b],
            np.asarray(group_ids[b], dtype=np.int64),
        )

        edge_assn[lower:upper] = edge_assn_b
        valid_mask[lower:upper] = edge_valid_b

    return (
        TensorBatch(edge_assn, counts=edge_index.counts),
        TensorBatch(valid_mask, counts=edge_index.counts),
    )


def edge_assignment_score_batch(
    edge_index: EdgeIndexBatch,
    edge_pred: TensorBatch,
    node_counts: Sequence[int] | ArrayLike,
    track_node: TensorBatch | None = None,
) -> tuple[EdgeIndexBatch, TensorBatch, np.ndarray]:
    """Batched version of :func:`edge_assignment_score`.

    Parameters
    ----------
    edge_index : EdgeIndexBatch
        (2, E) Sparse incidence matrix
    edge_pred : TensorBatch
        (E, 2) Logits associated with each edge
    node_counts : sequence[int]
        (B) Number of graph nodes in each batch entry
    track_node : TensorBatch, optional
        (C) Whether a node is a track fragment/particle or not

    Returns
    -------
    EdgeIndexBatch
        (2, E') Optimal incidence matrix, partitioned by event.
    TensorBatch
        (C) Optimal group ID for each graph node.
    np.ndarray
        (B) Score of the optimal incidence matrix in each event.
    """
    return _score_batch(edge_index, edge_pred, node_counts, track_node, True)


def _score_batch(
    edge_index: EdgeIndexBatch,
    edge_pred: TensorBatch,
    node_counts: Sequence[int] | ArrayLike,
    track_node: TensorBatch | None,
    compute_score: bool,
) -> tuple[EdgeIndexBatch, TensorBatch, np.ndarray]:
    """Score each event independently and offset the resulting groups.

    Parameters
    ----------
    edge_index : EdgeIndexBatch
        Candidate edges partitioned by event.
    edge_pred : TensorBatch
        Two logits per edge in the same order as the candidates.
    node_counts : sequence of int or ArrayLike
        Number of nodes per event, including isolated nodes.
    track_node : TensorBatch or None
        Optional per-node track mask for the merge constraints.
    compute_score : bool
        Whether to accumulate the absolute grouping loss.

    Returns
    -------
    EdgeIndexBatch
        Selected edges in batch coordinates.
    TensorBatch
        Group IDs with disjoint ranges across events.
    np.ndarray
        One score per event, or zeros when scoring is disabled.
    """
    # Include nodes with no incident edges when computing event offsets.
    node_counts = _node_counts_numpy(node_counts)
    node_edges = np.concatenate(([0], np.cumsum(node_counts)))
    edge_index_list = []
    group_ids = np.empty(int(np.sum(node_counts)), dtype=np.int64)
    scores = np.empty(edge_index.batch_size, dtype=edge_pred.dtype)
    edge_counts = np.empty(edge_index.batch_size, dtype=np.int64)
    offset = 0
    for b in range(edge_index.batch_size):
        lower, upper = node_edges[b], node_edges[b + 1]
        track_node_b = track_node[b] if track_node is not None else None
        edge_index_b, group_ids_b, score_b = _score_graph(
            edge_index[b], edge_pred[b], node_counts[b], track_node_b, compute_score
        )

        edge_index_list.append(edge_index_b + edge_index.offsets[b])
        group_ids[lower:upper] = offset + group_ids_b
        scores[b] = score_b
        edge_counts[b] = len(edge_index_b)
        if upper - lower > 0:
            offset = np.max(group_ids[lower:upper]) + 1

    # Make a new EdgeIndexBatch out of the selected edges
    new_edge_index = EdgeIndexBatch(
        np.vstack(edge_index_list).T, edge_counts, edge_index.spans, directed=True
    )

    return new_edge_index, TensorBatch(group_ids, node_counts), scores


def node_assignment_batch(
    edge_index: EdgeIndexBatch,
    edge_pred: TensorBatch,
    node_counts: Sequence[int] | ArrayLike,
) -> TensorBatch:
    """Batched version of :func:`node_assignment`.

    Parameters
    ----------
    edge_index : EdgeIndexBatch
        (2, E) Sparse incidence matrix
    edge_pred : TensorBatch
        (E, 2) Logits associated with each edge
    node_counts : sequence[int]
        (B) Number of graph nodes in each batch entry

    Returns
    -------
    TensorBatch
        (C) Predicted group ID for each node, partitioned by event.
    """
    node_counts = _node_counts_numpy(node_counts)
    node_edges = np.concatenate(([0], np.cumsum(node_counts)))

    # Loop over edges and reset the group IDs of connected nodes
    group_ids = np.empty(int(np.sum(node_counts)), dtype=np.int64)
    offset = 0
    for b in range(edge_index.batch_size):
        lower, upper = node_edges[b], node_edges[b + 1]
        if upper - lower > 0:
            group_ids[lower:upper] = offset + node_assignment(
                edge_index[b], edge_pred[b], node_counts[b]
            )
            offset = np.max(group_ids[lower:upper]) + 1

    return TensorBatch(group_ids, counts=node_counts)


def node_assignment_score_batch(
    edge_index: EdgeIndexBatch,
    edge_pred: TensorBatch,
    node_counts: Sequence[int] | ArrayLike,
    track_node: TensorBatch | None = None,
) -> TensorBatch:
    """Finds the graph that produces the lowest grouping score and use
    union-find to find group IDs for each of the nodes in the graph.

    Parameters
    ----------
    edge_index : EdgeIndexBatch
        (2, E) Sparse incidence matrix
    edge_pred : TensorBatch
        (E, 2) Logits associated with each edge
    node_counts : sequence[int]
        (B) Number of graph nodes in each batch entry
    track_node : TensorBatch, optional
        (C) Whether a node is a track fragment/particle or not

    Returns
    -------
    TensorBatch
        (C) Optimal group ID for each node, partitioned by event.
    """
    return _score_batch(edge_index, edge_pred, node_counts, track_node, False)[1]


def edge_purity_mask_batch(
    edge_index: EdgeIndexBatch,
    part_ids: TensorBatch,
    group_ids: TensorBatch,
    primary_ids: TensorBatch,
) -> np.ndarray:
    """Batched version of :func:`edge_purity_mask`.

    Parameters
    ----------
    edge_index : EdgeIndexBatch
        (2, E) Sparse incidence matrix
    part_ids : TensorBatch
        (C) Array of cluster particle IDs
    group_ids : TensorBatch
        (C) Array of cluster group IDs
    primary_ids : TensorBatch
        (C) Array of cluster primary IDs

    Returns
    -------
    np.ndarray
        (E) High purity edge mask
    """
    # Loop over the entries in the batch
    valid_mask = np.empty(edge_index.index.shape[1], dtype=bool)
    for b in range(edge_index.batch_size):
        lower, upper = edge_index.edges[b], edge_index.edges[b + 1]
        valid_mask[lower:upper] = edge_purity_mask(
            edge_index[b], part_ids[b], group_ids[b], primary_ids[b]
        )

    return valid_mask


def node_purity_mask_batch(
    group_ids: TensorBatch, primary_ids: TensorBatch
) -> np.ndarray:
    """Batched version of :func:`node_purity_mask`.

    Parameters
    ----------
    group_ids : TensorBatch
        (C) Array of cluster group IDs
    primary_ids : TensorBatch
        (C) Cluster of cluster primary IDs

    Returns
    -------
    np.ndarray
        (C) High purity node mask
    """
    # Cached categorical targets are moved to Torch using the model dtype.
    # Restore the NumPy integer contract required by the Numba helper.
    group_ids = group_ids.to_numpy()
    primary_ids = primary_ids.to_numpy()

    # Loop over the entries in the batch
    valid_mask = np.empty(len(group_ids.tensor), dtype=bool)
    for b in range(group_ids.batch_size):
        lower, upper = group_ids.edges[b], group_ids.edges[b + 1]
        valid_mask[lower:upper] = node_purity_mask(
            np.asarray(group_ids[b], dtype=np.int64),
            np.asarray(primary_ids[b], dtype=np.int64),
        )

    return valid_mask


def primary_assignment_batch(
    node_pred: TensorBatch, group_ids: TensorBatch | None = None
) -> TensorBatch:
    """Batched version of :func:`primary_assignment`.

    Parameters
    ----------
    node_pred : TensorBatch
        (C, 2) Logits associated with each node
    group_ids : TensorBatch, optional
        (C) List of node group IDs

    Returns
    -------
    TensorBatch
        (C) Primary labels
    """
    if group_ids is None:
        primary_ids = primary_assignment(node_pred.tensor)
    else:
        primary_ids = np.empty(len(node_pred.tensor), dtype=bool)
        for b in range(node_pred.batch_size):
            lower, upper = node_pred.edges[b], node_pred.edges[b + 1]
            primary_ids[lower:upper] = primary_assignment(node_pred[b], group_ids[b])

    return TensorBatch(primary_ids, node_pred.counts)


def edge_assignment(edge_index: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Determines which edges are turned on based on the group ID of the
    clusters they are connecting.

    Parameters
    ----------
    edge_index: np.ndarray
        (E, 2) Sparse incidence matrix
    group_ids : np.ndarray
        (C) Cluster group IDs

    Returns
    -------
    np.ndarray:
        (E) Array specifying on/off edges
    """
    # Set the edge as true if it connects two nodes that belong to the same
    # entry (free; no edges between entries) and the same group
    mask = group_ids[edge_index[:, 0]] == group_ids[edge_index[:, 1]]

    return mask.astype(np.int64)


def edge_assignment_from_graph(
    edge_index: np.ndarray,
    true_edge_index: np.ndarray,
    part_ids: np.ndarray,
) -> np.ndarray:
    """Determines which edges are turned on based on whether they appear in
    a reference list of true edges or not.

    Parameters
    ----------
    edge_index : EdgeIndexBatch
        (E, 2) Input sparse incidence matrix (on clusters)
    true_edge_index : TensorBatch
        (E', 2) Label sparse incidence matrix (on particles)
    part_ids : np.ndarray
        (C) Particle IDs of the clusters

    Returns
    -------
    np.ndarray:
        (E) Array specifying on/off edges
    """
    # Convert the cluster IDs in the original edge index to particle IDs
    edge_index_part = part_ids[edge_index]

    # Compare with the reference sparse incidence matrix
    def compare_index(x, y):
        return (x.T == y[..., None]).all(axis=1).any(axis=1)

    return compare_index(edge_index_part, true_edge_index)


def edge_assignment_forest(
    edge_index: np.ndarray,
    edge_pred: np.ndarray,
    group_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Determines which edges must be turned on based on to form a
    minimum-spanning tree (MST) for each node group.

    For each group, find the most likely spanning tree, label the edges in the
    tree as 1. For all other edges, apply loss only if in separate groups. If
    undirected, also assign symmetric path. This method enforces that the
    network minmally forms a forest graph on the input nodes, with each tree
    in the forest spanning a target node group.

    Parameters
    ----------
    edge_index : np.ndarray
        (E, 2) Input sparse incidence matrix (on clusters)
    edge_pred : np.ndarray
        (E, 2) Logits associated with each edge.
    group_ids : np.ndarray
        (C) Cluster group IDs

    Returns
    -------
    np.ndarray:
        (E) Array specifying on/off edges
    np.ndarray
        (E) Valid edge mask (edges to apply the loss to)
    """
    # If there are no edges, nothing to do here
    edge_assn = np.zeros(len(edge_index), dtype=np.int64)
    valid_mask = np.ones(len(edge_index), dtype=bool)
    if len(edge_index) == 0:
        return edge_assn, valid_mask

    # Convert logits to the cost of turning each edge off. The spanning tree
    # minimizes that cost, selecting edges the network most strongly prefers
    # to turn on.
    num_nodes = len(group_ids)
    off_scores = sm.softmax(edge_pred, axis=1)[:, 0]

    # Loop over the groups, turn edges on if they appear in the MST
    for group_id in np.unique(group_ids):
        node_mask = group_ids == group_id
        group_edge_mask = node_mask[edge_index[:, 0]] & node_mask[edge_index[:, 1]]
        group_edge_indices = np.flatnonzero(group_edge_mask)
        if len(group_edge_indices) == 0:
            continue

        group_edges = edge_index[group_edge_indices]
        score_matrix = np.zeros((num_nodes, num_nodes), dtype=off_scores.dtype)
        score_matrix[group_edges[:, 0], group_edges[:, 1]] = off_scores[
            group_edge_indices
        ]
        tree_matrix = minimum_spanning_tree(score_matrix)
        tree_edges = np.column_stack(np.where(tree_matrix.toarray() > 0.0))

        # Edges within a target group are supervised only when selected by
        # the tree. For undirected graphs, label both stored orientations.
        valid_mask[group_edge_indices] = False
        for source, destination in tree_edges:
            selected = (
                (group_edges[:, 0] == source) & (group_edges[:, 1] == destination)
            ) | ((group_edges[:, 0] == destination) & (group_edges[:, 1] == source))
            selected_indices = group_edge_indices[selected]
            edge_assn[selected_indices] = 1
            valid_mask[selected_indices] = True

    return edge_assn, valid_mask


@nb.njit(cache=True)
def node_assignment(
    edge_index: np.ndarray, edge_pred: np.ndarray, num_nodes: int
) -> np.ndarray:
    """Assigns each node to a group, based on the edge assigment provided.

    This uses the locally-defined union find implementation.

    Parameters
    ----------
    edge_index : np.ndarray
        (2, E) Sparse incidence matrix
    edge_pred : np.ndarray
        (E, 2) Logits associated with each edge
    num_nodes : int
        Number of nodes in the graph, C

    Returns
    -------
    np.ndarray
        (C) Assigned node group IDs
    """
    # Loop over on edges, reset the group IDs of connected node
    on_edges = edge_index[np.where(edge_pred[:, 1] > edge_pred[:, 0])[0]]

    return sm.graph.union_find(on_edges, num_nodes, return_inverse=True)[0]


@nb.njit(cache=True)
def node_assignment_bipartite(
    edge_index: np.ndarray,
    edge_label: np.ndarray,
    primaries: np.ndarray,
    num_nodes: int,
) -> np.ndarray:
    """Assigns each node to a group represented by a primary node.

    This function loops over secondaries and associates it to the primary with
    that is connected to it with the strongest edge.

    Parameters
    ----------
    edge_index : np.ndarray
        (2, E) Sparse incidence matrix
    edge_label : np.ndarray
        (E,) Edge score or binary label used to select the strongest link.
    primaries : np.ndarray
        (P) List of primary IDs
    num_nodes : int
        Number of nodes in the graph, C

    Returns
    -------
    np.ndarray
        (C) Assigned node group IDs
    """
    group_ids = np.arange(num_nodes, dtype=np.int64)
    others = [i for i in range(num_nodes) if i not in primaries]
    for i in others:
        inds = edge_index[:, 1] == i
        if np.sum(inds) == 0:
            continue
        indmax = np.argmax(edge_label[inds])
        group_ids[i] = edge_index[inds, 0][indmax]

    return group_ids


@nb.njit(cache=True)
def primary_assignment(
    node_pred: np.ndarray, group_ids: np.ndarray | None = None
) -> np.ndarray:
    """Select shower primary fragments based on the node-score.

    If node groupings are provided, selects a single primary per node
    group: the one that is most likely.

    Parameters
    ----------
    node_pred : np.ndarray
        (C, 2) Logits associated with each node
    group_ids : np.ndarray, optional
        (C) List of node group IDs

    Returns
    -------
    np.ndarray
        (C) Primary labels
    """
    if group_ids is None:
        return sm.argmax(node_pred, axis=1).astype(np.bool_)

    primary_ids = np.zeros(len(node_pred), dtype=np.bool_)
    node_pred = sm.softmax(node_pred, axis=1)
    for g in np.unique(group_ids):
        mask = np.where(group_ids == g)[0]
        idx = np.argmax(node_pred[mask][:, 1])
        primary_ids[mask[idx]] = True

    return primary_ids


@nb.njit(cache=True)
def adjacency_matrix(edge_index: np.ndarray, n: int) -> np.ndarray:
    """Creates a dense adjacency matrix from a list of connected edges in a
    graph, i.e. densify the graph incidence matrix.

    Parameters
    ----------
    edge_index : np.ndarray
        (2, E) Sparse incidence matrix
    n : int
        Number of nodes in the graph, C

    Returns
    -------
    np.ndarray
        (C, C) Adjacency matrix
    """
    # Cannot use double array indexing to fill the matrix
    adj_mat = np.eye(n, dtype=np.bool_)
    for i, j in edge_index:
        adj_mat[i, j] = True

    return adj_mat


@nb.njit(cache=True)
def grouping_loss(
    pred_mat: NDArray[np.floating[Any]],
    target_mat: NDArray[np.bool_],
    loss: str = "ce",
) -> float:
    """Defines the graph clustering score.

    Given a target adjacency matrix A and a predicted adjacency P, the score is
    evaluated the average CE, L1 or L2 distance between truth and prediction.

    Parameters
    ----------
    pred_mat : np.ndarray
        (C*C) Predicted adjacency matrix scores (flattened)
    target_mat : np.ndarray
        (C*C) Target adjacency matrix scores (flattened)
    loss : str, default 'ce'
        Loss mode used to compute the graph score

    Returns
    -------
    float
        Graph grouping loss
    """
    if loss == "ce":
        return sm.log_loss(target_mat, pred_mat)
    elif loss == "l1":
        return float(np.mean(np.absolute(pred_mat - target_mat)))
    elif loss == "l2":
        return float(np.mean((pred_mat - target_mat) * (pred_mat - target_mat)))
    else:
        raise ValueError("Loss type not recognized")


@nb.njit(cache=True)
def edge_assignment_score(
    edge_index: np.ndarray,
    edge_pred: np.ndarray,
    num_nodes: int,
    track_node: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Finds the graph that produces the lowest grouping score by iteratively
    adding the next most likely edge, if it improves the score. This method
    effectively builds a spanning tree.

    Parameters
    ----------
    edge_index : np.ndarray
        (E, 2) Source and target indexes for each edge
    edge_pred : np.ndarray
        (E, 2) Logits associated with each edge
    num_nodes : int
        Number of nodes in the graph, C
    track_node : np.ndarray, optional
        (C) Whether a node is a track fragment/particle or not

    Returns
    -------
    np.ndarray
        (E', 2) Optimal incidence matrix
    np.ndarray
        (C) Optimal group ID for each node
    float
        Score of the optimal incidence matrix
    """
    return _score_graph(edge_index, edge_pred, num_nodes, track_node, True)


@nb.njit(cache=True, parallel=True)
def _edge_softmax(logits: np.ndarray) -> np.ndarray:
    """Normalize independent edge rows in parallel.

    Parameters
    ----------
    logits : np.ndarray
        Array of shape ``(E, 2)`` containing the off and on logits.

    Returns
    -------
    np.ndarray
        Probabilities with the same shape, dtype and row order as the input.
    """
    # Each block holds 128 KiB of two-column float32 input.
    block = 16384
    scores = np.empty_like(logits)
    for block_id in nb.prange((len(logits) + block - 1) // block):
        start = block_id * block
        stop = min(start + block, len(logits))
        scores[start:stop] = sm.softmax(logits[start:stop], axis=1)
    return scores


@nb.njit(cache=True)
def _score_graph(
    edge_index: np.ndarray,
    edge_pred: np.ndarray,
    num_nodes: int,
    track_node: np.ndarray | None,
    compute_score: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Merge node groups greedily for one event.

    Consider edges with an on probability of at least 0.5 in ascending
    order of off probability. Accept a merge only when it reduces the
    loss on the two candidate groups. The absolute score is independent
    of the merge decision and can be omitted during inference.

    Parameters
    ----------
    edge_index : np.ndarray
        Event-local source and target indexes of shape ``(E, 2)``.
    edge_pred : np.ndarray
        Off and on logits of shape ``(E, 2)``.
    num_nodes : int
        Number of nodes in the event.
    track_node : np.ndarray or None
        Optional mask identifying track nodes. When a track and a non-track
        node are considered together, the non-track endpoint is marked used.
    compute_score : bool
        Whether to evaluate the initial graph loss and apply merge deltas.

    Returns
    -------
    np.ndarray
        Accepted edges of shape ``(E', 2)`` in merge order.
    np.ndarray
        Group ID per node, initialized to the node's own index.
    float
        Accumulated loss, or zero for an edgeless graph or disabled scoring.
    """
    # If there is no edge, do not bother
    if len(edge_index) == 0:
        return (
            np.empty((0, 2), dtype=np.int64),
            np.arange(num_nodes, dtype=np.int64),
            0.0,
        )

    # Build an input adjacency matrix to constrain the edge selection to
    # the input graph
    adj_mat = adjacency_matrix(edge_index, num_nodes)

    # Parallelize only when there are at least two full blocks of edges.
    if len(edge_pred) >= 32768:
        edge_scores = _edge_softmax(edge_pred)
    else:
        edge_scores = sm.softmax(edge_pred, axis=1)

    # Initialize self-connections to probability one.
    pred_adj = np.eye(num_nodes, dtype=edge_pred.dtype)
    for k, (i, j) in enumerate(edge_index):
        pred_adj[i, j] = edge_scores[k, 1]

    # Remove edges with a score < 0.5 and sort the remainder by increasing
    # order of OFF score
    on_mask = edge_scores[:, 1] >= 0.5
    args = np.argsort(edge_scores[on_mask, 0])
    ord_index = edge_index[on_mask][args]

    # Now iteratively identify the best edges, until the total score cannot
    # be improved any longer
    best_ids = np.empty(0, dtype=np.int64)
    best_groups = np.arange(num_nodes, dtype=np.int64)
    track_used = np.zeros(num_nodes, dtype=np.bool_)

    # Only callers requesting a score need the initial full adjacency loss.
    best_loss = 0.0
    if compute_score:
        empty_adj = np.eye(num_nodes, dtype=np.bool_)
        best_loss = grouping_loss(pred_adj.flatten(), empty_adj.flatten())

    # Cache rejected pairs until a merge changes either group.
    known_pairs = NumbaList.empty_list(nb.int64)
    for k, (a, b) in enumerate(ord_index):
        # Skip edges internal to a group.
        group_a, group_b = best_groups[a], best_groups[b]
        if group_a == group_b:
            continue

        # Represent the unordered group pair by a single integer.
        pair = (min(group_a, group_b), max(group_a, group_b))
        pair_hash = pair[0] * num_nodes + pair[1]
        if pair_hash in known_pairs:
            continue

        # If requested, check whether there is already a track connection
        if track_node is not None:
            if track_used[a] or track_used[b]:
                continue
            if track_node[a] ^ track_node[b]:
                if not track_node[a]:
                    track_used[a] = True
                if not track_node[b]:
                    track_used[b] = True

        # Restrict the adjacency matrix and the predictions to the nodes in
        # the two candidate groups
        node_mask = np.where((best_groups == group_a) | (best_groups == group_b))[0]
        sub_pred = sm.linalg.submatrix(pred_adj, node_mask, node_mask).flatten()
        sub_adj = sm.linalg.submatrix(adj_mat, node_mask, node_mask).flatten()

        # Compute the current adjacency matrix between the two groups
        current_adj = (
            best_groups[node_mask] == best_groups[node_mask].reshape(-1, 1)
        ).flatten()

        # Join the two groups if it minimizes the loss
        current_loss = grouping_loss(sub_pred, sub_adj * current_adj)
        combined_loss = grouping_loss(sub_pred, sub_adj)
        if combined_loss < current_loss:
            best_groups[best_groups == pair[1]] = pair[0]
            if compute_score:
                best_loss += combined_loss - current_loss
            best_ids = np.append(best_ids, k)
            for pair_hash in list(known_pairs):
                pair_i = (pair_hash // num_nodes, pair_hash % num_nodes)
                if group_a in pair_i or group_b in pair_i:
                    known_pairs.remove(pair_hash)
        else:
            known_pairs.append(pair_hash)

    # Build the edge index
    best_index = ord_index[best_ids]

    return best_index, best_groups, best_loss


@nb.njit(cache=True)
def node_assignment_score(
    edge_index: np.ndarray,
    edge_pred: np.ndarray,
    num_nodes: int,
    track_node: np.ndarray | None = None,
) -> np.ndarray:
    """Finds the graph that produces the lowest grouping score and use
    union-find to find group IDs for each of the nodes in the graph.

    Parameters
    ----------
    edge_index : np.ndarray
        (2, E) Sparse incidence matrix
    edge_pred : TensorBatch
        (E, 2) Logits associated with each edge
    num_nodes : int
        Number of nodes in the graph, C
    track_node : np.ndarray, optional
        (C) Whether a node is a track fragment/particle or not

    Returns
    -------
    np.ndarray
        (C) Optimal group ID for each node
    """
    return _score_graph(edge_index, edge_pred, num_nodes, track_node, False)[1]


@nb.njit(cache=True)
def node_purity_mask(group_ids: np.ndarray, primary_ids: np.ndarray) -> np.ndarray:
    """Creates a mask that is `True` only for node which belong to a group
    with more exactly one primary.

    This is useful for shower clustering only, for which there can be no or
    multiple primaries in the group, making the primary identification
    ill-defined.

    Note: It is possible that the single true primary has been broken into
    several nodes. In that case, the primary is also ambiguous, skip.
    TODO: pick the most sensible primary in that case, too restrictive
    otherwise (complicated, though).

    Parameters
    ----------
    group_ids : np.ndarray
        (C) Array of cluster group IDs
    primary_ids : np.ndarray
        (C) Cluster of cluster primary IDs

    Returns
    -------
    np.ndarray
        (C) High purity node mask
    """
    purity_mask = np.ones(len(group_ids), dtype=np.bool_)
    for g in np.unique(group_ids):
        group_mask = np.where(group_ids == g)[0]
        if np.sum(primary_ids[group_mask] == 1) != 1:
            purity_mask[group_mask] = False

    return purity_mask


@nb.njit(cache=True)
def edge_purity_mask(
    edge_index: np.ndarray,
    part_ids: np.ndarray,
    group_ids: np.ndarray,
    primary_ids: np.ndarray,
) -> np.ndarray:
    """Creates a mask that is `True` only for edges which connect two nodes
    that both belong to a common group which has a single clear primary.

    This is useful for shower clustering only, for which there can be no or
    multiple primaries in the group, making the the edge classification
    ill-defined (no primary typically indicates a shower which originates
    outside of the active volume).

    Note: It is possible that the single true primary has been broken into
    several nodes; that is acceptable.

    Parameters
    ----------
    edge_index : np.ndarray
        (2, E) Sparse incidence matrix
    part_ids : np.ndarray
        (C) Array of cluster particle IDs
    group_ids : np.ndarray
        (C) Array of cluster group IDs
    primary_ids : np.ndarray
        (C) Array of cluster primary IDs

    Returns
    -------
    np.ndarray
        (E) High purity edge mask
    """
    # Start by building a mask of valid nodes
    node_valid_mask = np.ones(len(group_ids), dtype=np.bool_)
    for g in np.unique(group_ids):
        group_mask = np.where(group_ids == g)[0]
        primary_ids_g = primary_ids[group_mask]
        part_ids_g = part_ids[group_mask]
        if len(np.unique(part_ids_g[primary_ids_g == 1])) != 1:
            # If there not exactly one primary particle ID, the group
            # is not valid
            node_valid_mask[group_mask] = False

    # Edges that connect two invalid nodes are invalid
    purity_mask = node_valid_mask[edge_index[:, 0]] | node_valid_mask[edge_index[:, 1]]

    return purity_mask


def clustering_metrics(
    clusts: Sequence[np.ndarray],
    node_assn: np.ndarray,
    node_pred: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Computes several clustering metrics for a set of clusters.

    Parameters
    ----------
    clusts : List[np.ndarray]
        (C) List of cluster indexes
    node_assn : np.ndarray
        (C) True node groups labels
    node_pred : np.ndarray
        (C) Predicted node group labels

    Returns
    -------
    float
        Adjusted Rand Index (ARI)
    float
        Adjusted Mutual information (AMI)
    float
        Symetric Best Dice (SBD)
    float
        Purity
    float
        Efficiency
    """
    pred_vox = cluster_to_voxel_label(clusts, node_pred)
    true_vox = cluster_to_voxel_label(clusts, node_assn)
    ari_val = ari(true_vox, pred_vox)
    ami_val = ami(true_vox, pred_vox)
    sbd_val = sbd(true_vox, pred_vox)
    pur_val, eff_val = pur_eff(true_vox, pred_vox)

    return ari_val, ami_val, sbd_val, pur_val, eff_val


def voxel_efficiency_bipartite(
    clusts: Sequence[np.ndarray],
    node_assn: np.ndarray,
    node_pred: np.ndarray,
    primaries: Sequence[int] | np.ndarray,
) -> float:
    """Computes the fraction of secondary voxels that are associated to the
    correct primary.

    Parameters
    ----------
    clusts : List[np.ndarray]
        (C) List of cluster indexes
    node_assn : np.ndarray
        (C) True node groups labels
    node_pred : np.ndarray
        (C) Predicted node group labels
    primaries : np.ndarray
        (P) List of primary IDs

    Returns
    -------
    float
        Fraction of correctly assigned secondary voxels
    """
    others = [index for index in range(len(clusts)) if index not in primaries]
    tot_vox = np.sum([len(clusts[i]) for i in others])
    int_vox = np.sum([len(clusts[i]) for i in others if node_pred[i] == node_assn[i]])

    if tot_vox == 0:
        return 1.0
    return int_vox / tot_vox


@nb.njit(cache=True)
def cluster_to_voxel_label(
    clusts: Sequence[np.ndarray], node_labels: np.ndarray
) -> np.ndarray:
    """Turns a list of labels on clusters to an array of labels on voxels.

    Parameters
    ----------
    clusts : List[np.ndarray]
        (C) List of cluster indexes
    node_labels : np.ndarray
        (C) Node labels

    Returns
    -------
    np.ndarray
        (N) Voxel labels
    """
    counts = [len(c) for c in clusts]

    return np.repeat(node_labels, counts)
