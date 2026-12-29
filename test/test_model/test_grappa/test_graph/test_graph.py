"""Behavioral tests for GNN graph constructors."""

from types import SimpleNamespace

import numpy as np
import pytest

from spine.model.grappa.graph import (
    BipartiteGraph,
    CompleteGraph,
    DelaunayGraph,
    KNNGraph,
    LoopGraph,
    MSTGraph,
)


@pytest.mark.parametrize(
    ("constructor", "expected_counts"),
    [
        (CompleteGraph(directed=True), [1, 0]),
        (KNNGraph(k=1, directed=True), [2, 0]),
        (MSTGraph(directed=True), [1, 0]),
        (DelaunayGraph(directed=True), [1, 0]),
        (BipartiteGraph(directed=True), [1, 0]),
        (LoopGraph(directed=True), [2, 1]),
    ],
)
def test_graph_constructor_returns_consistent_edge_counts(
    graph_data,
    graph_labels,
    graph_clusters,
    constructor,
    expected_counts,
):
    data = graph_labels if isinstance(constructor, BipartiteGraph) else graph_data
    edge_index, _, _ = constructor(data, graph_clusters)

    assert edge_index.index.shape[0] == 2
    assert edge_index.index.shape[1] == sum(expected_counts)
    assert np.array_equal(edge_index.counts, expected_counts)


def test_undirected_graph_interleaves_reciprocal_edges(
    graph_data,
    graph_clusters,
):
    edge_index, _, _ = CompleteGraph(directed=False)(
        graph_data,
        graph_clusters,
    )

    assert np.array_equal(edge_index.counts, [2, 0])
    assert np.array_equal(edge_index.index[:, 0], edge_index.index[::-1, 1])


def test_knn_rejects_nonpositive_neighbor_count():
    with pytest.raises(ValueError, match="positive"):
        KNNGraph(k=0)


def test_undirected_knn_deduplicates_neighbor_pairs(
    graph_data,
    graph_clusters,
):
    edge_index, _, _ = KNNGraph(k=1, directed=False)(
        graph_data,
        graph_clusters,
    )

    assert np.array_equal(edge_index.counts, [2, 0])


def test_mst_connects_clusters_at_zero_distance():
    edge_index = MSTGraph._generate(
        np.array([0, 0], dtype=np.int64),
        np.zeros((2, 2), dtype=np.float64),
    )

    assert edge_index.shape == (2, 1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dist_method": "bad"}, "method not recognized"),
        ({"dist_algorithm": "bad"}, "algorithm not recognized"),
        ({"max_length": [1.0]}, "provide the list of classes"),
        (
            {"max_length": [1.0, 2.0], "classes": [0, 1]},
            "upper triangular",
        ),
    ],
)
def test_graph_base_validates_distance_configuration(kwargs, message):
    """Distance modes and class-dependent cut matrices are validated early."""
    with pytest.raises(ValueError, match=message):
        CompleteGraph(**kwargs)


def test_graph_base_builds_class_cut_matrix_and_warns_for_legacy_distance():
    """Upper-triangle cuts are symmetric and legacy distance is explicit."""
    graph = CompleteGraph(
        max_length=[1.0, 2.0, 3.0],
        classes=[0, 1],
    )
    np.testing.assert_allclose(graph.max_length, [[1.0, 2.0], [2.0, 3.0]])
    with pytest.warns(FutureWarning, match="legacy"):
        legacy = CompleteGraph(dist_algorithm="recursive")
    assert legacy.dist_iterative and legacy.dist_legacy


def test_graph_filters_groups_class_lengths_and_edge_overflow(
    graph_data,
    graph_clusters,
):
    """Post-construction filters update per-event edge counts consistently."""
    from spine.data import TensorBatch

    edge_index, _, _ = CompleteGraph(directed=True)(
        graph_data,
        graph_clusters,
        groups=TensorBatch(np.array([0, 1, 0]), [2, 1]),
    )
    assert edge_index.counts.tolist() == [0, 0]

    classes = TensorBatch(np.array([0, 1, 0]), [2, 1])
    graph = CompleteGraph(
        directed=True,
        max_length=[10.0, 0.0, 10.0],
        classes=[0, 1],
    )
    edge_index, _, _ = graph(graph_data, graph_clusters, classes=classes)
    assert edge_index.counts.tolist() == [0, 0]

    with pytest.warns(UserWarning, match="too many edges"):
        edge_index, _, _ = CompleteGraph(directed=True, max_count=0)(
            graph_data,
            graph_clusters,
        )
    assert edge_index.counts.tolist() == [0, 0]


def test_graph_restriction_and_required_distance_guards(graph_clusters, graph_data):
    """Direct graph helpers reject unavailable cut and distance context."""
    graph = CompleteGraph()
    with pytest.raises(RuntimeError, match="without a maximum length"):
        graph.restrict(np.empty((2, 0), int), np.zeros(2, int), np.zeros((3, 3)))

    graph.max_length = np.ones((2, 2))
    with pytest.raises(ValueError, match="require cluster classes"):
        graph.restrict(
            np.array([[0], [1]]),
            np.array([1, 0]),
            np.ones((3, 3)),
        )
    with pytest.raises(ValueError, match="requires `dist_mat`"):
        KNNGraph(k=1).generate(data=graph_data, clusts=graph_clusters, dist_mat=None)
    with pytest.raises(ValueError, match="requires `dist_mat`"):
        MSTGraph().generate(data=graph_data, clusts=graph_clusters, dist_mat=None)


def test_loop_and_bipartite_validate_orientation(graph_data, graph_clusters):
    """Special graph topologies enforce their direction and truth contracts."""
    with pytest.raises(ValueError, match="loop graphs"):
        LoopGraph(directed=False)
    with pytest.raises(ValueError, match="directed_to"):
        BipartiteGraph(directed_to="both")
    with pytest.raises(TypeError, match="structured cluster labels"):
        BipartiteGraph(directed=True)(graph_data, graph_clusters)

    edges = BipartiteGraph._generate(
        np.array([0, 0]),
        np.array([True, False]),
        directed=True,
        directed_to="primary",
    )
    assert edges[:, 0].tolist() == [1, 0]
    with pytest.raises(ValueError, match="orientation"):
        BipartiteGraph._generate(
            np.array([0, 0]),
            np.array([True, False]),
            directed=True,
            directed_to="bad",
        )


def test_delaunay_falls_back_for_degenerate_triangulation(monkeypatch):
    """Degenerate voxel geometry falls back to a complete cluster graph."""
    import spine.model.grappa.graph.delaunay as module

    cluster_ids = np.array([0, 1])
    clusters = [np.array([0, 1]), np.array([2, 3])]
    points = np.zeros((4, 3))

    monkeypatch.setattr(
        module,
        "Delaunay",
        lambda *_args, **_kwargs: SimpleNamespace(simplices=np.array([[0, 1]])),
    )
    edges = DelaunayGraph._generate_entry(points, clusters, cluster_ids)
    assert edges.tolist() == [[0], [1]]

    monkeypatch.setattr(
        module,
        "Delaunay",
        lambda *_args, **_kwargs: SimpleNamespace(simplices=np.array([[0, 2]])),
    )
    edges = DelaunayGraph._generate_entry(points, clusters, cluster_ids)
    assert edges.tolist() == [[0], [1]]


def test_graph_count_helpers_handle_empty_edges() -> None:
    """Empty graph collections retain one zero count per batch entry."""
    counts = CompleteGraph.edge_counts(
        np.empty((2, 0), dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        2,
    )
    assert counts.tolist() == [0, 0]


def test_delaunay_generate_handles_only_singleton_graphs(graph_data) -> None:
    """A batch containing only singleton graphs produces a typed empty index."""
    from spine.data import IndexBatch

    clusters = IndexBatch(
        [np.array([0]), np.array([2])],
        spans=[2, 1],
        counts=[1, 1],
        single_counts=[1, 1],
    )
    edges, counts = DelaunayGraph().generate(
        data=graph_data, clusts=clusters, dist_mat=None
    )
    assert edges.shape == (2, 0)
    assert counts.tolist() == [0, 0]


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("cut", [0.0, 3.0, 3.5, [0.0, 4.0, 1.0]])
def test_legacy_restricted_edges(graph_data, graph_clusters, directed, cut):
    """Match the full distance matrix at and around a strict distance cut."""
    from spine.data import TensorBatch
    from spine.model.grappa.model import GrapPA

    with pytest.warns(FutureWarning):
        graph = CompleteGraph(
            max_length=cut,
            classes=[0, 1],
            directed=directed,
            dist_algorithm="recursive",
        )
    model = SimpleNamespace(graph_constructor=graph, graph_group_by=None)
    shapes = TensorBatch(np.array([0, 1, 0]), graph_clusters.counts)
    expected, _, pairs = graph(graph_data, graph_clusters, shapes)
    actual, closest = GrapPA._make_edge_index(model, graph_data, graph_clusters, shapes)
    np.testing.assert_array_equal(actual.index, expected.index)
    np.testing.assert_array_equal(actual.counts, expected.counts)
    i, j = expected.index
    np.testing.assert_array_equal(closest[i, j], pairs[i, j])
    if isinstance(cut, list):
        with pytest.raises(ValueError, match="cluster classes"):
            graph.restricted_edges(graph_data, graph_clusters, None, None)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_legacy_pairs_match_reference(dtype):
    """Preserve seed order and ties on unequal, overlapping and distant sets."""
    from spine.math.distance import closest_pair_legacy, farthest_pair
    from spine.model.grappa.graph.complete import _legacy_pair

    rng = np.random.default_rng(42)
    for i in range(40):
        a = rng.integers(0, 6, size=(1 + i % 11, 3)).astype(dtype)
        b = rng.integers(0, 6, size=(1 + i % 7, 3)).astype(dtype)
        if i == 39:
            b += 50000
        seeds = [np.array(farthest_pair(x, True)[:2]) for x in (a, b)]
        actual = _legacy_pair(a, b, *seeds)
        expected = closest_pair_legacy(a, b, True)
        assert actual[:2] == expected[:2]
        assert dtype(actual[2]) == dtype(expected[2])


def test_complete_graph_skips_empty_and_singleton_events():
    """Edge order stays row-major with global offsets across empty entries."""
    edges, counts = CompleteGraph._generate(np.array([1, 3, 0, 2]))
    np.testing.assert_array_equal(edges, [[1, 1, 2, 4], [2, 3, 3, 5]])
    np.testing.assert_array_equal(counts, [0, 3, 0, 1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pair_mask_rounds_before_strict_class_cut(dtype):
    """Match the stored distance precision and respect disabled class pairs."""
    from spine.model.grappa.graph.complete import _pair_mask

    voxels = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=dtype)
    clusters = [np.array([i]) for i in range(4)]
    edges = np.array([[0, 0, 0, 1], [1, 2, 3, 2]])
    classes = np.array([0, 1, 1, 0])
    limits = np.array([[0, np.sqrt(2)], [np.sqrt(2), 1]])
    closest = np.full((4, 4), -1)
    keep = _pair_mask(voxels, clusters, edges, classes, limits, closest)

    np.testing.assert_array_equal(keep, [dtype == np.float32, True, False, False])
    assert closest[0, 2] == closest[2, 0] == 0
    assert closest[0, 3] == -1


@pytest.mark.parametrize(
    ("values", "error"),
    [([0, 1], ValueError), ([0.0, 1.0, 0.0], ValueError), ([0, 2, 0], IndexError)],
)
def test_restricted_edges_validate_classes(graph_data, graph_clusters, values, error):
    """Reject invalid class lookups before calling the compiled kernel."""
    from spine.data import TensorBatch

    graph = CompleteGraph(max_length=[1, 2, 3], classes=[0, 1])
    classes = TensorBatch(np.array(values), np.array([len(values)]))
    with pytest.raises(error):
        graph.restricted_edges(graph_data, graph_clusters, classes, None)
