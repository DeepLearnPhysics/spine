"""Direct tests for Graph-SPICE graph construction and evaluation."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from spine.data import TensorBatch
from spine.model.graph_spice.constructor import ClusterGraphConstructor
from spine.model.graph_spice.orphan import OrphanAssigner


def constructor_config(name="knn"):
    """Return a minimal two-shape graph constructor configuration."""
    graph = {"name": name, "k": 1} if name == "knn" else {"name": name, "r": 2.0}
    return {
        "graph": graph,
        "shapes": ["shower", "track"],
        "edge_threshold": 0.5,
        "kernel_fn": lambda left, right: -torch.sum((left - right) ** 2, dim=1),
        "label_edges": True,
    }


def graph_inputs():
    """Build one event containing one populated and one absent shape."""
    coords = TensorBatch(
        torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        counts=[3],
    )
    features = TensorBatch(torch.tensor([[0.0], [0.1], [0.2]]), counts=[3])
    shapes = TensorBatch(torch.zeros(3, dtype=torch.long), counts=[3])
    labels = TensorBatch(torch.tensor([0, 0, 1]), counts=[3])
    return coords, features, shapes, labels


@pytest.mark.parametrize("selector", ["name", "provider"])
@pytest.mark.parametrize("nested", [False, True])
def test_constructor_validates_and_builds_labeled_graphs(selector, nested):
    """Supported graph modes should build edges and preserve empty shapes."""
    for name in ("knn", "radius"):
        config = constructor_config(name)
        parameters = config["graph"]
        parameters.pop("name")
        config["graph"] = {
            selector: name,
            **({"config": parameters} if nested else parameters),
        }
        original = deepcopy(config["graph"])
        constructor = ClusterGraphConstructor(**config)
        assert config["graph"] == original
        graph = constructor(*graph_inputs())
        assert graph["edge_index"].shape[1] == 2
        assert graph["edge_label"].shape == graph["edge_prob"].shape
        assert graph["node_clusts"].counts.tolist() == [2]
        assert graph["node_clusts"].single_counts[-1] == 0

    with pytest.raises(ValueError, match="graph constructor"):
        ClusterGraphConstructor({}, ["shower"], 0.5)
    with pytest.raises(ValueError, match="not recognized"):
        ClusterGraphConstructor({"name": "bad"}, ["shower"], 0.5)


def test_constructor_prediction_evaluation_and_entry_selection():
    """Prediction, metrics, and graph slicing should cover populated/empty shapes."""
    constructor = ClusterGraphConstructor(**deepcopy(constructor_config()))
    graph = constructor(*graph_inputs())
    clusts, clust_shapes = constructor.fit_predict(graph)
    assert clusts.counts.tolist() == [1]
    assert clust_shapes.counts.tolist() == [1]

    graph["node_label"] = TensorBatch(torch.tensor([0, 0, 1]), counts=[3])
    metrics = constructor.evaluate(graph)
    assert len(metrics["ari"]) == 1
    assert metrics["ari_1"] == [1.0]
    averaged = constructor.evaluate(graph, mean=True)
    assert np.isscalar(averaged["purity"])

    entry = constructor.get_entry(graph, 0, 0)
    assert len(entry["node_coords"]) == 3
    assert len(entry["edge_index"]) == len(graph["edge_clusts"][0][0])
    graph["unexpected"] = object()
    with pytest.raises(KeyError, match="not recognized"):
        constructor.get_entry(graph, 0, 0)

    constructor.invert = False
    assert constructor.fit_predict(graph, threshold=0.0)[0].counts.tolist() == [1]


def test_orphan_assigner_mode_validation_and_radius_setup():
    """Orphan assignment should validate modes and construct radius fallback."""
    with pytest.raises(ValueError, match="knn.*radius"):
        OrphanAssigner("bad")
    assigner = OrphanAssigner("radius", radius=1.0, assign_all=True)
    assert assigner.dbscan.eps == 1.0
    assert OrphanAssigner("knn", k=1).mode == "knn"


@pytest.mark.parametrize("empty", [False, True])
def test_batched_radius_matches_individual_graphs(empty):
    """Preserve local edges, empty groups, edge labels and bilinear gradients."""
    from spine.model.graph_spice.kernel import BilinearKernel

    config = constructor_config("radius")
    config["graph"]["max_num_neighbors"] = 2
    config["shapes"] = ["track", "shower"]
    kernel = BilinearKernel(3, bias=True)
    config["kernel_fn"] = kernel
    candidate = ClusterGraphConstructor(**config)
    config["kernel_fn"] = lambda x, y: kernel(x, y)
    reference = ClusterGraphConstructor(**config)

    counts = [5, 0, 3]
    coords = TensorBatch(torch.arange(8).float()[:, None].repeat(1, 3) / 10, counts)
    x = torch.randn(8, 3, requires_grad=True)
    features = TensorBatch(x, counts)
    ids = torch.tensor([0, 1, 0, 1, 0, 1, 1, 1])
    shapes = TensorBatch(torch.full_like(ids, 4) if empty else ids, counts)
    labels = TensorBatch(torch.arange(8) // 2, counts)
    args = coords, features, shapes, labels
    actual, expected = candidate(*args), reference(*args)
    assert actual.keys() == expected.keys()
    for key in actual:
        left, right = actual[key], expected[key]
        assert left.counts.tolist() == right.counts.tolist()
        if key.endswith("clusts"):
            assert left.single_counts.tolist() == right.single_counts.tolist()
            for a, b in zip(left.index_list, right.index_list):
                assert torch.equal(a, b)
        else:
            torch.testing.assert_close(left.tensor, right.tensor)
    if not empty:
        params = (x, *kernel.parameters())
        grads = [
            torch.autograd.grad(g["edge_attr"].tensor.sum(), params)
            for g in (actual, expected)
        ]
        torch.testing.assert_close(*grads)


def test_batched_radius_preserves_scores_across_blocks():
    """An edge block can end within a semantic graph."""
    from spine.model.graph_spice.kernel import BilinearKernel

    config = constructor_config("radius")
    config["kernel_fn"] = BilinearKernel(2)
    constructor = ClusterGraphConstructor(**config)
    counts = [600]
    coords = TensorBatch(torch.zeros(600, 3), counts)
    shapes = TensorBatch(torch.zeros(600, dtype=torch.long), counts)
    features = TensorBatch(torch.randn(600, 2), counts)
    graph = constructor(coords, features, shapes)
    left, right = graph["edge_index"].tensor.T
    assert len(left) > 16384
    expected = constructor.kernel_fn(features.tensor[left], features.tensor[right])
    torch.testing.assert_close(graph["edge_attr"].tensor, expected.flatten())


def test_fragment_mapping_preserves_singletons_and_order():
    """Disabling every edge should produce one ordered fragment per node."""
    constructor = ClusterGraphConstructor(**constructor_config())
    graph = constructor(*graph_inputs())
    clusts, _ = constructor.fit_predict(graph, threshold=-1.0)
    np.testing.assert_array_equal(clusts.full_index, [0, 1, 2])
    np.testing.assert_array_equal(clusts.single_counts, [1, 1, 1])
