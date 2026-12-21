"""Tests for common dense projection and prediction layers."""

import numpy as np
import pytest
import torch

from spine.data import TensorBatch
from spine.model.common.act_norm import norm_factory
from spine.model.common.evidential import EvidentialModel
from spine.model.common.factories import final_factory, metric_fn_factory
from spine.model.common.final import FinalEvidential, FinalLinear, FinalMLP
from spine.model.common.mlp import MLP


def test_mlp_validates_widths_and_projects_features():
    """The shared MLP validates its topology and produces the final width."""
    model = MLP(
        3,
        depth=2,
        width=(5, 7),
        activation="relu",
        normalization="none",
    )

    assert model(torch.randn(4, 3)).shape == (4, 7)
    with pytest.raises(ValueError, match="once for each hidden layer"):
        MLP(
            3,
            depth=2,
            width=(5,),
            activation="relu",
            normalization="none",
        )
    for kwargs in (
        {"in_channels": 0, "depth": 1, "width": 2},
        {"in_channels": 2, "depth": 0, "width": 2},
        {"in_channels": 2, "depth": 1, "width": 0},
    ):
        with pytest.raises(ValueError, match="positive"):
            MLP(**kwargs, activation="relu", normalization="none")


@pytest.mark.parametrize(
    ("head", "output_width"),
    [
        (FinalLinear(3, 2), 2),
        (
            FinalMLP(
                3,
                2,
                depth=1,
                width=4,
                activation="relu",
                normalization="none",
            ),
            2,
        ),
    ],
)
def test_final_heads_preserve_batching(head, output_width):
    """Dense prediction heads preserve TensorBatch entry counts."""
    features = TensorBatch(torch.randn(5, 3), counts=torch.tensor([2, 3]))

    output = head(features)

    assert output.torch_tensor().shape == (5, output_width)
    assert torch.equal(output.counts, features.counts)


def test_final_heads_require_torch_backing():
    """Dense prediction heads reject NumPy-backed batches explicitly."""
    features = TensorBatch(np.ones((2, 3), dtype=np.float32), counts=[2])

    with pytest.raises(TypeError, match="not backed by a torch"):
        FinalLinear(3, 2)(features)


def test_evidential_model_constructs_valid_distribution_parameters():
    """Evidential heads construct and constrain all four NIG parameters."""
    config = {
        "depth": 1,
        "width": 5,
        "activation": "relu",
        "normalization": "none",
    }
    model = EvidentialModel(3, config)
    output = model(torch.randn(4, 3))

    assert output.shape == (4, 4)
    assert torch.all(output[:, 1] >= 0)
    assert torch.all(output[:, 2] >= 1)
    assert torch.all(output[:, 3] >= 0)

    with pytest.raises(ValueError, match="exactly four"):
        FinalEvidential(3, 2, mlp=config)


def test_positive_and_evidential_final_heads_preserve_batching():
    """Specialized final heads return constrained batched predictions."""
    features = TensorBatch(torch.randn(5, 3), counts=torch.tensor([2, 3]))
    mlp = {
        "depth": 1,
        "width": 5,
        "activation": "relu",
        "normalization": "none",
    }

    positive = FinalMLP(3, 2, positive_out=True, **mlp)(features)
    evidential = FinalEvidential(3, 4, mlp=mlp)(features)

    assert torch.all(positive.torch_tensor() > 0)
    assert evidential.shape == (5, 4)
    assert torch.equal(evidential.counts, features.counts)


def test_common_output_factories_resolve_public_components():
    """Prediction-head and metric factories instantiate named components."""
    head = final_factory(3, name="linear", out_channels=2)
    metric = metric_fn_factory("iou")

    assert isinstance(head, FinalLinear)
    assert isinstance(metric, torch.nn.Module)


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ("layer_norm", torch.nn.LayerNorm(4)),
        ({"provider": "group_norm", "num_groups": 2}, torch.nn.GroupNorm(2, 4)),
    ],
)
def test_dense_normalization_uses_feature_width(cfg, expected):
    """Match native PyTorch normalization for a single dense row."""
    x = torch.randn(1, 4)
    torch.testing.assert_close(norm_factory(cfg, 4)(x), expected(x))


def test_explicit_normalization_shape():
    """A standalone normalization can provide its own width."""
    layer = norm_factory({"provider": "layer_norm", "normalized_shape": 5})
    assert layer.normalized_shape == (5,)


def test_singleton_batch_norm_preserves_statistics_and_gradients():
    """Singletons use the current buffers without toggling training mode."""
    layer = norm_factory("batch_norm", 3)
    native = torch.nn.BatchNorm1d(3)
    x = torch.randn(5, 3)
    torch.testing.assert_close(layer(x), native(x))
    single = torch.randn(1, 3, requires_grad=True)
    output = layer(single)
    torch.testing.assert_close(output, native.eval()(single))
    output.sum().backward()
    assert layer.training
    for tensor in (single, layer.weight, layer.bias):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    torch.testing.assert_close(layer.state_dict(), native.state_dict())
    native.load_state_dict(layer.state_dict())
    torch.testing.assert_close(layer.eval()(single), native(single))


def test_singleton_batch_norm_without_running_statistics():
    """Do not invent statistics when tracking was explicitly disabled."""
    layer = norm_factory({"provider": "batch_norm", "track_running_stats": False}, 3)
    with pytest.raises(ValueError, match="more than 1 value"):
        layer(torch.randn(1, 3))
