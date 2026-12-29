"""Direct tests for spconv operations without changing the process backend."""

import pytest
import torch

pytest.importorskip("spconv")

from spconv.cppconstants import CPU_ONLY_BUILD

from spine.model.sparse.backends import spconv


@pytest.fixture
def sites():
    """Include a negative site, two occupied events and an empty event."""
    return spconv.create_tensor(
        features=torch.tensor([[2.0], [6.0], [3.0]]),
        coordinates=torch.tensor([[0, -2, 0, 0], [0, -1, 0, 0], [2, 1, 1, 1]]),
    )


@pytest.mark.parametrize("reduction, expected", [("first", 2), ("mean", 4), ("sum", 8)])
def test_duplicate_sites(reduction, expected):
    """Aggregation preserves the order of first occurrences."""
    x = spconv.create_tensor(
        features=torch.tensor([[2.0], [3.0], [6.0]]),
        coordinates=torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]),
        duplicate_reduction=reduction,
    )
    assert x.F.flatten().tolist() == [expected, 3]
    assert spconv.unique_index(x).tolist() == [0, 1]
    assert spconv.inverse_mapping(x).tolist() == [0, 1, 0]


def test_coordinate_contract(sites):
    """Validate map reuse and preserve native site order in feature operations."""
    key = spconv.coordinate_map_key(sites)
    assert key.get_tensor_stride() == spconv.tensor_stride(sites) == (1, 1, 1)
    other = spconv.create_tensor(features=sites.F * 2, coordinate_map_key=key)
    assert other.coordinate_manager is key
    torch.testing.assert_close((sites + other).F, 3 * sites.F)
    torch.testing.assert_close((sites * other).F, 2 * sites.F.square())
    torch.testing.assert_close((other / sites).F, torch.full_like(sites.F, 2))
    torch.testing.assert_close(
        spconv.concatenate(sites, other).F, torch.cat([sites.F, other.F], 1)
    )

    # Pruning requires a fresh map and disallows arithmetic with the old one.
    selected = spconv.module("Pruning")()(sites, torch.tensor([True, False, True]))
    torch.testing.assert_close(
        spconv.coordinates(selected), spconv.coordinates(sites)[[0, 2]]
    )
    with pytest.raises(ValueError, match="matching coordinates"):
        spconv.concatenate(sites, selected)
    with pytest.raises(ValueError, match="Feature count"):
        key.replace(sites.F[:1])


def test_invalid_sites(sites):
    """Fail explicitly on unsupported or ambiguous spatial requests."""
    with pytest.raises(ValueError, match="Provide coordinates"):
        spconv.create_tensor(features=sites.F)
    with pytest.raises(ValueError, match="Unknown duplicate"):
        spconv.create_tensor(
            features=sites.F, coordinates=torch.zeros(3, 4), duplicate_reduction="bad"
        )
    with pytest.raises(NotImplementedError, match="three spatial"):
        spconv.create_tensor(features=sites.F, coordinates=torch.zeros(3, 3))
    with pytest.raises(NotImplementedError, match="interpolation"):
        spconv.features_at_coordinates(sites, torch.full((1, 4), 0.5))
    with pytest.raises(ValueError, match="Unknown sparse"):
        spconv.module("Unknown")


def test_pooling_and_broadcast(sites):
    """Reduce over negative windows and retain event identity across a gap."""
    x = spconv.module("MaxPooling")(
        (2, 2, 2), stride=2, dilation=1, kernel_generator=None, dimension=3
    )(sites)
    assert spconv.tensor_stride(x) == (2, 2, 2)
    assert spconv.coordinates(x).tolist() == [[0, -2, 0, 0], [2, 0, 0, 0]]
    assert x.F.flatten().tolist() == [6, 3]
    pooled = spconv.module("GlobalAvgPooling")()(sites)
    assert pooled.F.flatten().tolist() == [4, 3]
    assert spconv.module("GlobalMaxPooling")()(sites).F.flatten().tolist() == [6, 3]
    result = spconv.module("BroadcastMultiplication")()(sites, pooled)
    assert result.F.flatten().tolist() == [8, 24, 9]


def convolution(size, stride=1, transpose=False):
    """Construct a single-channel layer using the frontend contract."""
    op = "ConvolutionTranspose" if transpose else "Convolution"
    return spconv.module(op)(
        1,
        1,
        kernel_size=size,
        stride=stride,
        dilation=1,
        bias=True,
        dimension=3,
        kernel_generator=None,
        expand_coordinates=False,
    )


def test_convolution_guards(sites):
    """Reject invalid lattices and inverse operations before dispatch."""
    with pytest.raises(NotImplementedError, match="isotropic"):
        convolution((2, 3, 2))
    with pytest.raises(NotImplementedError, match="paired"):
        convolution(2, 2, True)(sites)
    off_grid = spconv.create_tensor(
        features=sites.F, coordinates=spconv.coordinates(sites), tensor_stride=(2, 2, 2)
    )
    with pytest.raises(ValueError, match="stride lattice"):
        convolution(3)(off_grid)

    # Simulate a malformed map at the adapter boundary.
    sites.key.stride = (1, 1)
    with pytest.raises(ValueError, match="three spatial"):
        convolution(1)(sites)


def test_pointwise_layers(sites):
    """Use the registered activation and trainable pointwise projection."""
    assert spconv.module("Network")(3).D == 3
    x = spconv.module("ReLU")()(sites)
    torch.testing.assert_close(x.F, sites.F)
    proj = convolution(1)
    proj(x).F.sum().backward()
    assert proj.kernel.grad.item() == 11
    assert proj.bias.grad.item() == 3


@pytest.mark.skipif(not CPU_ONLY_BUILD, reason="CPU kernels require the CPU wheel")
def test_native_encoder_decoder(sites):
    """Exercise real submanifold, down and inverse kernels in the test process."""
    with torch.no_grad():
        sub = convolution(3)(sites)
        down = convolution(2, 2)(sub)
        restored = convolution(2, 2, True)(down)
    assert sub.key is sites.key
    assert down.key.parent is sites.key
    assert down.coordinate_manager is sites.key
    assert restored.key is sites.key
    assert torch.isfinite(restored.F).all()
