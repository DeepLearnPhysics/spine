"""Tests for optional normalization at the UResNet boundaries."""

import pytest
import torch

from spine.model import sparse
from spine.model.cnn.normalizations import PixelNorm
from spine.model.cnn.uresnet_layers import UResNet
from spine.model.uresnet.ppn.model import UResNetPPN


@pytest.mark.parametrize("input_norm", [False, True])
@pytest.mark.parametrize("output_norm", [False, True])
def test_boundary_norms(cnn_config, sparse_table, input_norm, output_norm):
    """Only the first split and last decoder plane change."""
    model = UResNet(
        dict(
            cnn_config,
            reps=2,
            norm_layer="batch_norm",
            input_norm=input_norm,
            output_norm=output_norm,
        )
    )
    first, second = model.encoder.encoding_block[0]
    assert isinstance(
        first.norm1, torch.nn.Identity if input_norm else sparse.BatchNorm
    )
    assert isinstance(first.norm2, sparse.BatchNorm)
    assert isinstance(second.norm1, sparse.BatchNorm)
    assert isinstance(model.encoder.input_norm, sparse.BatchNorm) == input_norm
    assert isinstance(model.decoder.output_norm, sparse.BatchNorm) == output_norm

    output = model(sparse_table)
    stem = output["encoder_tensors"][0].features
    final = output["decoder_tensors"][-1].features
    if input_norm:
        torch.testing.assert_close(
            stem.mean(0), torch.zeros_like(stem[0]), atol=1e-5, rtol=0
        )
    if output_norm:
        torch.testing.assert_close(
            final.mean(0), torch.zeros_like(final[0]), atol=1e-5, rtol=0
        )
    final.square().mean().backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("disabled", [None, False])
def test_boundary_norm_legacy_checkpoint(cnn_config, sparse_table, disabled):
    """A disabled boundary keeps the original parameter names and predictions."""
    cfg = dict(cnn_config, norm_layer="batch_norm")
    original = UResNet(cfg).eval()
    model = UResNet(dict(cfg, input_norm=disabled, output_norm=disabled)).eval()
    model.load_state_dict(original.state_dict(), strict=True)
    assert any(
        k.startswith("encoder.encoding_block.0.0.norm1.") for k in model.state_dict()
    )
    assert model.encoder.input_norm is None
    assert model.decoder.output_norm is None
    with torch.no_grad():
        expected = original(sparse_table)["decoder_tensors"][-1].features
        actual = model(sparse_table)["decoder_tensors"][-1].features
    torch.testing.assert_close(actual, expected)


def test_independent_boundary_providers(cnn_config, sparse_table):
    """A custom stem and output can use different providers and settings."""
    cfg = dict(
        cnn_config,
        input_norm={"provider": "pixel_norm", "eps": 1e-6},
        output_norm={"provider": "batch_norm", "affine": False},
    )
    model = UResNet(cfg)
    assert isinstance(model.encoder.input_norm, PixelNorm)
    assert model.encoder.input_norm.eps == 1e-6
    assert isinstance(model.decoder.output_norm, sparse.BatchNorm)
    assert not list(model.decoder.output_norm.parameters())
    assert model(sparse_table)["decoder_tensors"][-1].features.isfinite().all()


def test_ppn_boundary_norms(cnn_config):
    """Proposal decoding shares the backbone without a second segmentation BN."""
    cfg = dict(
        cnn_config,
        num_classes=5,
        norm_layer="batch_norm",
        input_norm=True,
        output_norm=True,
        lattice={"period": 2},
    )
    model = UResNetPPN(cfg, ppn={})
    assert isinstance(model.uresnet.output[0], torch.nn.Identity)
    assert isinstance(model.uresnet.backbone.decoder.output_norm, sparse.BatchNorm)
    assert cfg["input_norm"] is True


def test_invalid_boundary_norms(cnn_config):
    """Reject ambiguous switches and missing decoder planes."""
    with pytest.raises(TypeError, match="normalization provider"):
        UResNet(dict(cnn_config, input_norm=1))
    with pytest.raises(ValueError, match="decoder level"):
        UResNet(dict(cnn_config, depth=1, output_norm=True))
