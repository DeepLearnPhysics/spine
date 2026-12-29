"""Check process binding and the scope of precision overrides."""

import pytest
import torch

from spine.model import execution


def test_backend_precedence(monkeypatch):
    """Explicit configuration wins until sparse layers are bound."""
    monkeypatch.setattr(execution, "_BOUND_BACKEND", None)
    monkeypatch.delenv("SPINE_SPARSE_BACKEND", raising=False)
    assert execution.resolve_backend() == "minkowski"
    monkeypatch.setenv("SPINE_SPARSE_BACKEND", "spconv")
    assert execution.resolve_backend() == "spconv"
    assert execution.bind_backend("minkowski") == "minkowski"
    assert execution.resolve_backend() == "minkowski"
    with pytest.raises(ValueError, match="already bound"):
        execution.bind_backend("spconv")


@pytest.mark.parametrize(
    "policy,backend,dtype,cuda",
    [
        ("fp16", "minkowski", "float32", True),
        ("fp16", "spconv", "float32", False),
        ("tf32", "spconv", "float32", False),
        ("fp32", "minkowski", "float64", False),
        ("invalid", "spconv", "float32", True),
    ],
)
def test_invalid_precision(policy, backend, dtype, cuda):
    """Fail before launching unsupported kernels."""
    with pytest.raises(ValueError):
        execution.validate_precision(policy, backend, dtype, cuda)


def test_precision_scope():
    """Restore both PyTorch flags even when forward raises."""
    previous = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
    with pytest.raises(RuntimeError):
        with execution.precision_scope("fp32", "minkowski"):
            assert not torch.backends.cuda.matmul.allow_tf32
            assert not torch.backends.cudnn.allow_tf32
            raise RuntimeError
    assert (
        torch.get_float32_matmul_precision(),
        torch.backends.cudnn.allow_tf32,
    ) == previous


def test_unknown_backend():
    """Reject typos before importing optional engines."""
    with pytest.raises(ValueError, match="Unsupported sparse backend"):
        execution.resolve_backend("unknown")


def test_spconv_precision_scope():
    """Restore both independent TF32 switches when a pass raises."""
    constants = pytest.importorskip("spconv.constants")
    before = constants.SPCONV_ALLOW_TF32
    with pytest.raises(RuntimeError, match="abort"):
        with execution.precision_scope("tf32", "spconv"):
            assert constants.SPCONV_ALLOW_TF32
            assert torch.backends.cuda.matmul.allow_tf32
            with execution.precision_scope("fp32", "spconv"):
                assert not constants.SPCONV_ALLOW_TF32
            assert constants.SPCONV_ALLOW_TF32
            raise RuntimeError("abort")
    assert constants.SPCONV_ALLOW_TF32 == before


def test_mixed_requires_backbone():
    """Do not silently enable partial precision on unrelated models."""
    with pytest.raises(ValueError, match="UResNet"):
        execution.enable_mixed_backbone(torch.nn.Linear(1, 1))


@pytest.mark.parametrize("normalize", [False, True])
def test_mixed_boundary_hooks(normalize, monkeypatch):
    """Keep stem, decoder exits and skip connections in FP32."""
    from spine.model import sparse
    from spine.model.cnn.uresnet_layers import UResNet

    net = UResNet(
        dict(
            depth=2,
            reps=1,
            filters=4,
            num_input=1,
            input_norm=normalize,
            norm_layer="batch_norm",
            activation="relu",
        )
    )
    encoder = net.encoder
    encoder.input_layer = torch.nn.Identity()
    if normalize:
        encoder.input_norm = torch.nn.Identity()
    x = sparse.SparseTensor(
        torch.ones(2, 1), torch.tensor([[0, 1, 1, 1], [0, 2, 2, 2]]).int()
    )

    # Stop at the boundary so the test needs no half-precision CPU convolutions.
    def forward(data):
        y = encoder.input_layer(data)
        if normalize:
            assert y.F.dtype == torch.float32
            y = encoder.input_norm(y)
        assert y.F.dtype == torch.float16
        return {"final_tensor": y, "decoder_tensors": [y]}

    monkeypatch.setattr(net, "forward", forward)
    execution.enable_mixed_backbone(net)
    out = net(x)
    for result in [out["final_tensor"], *out["decoder_tensors"]]:
        torch.testing.assert_close(result.F, x.F)
        assert torch.equal(result.C, x.C)
