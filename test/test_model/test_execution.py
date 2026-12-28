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
