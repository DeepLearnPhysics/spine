"""Resolve sparse execution settings without eagerly importing optional engines."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

from spine.utils.conditional import torch

# The sparse frontend subclasses native layers once, at import time.
_BOUND_BACKEND: str | None = None


def resolve_backend(requested: str | None = None) -> str:
    """Resolve the explicit backend, an existing binding, or the environment.

    Parameters
    ----------
    requested : str, optional
        Explicit engine name. If omitted, use the bound engine, then
        SPINE_SPARSE_BACKEND, falling back to minkowski.

    Returns
    -------
    str
        Validated engine name for the current process.
    """
    if requested is None:
        requested = _BOUND_BACKEND or os.getenv("SPINE_SPARSE_BACKEND", "minkowski")
    if requested not in ("minkowski", "spconv"):
        raise ValueError(
            f"Unsupported sparse backend {requested!r}. Choose minkowski or spconv."
        )
    if _BOUND_BACKEND is not None and requested != _BOUND_BACKEND:
        raise ValueError(
            f"Sparse layers are already bound to {_BOUND_BACKEND}. "
            f"Start a new process to select {requested} before importing sparse models."
        )
    return requested


def bind_backend(requested: str | None = None) -> str:
    """Bind the engine before the first model import in each worker process.

    Parameters
    ----------
    requested : str, optional
        Explicit engine name. If omitted, use the bound engine, then
        SPINE_SPARSE_BACKEND, falling back to minkowski.

    Returns
    -------
    str
        Engine name bound to this worker.
    """
    global _BOUND_BACKEND
    _BOUND_BACKEND = resolve_backend(requested)
    return _BOUND_BACKEND


def validate_precision(
    precision: str | None, backend: str, dtype: str, cuda: bool
) -> None:
    """Reject unsupported combinations before loading weights or running kernels.

    Parameters
    ----------
    precision : str or None
        Compute policy (fp32, tf32 or fp16). None preserves current settings.
    backend : str
        Sparse engine selected for this worker.
    dtype : str
        Floating-point dtype for inputs and stored model parameters.
    cuda : bool
        Whether the worker will run on CUDA.
    """
    if precision is None:
        return
    if precision not in ("fp32", "tf32", "fp16"):
        raise ValueError("precision must be null, fp32, tf32 or fp16.")
    if dtype != "float32":
        raise ValueError("Explicit precision requires dtype: float32.")
    if precision in ("tf32", "fp16") and not cuda:
        raise ValueError(f"{precision} requires a CUDA device.")
    if precision == "fp16" and backend != "spconv":
        raise ValueError("Mixed fp16 requires sparse_backend: spconv.")


@contextmanager
def precision_scope(precision: str | None, backend: str) -> Iterator[None]:
    """Apply CUDA math settings for a forward or backward pass, restoring on error.

    These flags are process-wide. Concurrent execution with different math
    policies in the same process is unsupported.

    Parameters
    ----------
    precision : str or None
        Compute policy (fp32, tf32 or fp16). None preserves current settings.
    backend : str
        Sparse engine selected for this worker.
    """
    if precision is None:
        yield
        return
    enabled = precision == "tf32"
    sparse_scope = nullcontext()
    if backend == "spconv":
        from .sparse.backends.spconv import tf32_scope

        sparse_scope = tf32_scope(enabled)
    previous = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled
        with sparse_scope:
            yield
    finally:
        torch.set_float32_matmul_precision(previous)
        torch.backends.cudnn.allow_tf32 = cudnn


def _half_features(module: Any, inputs: Any, output: Any) -> Any:
    """Reduce only the feature plane after the FP32 stem and optional input norm."""
    return output.replace_features(output.F.half())


def _float_outputs(module: Any, inputs: Any, output: dict[str, Any]) -> dict[str, Any]:
    """Restore FP32 at all backbone exits, including the PPN skip connections."""

    def restore(tensor: Any) -> Any:
        """Keep coordinate provenance intact while casting features."""
        return tensor.replace_features(tensor.F.float())

    return {
        key: [restore(x) for x in value] if isinstance(value, list) else restore(value)
        for key, value in output.items()
    }


def enable_mixed_backbone(net: Any) -> None:
    """Use FP16 sparse convolutions inside UResNet and retain FP32 task heads.

    The spconv adapter casts kernels to the feature dtype at execution time.
    No parameter is replaced, keeping optimizer state and checkpoints in FP32.

    Parameters
    ----------
    net : torch.nn.Module
        Network whose UResNet backbones receive feature conversion hooks.
    """
    from .cnn.uresnet_layers import UResNet

    backbones = [module for module in net.modules() if isinstance(module, UResNet)]
    if not backbones:
        raise ValueError("Mixed fp16 requires a UResNet backbone.")
    for backbone in backbones:
        encoder = backbone.encoder
        stem = (
            encoder.input_norm
            if encoder.input_norm is not None
            else encoder.input_layer
        )
        stem.register_forward_hook(_half_features)
        backbone.register_forward_hook(_float_outputs)
