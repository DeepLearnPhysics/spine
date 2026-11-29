"""PyTorch runtime utilities for tensor operations and memory management.

This module provides conditional PyTorch utilities that gracefully handle
PyTorch unavailability with sensible fallbacks or clear error messages.
"""

from __future__ import annotations

import random
from importlib import import_module
from typing import Any, Protocol, TypeGuard

import numpy as np

from ..conditional import TORCH_AVAILABLE, torch

__all__ = [
    "cdist_fast",
    "manual_seed",
    "cuda_is_available",
    "cuda_mem_info",
    "cuda_memory_allocated",
    "cuda_max_memory_allocated",
    "cuda_memory_reserved",
    "cuda_max_memory_reserved",
    "cuda_memory_stats",
    "is_tensor",
    "distributed_barrier",
    "distributed_any",
    "distributed_all_gather_object",
    "distributed_all_gather_scalars",
    "capture_rng_state",
    "restore_rng_state",
    "require_torch",
    "create_summary_writer",
    "append_summary_scalars",
]


def cdist_fast(v1: Any, v2: Any, metric: str = "euclidean") -> Any:
    """Compute pairwise distances without relying on ``torch.cdist``.

    PyTorch's matrix-multiplication implementation can lose substantial
    precision for nearby points, while its direct implementation is often
    slower than broadcasting for the small point sets used throughout SPINE.

    Parameters
    ----------
    v1, v2 : torch.Tensor
        ``(N, D)`` and ``(M, D)`` tensors of coordinates.
    metric : str, default "euclidean"
        One of ``"euclidean"``, ``"cityblock"`` or ``"chebyshev"``.

    Returns
    -------
    torch.Tensor
        ``(N, M)`` pairwise distance matrix.
    """
    require_torch("pairwise tensor distance calculation")

    differences = v1[:, None, :] - v2[None, :, :]
    if metric == "euclidean":
        return torch.sqrt(torch.sum(differences**2, dim=2))
    if metric == "cityblock":
        return torch.sum(torch.abs(differences), dim=2)
    if metric == "chebyshev":
        return torch.amax(torch.abs(differences), dim=2)

    raise ValueError(f"Unsupported distance metric: `{metric}`.")


class _TensorLike(Protocol):
    """Tensor interface required by scalar-output conversion."""

    def dim(self) -> int:
        """Return the number of tensor dimensions."""
        ...  # pragma: no cover - typing protocol

    def numel(self) -> int:
        """Return the number of tensor elements."""
        ...  # pragma: no cover - typing protocol

    def detach(self) -> _TensorLike:
        """Return a tensor detached from its computation graph."""
        ...  # pragma: no cover - typing protocol

    def item(self) -> Any:
        """Return the contained Python scalar."""
        ...  # pragma: no cover - typing protocol


def _serialize_numpy_state(state):
    """Convert a NumPy RNG tuple to restricted-loader-safe primitives."""
    name, keys, position, has_gaussian, cached_gaussian = state
    return {
        "name": name,
        "keys": keys.tolist(),
        "position": int(position),
        "has_gaussian": int(has_gaussian),
        "cached_gaussian": float(cached_gaussian),
    }


def _deserialize_numpy_state(state):
    """Reconstruct a NumPy RNG tuple from serialized primitives."""
    return (
        state["name"],
        np.asarray(state["keys"], dtype=np.uint32),
        int(state["position"]),
        int(state["has_gaussian"]),
        float(state["cached_gaussian"]),
    )


def capture_rng_state():
    """Capture process-local Python, NumPy, Torch and CUDA RNG state.

    Returns
    -------
    dict
        State composed only of primitives and tensors accepted by PyTorch's
        restricted ``weights_only`` checkpoint loader.
    """
    state = {
        "python": random.getstate(),
        "numpy": _serialize_numpy_state(np.random.get_state()),
    }

    # Torch stores RNG state as restricted-loader-safe byte tensors.
    if TORCH_AVAILABLE:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng_state(state):
    """Restore process-local RNG state captured by :func:`capture_rng_state`.

    Parameters
    ----------
    state : mapping
        Serialized RNG state for the current process/rank.
    """
    random.setstate(tuple(state["python"]))
    np.random.set_state(_deserialize_numpy_state(state["numpy"]))

    # CUDA state is process-local, hence each distributed rank restores its own.
    if TORCH_AVAILABLE and "torch" in state:
        torch.set_rng_state(state["torch"].detach().cpu())
    if TORCH_AVAILABLE and "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"].detach().cpu())


def manual_seed(seed):
    """Set torch manual seeds if torch is available.

    Parameters
    ----------
    seed : int
        Random number generator seed

    Returns
    -------
    None
        This function does not return anything
    """
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def cuda_is_available():
    """Check if CUDA is available."""
    return TORCH_AVAILABLE and torch.cuda.is_available()


def cuda_mem_info():
    """Return free and total CUDA device memory in bytes, if available.

    Returns
    -------
    tuple[int, int]
        The ``(free, total)`` device-memory values reported by CUDA. Returns
        ``(0, 0)`` when PyTorch or CUDA is unavailable.
    """
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.cuda.mem_get_info()
    return (0, 0)


def cuda_memory_allocated():
    """Return current CUDA tensor memory in bytes, if available."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.cuda.memory_allocated()
    return 0


def cuda_max_memory_allocated():
    """Get max CUDA memory allocated if available."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    return 0


def cuda_memory_reserved():
    """Return current CUDA caching-allocator memory in bytes, if available."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.cuda.memory_reserved()
    return 0


def cuda_max_memory_reserved():
    """Return peak CUDA caching-allocator memory in bytes, if available."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.cuda.max_memory_reserved()
    return 0


def cuda_memory_stats():
    """Return CUDA allocator statistics, or an empty mapping if unavailable."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        return torch.cuda.memory_stats()
    return {}


def is_tensor(obj: Any) -> TypeGuard[_TensorLike]:
    """Check whether an object is a tensor and narrow its static type.

    Parameters
    ----------
    obj : object
        Candidate tensor object.

    Returns
    -------
    bool
        Whether PyTorch is available and the object is a tensor.
    """
    return TORCH_AVAILABLE and torch.is_tensor(obj)


def distributed_barrier():
    """Call distributed barrier if available."""
    if (
        TORCH_AVAILABLE
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        torch.distributed.barrier()


def distributed_any(value: bool, device: Any = None) -> bool:
    """Return whether any distributed rank reports a true control flag.

    Parameters
    ----------
    value : bool
        Process-local flag value.
    device : torch.device or str, optional
        Device on which to create the reduction scalar. NCCL process groups
        require this to be the rank-local CUDA device.

    Returns
    -------
    bool
        Logical OR of the flag across all ranks, or the local value outside a
        distributed process group.
    """
    if not (
        TORCH_AVAILABLE
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        return bool(value)

    # A one-element MAX reduction implements a collective logical OR.
    flag = torch.tensor(int(value), dtype=torch.uint8, device=device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
    return bool(flag.item())


def distributed_all_gather_scalars(values: list[float]) -> list[list[float]]:
    """Gather equal-length numeric rows without Python-object serialization.

    All ranks must call with the same number of scalars. NCCL uses the current
    rank-local CUDA device; CPU process groups use CPU tensors. No separate
    barrier is needed before the collective.

    Parameters
    ----------
    values : list[float]
        Local numeric row.

    Returns
    -------
    list[list[float]]
        Rows in global-rank order, or just the local row outside a process group.
    """
    if not (
        TORCH_AVAILABLE
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        return [values]

    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.distributed.get_backend() == "nccl"
        else torch.device("cpu")
    )
    local = torch.tensor(values, dtype=torch.float64, device=device)
    rows = [torch.empty_like(local) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(rows, local)
    return [row.tolist() for row in rows]


def distributed_all_gather_object(obj: Any) -> list[Any]:
    """Gather a Python object from every distributed rank.

    Parameters
    ----------
    obj : object
        Python object to gather from the local rank.

    Returns
    -------
    list[object]
        Gathered objects from all ranks. In non-distributed execution, this
        simply returns ``[obj]``.
    """
    if (
        TORCH_AVAILABLE
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        objects: list[Any] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(objects, obj)
        return objects

    return [obj]


def require_torch(operation="this operation"):
    """Raise an informative error when PyTorch is unavailable.

    Parameters
    ----------
    operation : str, default "this operation"
        User-facing description of the requested operation.
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            f"PyTorch is required for {operation}. "
            "Use the released SPINE container or install a compatible "
            "PyTorch ecosystem manually."
        )


def create_summary_writer(log_dir, **kwargs):
    """Create a TensorBoard summary writer.

    Parameters
    ----------
    log_dir : str
        Output directory for TensorBoard event files.
    **kwargs : Any
        Additional keyword arguments forwarded to
        ``torch.utils.tensorboard.SummaryWriter``.

    Returns
    -------
    object
        TensorBoard summary writer instance.
    """
    require_torch("TensorBoard logging")
    try:
        summary_writer_cls = import_module("torch.utils.tensorboard").SummaryWriter
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(
            "TensorBoard logging requested but torch.utils.tensorboard is "
            "unavailable. Install the `tensorboard` package."
        ) from exc

    return summary_writer_cls(log_dir=log_dir, **kwargs)


def append_summary_scalars(writer, scalars, iteration):
    """Enqueue all scalars for one iteration as a single TensorBoard event.

    Preserve PyTorch's scalar encoding and tag normalization, but avoid one
    bounded-queue insertion per metric. On slow filesystems, individual events
    can fill that queue and block the training loop for every scalar.

    Parameters
    ----------
    writer : torch.utils.tensorboard.SummaryWriter
        Open summary writer receiving the event.
    scalars : Mapping[str, float]
        Scalar tags and values for this iteration.
    iteration : int
        Global step associated with every scalar in the event.
    """
    summary_module = import_module("torch.utils.tensorboard.summary")
    summary = summary_module.Summary()
    for tag, value in scalars.items():
        summary.value.extend(summary_module.scalar(tag, value).value)
    if summary.value:
        writer.file_writer.add_summary(summary, iteration)
