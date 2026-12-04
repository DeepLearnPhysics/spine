"""Temporary, rank-local ND-LAr PPN memory diagnostics (enabled on this branch).

No CUDA synchronization, cache eviction, or peak reset. Only small metadata is
copied to host memory; model tensors are never retained in the global context.
Set SPINE_PPN_DIAGNOSTICS=0 to disable for a control run.
"""

import json
import os
from contextlib import contextmanager

import torch

_CONTEXT = {}


def enabled():
    return os.environ.get("SPINE_PPN_DIAGNOSTICS", "1") != "0"


def _list(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def begin_batch(data, iteration, epoch, training):
    if not enabled() or "ppn_label" not in data:
        return
    _CONTEXT.clear()
    _CONTEXT.update(iteration=iteration, epoch=epoch, training=training)
    for key in ("index", "file_index", "file_entry_index"):
        if key in data:
            _CONTEXT[key] = _list(data[key])
    for key in ("data", "ppn_label"):
        if key in data:
            _CONTEXT[key + "_counts"] = _list(data[key].counts)
    emit("batch_start")


def emit(phase, device=None, **details):
    if not enabled():
        return
    row = dict(_CONTEXT, phase=phase, pid=os.getpid(), **details)
    # Best effort on the OOM path: diagnostics must not replace the real error.
    try:
        row["rank"] = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
        if torch.cuda.is_available() and (device is None or device.type == "cuda"):
            device = torch.cuda.current_device() if device is None else device
            stats = torch.cuda.memory_stats(device)
            free, total = torch.cuda.mem_get_info(device)
            row.update(
                device=str(device),
                free_bytes=free,
                total_bytes=total,
                allocated_bytes=torch.cuda.memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                inactive_split_bytes=stats.get("inactive_split_bytes.all.current", 0),
                allocation_retries=stats.get("num_alloc_retries", 0),
            )
        print("PPN_DIAG " + json.dumps(row, default=str), flush=True)
    except Exception as exc:
        print(f"PPN_DIAG logging_error phase={phase}: {exc}", flush=True)


@contextmanager
def matching(coords, targets, batch_index):
    if not enabled():
        yield
        return
    n, p = len(coords), len(targets)
    details = dict(
        batch_index=batch_index,
        coordinates=n,
        targets=p,
        pairs=n * p,
        coords_dtype=str(coords.dtype),
        target_dtype=str(targets.dtype),
        coords_element_bytes=coords.element_size(),
        target_element_bytes=targets.element_size(),
    )
    if batch_index is not None and "index" in _CONTEXT:
        details["entry"] = _CONTEXT["index"][batch_index]
    emit("before_match", coords.device, **details)
    try:
        yield
    except torch.OutOfMemoryError as exc:
        emit("oom", coords.device, **details, error=str(exc))
        raise
    else:
        emit("after_match", coords.device, **details)
