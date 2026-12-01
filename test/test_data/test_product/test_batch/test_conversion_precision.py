"""Preserve batch partitions and index identity during feature conversion."""

import numpy as np
import pytest

from spine.data import EdgeIndexBatch, IndexBatch, TensorBatch
from spine.utils.conditional import TORCH_AVAILABLE, torch

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not available")


@pytest.mark.parametrize(
    "dtype,rows", [("float32", 2**24 + 1), ("float16", 2049), ("bfloat16", 257)]
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_feature_conversion_preserves_large_counts(dtype, rows, device):
    """Feature precision must not round event counts or move them onto CUDA."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    counts = np.array([rows, 0, 2], dtype=np.int64)
    # A zero-width feature matrix exercises large row counts without a huge allocation.
    batch = TensorBatch(np.empty((rows + 2, 0), dtype=np.float32), counts=counts)
    converted = batch.to_tensor(dtype=getattr(torch, dtype), device=device)
    assert converted.data.dtype == getattr(torch, dtype)
    assert converted.data.device.type == device
    assert converted.counts.dtype == torch.int64
    assert converted.counts.device.type == "cpu"
    np.testing.assert_array_equal(converted.counts.numpy(), counts)
    np.testing.assert_array_equal(converted.edges.numpy(), [0, rows, rows, rows + 2])
    # NumPy has no native bfloat16 storage for the feature payload.
    if dtype != "bfloat16":
        np.testing.assert_array_equal(converted.to_numpy().counts, counts)


@pytest.mark.parametrize("jagged", [False, True])
def test_index_conversion_preserves_integer_identity(jagged):
    """Model float dtype must not change large indexes, spans or list lengths."""
    values = np.arange(2**24 + 1, 2**24 + 2050, dtype=np.int64)
    data = [values] if jagged else values
    batch = IndexBatch(
        data,
        spans=[int(values[-1]) + 2],
        counts=[1] if jagged else [len(values)],
        single_counts=[len(values)] if jagged else None,
    )
    converted = batch.to_tensor(dtype=torch.float16)
    result = converted.data[0] if jagged else converted.data
    assert result.dtype == torch.int64
    np.testing.assert_array_equal(result.numpy(), values)
    for key in ("counts", "spans", "single_counts"):
        value = getattr(converted, key)
        assert value.dtype == torch.int64 and value.device.type == "cpu"
        np.testing.assert_array_equal(value.numpy(), getattr(batch, key))


def test_edge_conversion_preserves_large_node_ids():
    """Graph node IDs and spans must never pass through floating-point storage."""
    edges = np.array([[2**24 + 1], [2**24 + 2]], dtype=np.int64)
    batch = EdgeIndexBatch(edges, counts=[1], spans=[2**24 + 3], directed=True)
    converted = batch.to_tensor(dtype=torch.float32)
    assert converted.data.dtype == torch.int64
    np.testing.assert_array_equal(converted.data.numpy(), edges)
    for key in ("counts", "spans"):
        value = getattr(converted, key)
        assert value.dtype == torch.int64 and value.device.type == "cpu"
        np.testing.assert_array_equal(value.numpy(), getattr(batch, key))
