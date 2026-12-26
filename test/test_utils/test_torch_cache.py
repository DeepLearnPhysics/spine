"""CUDA cache triggers work without hardware or distributed communication."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from spine.utils.stopwatch import StopwatchManager
from spine.utils.torch import cache
from spine.utils.torch.cache import CUDACachePolicy


@pytest.fixture
def cuda(monkeypatch):
    """Simulate a nonzero local device and count allocator calls."""
    device = Mock()
    device.current_device.return_value = 2
    device.get_device_properties.return_value.total_memory = 100
    monkeypatch.setattr(cache, "torch", SimpleNamespace(cuda=device))
    monkeypatch.setattr(cache.runtime, "cuda_is_available", lambda: True)
    monkeypatch.setattr(cache.runtime, "cuda_memory_reserved", device.memory_reserved)
    return device


@pytest.mark.parametrize("key", ["clear_step", "clear_epoch"])
@pytest.mark.parametrize("value", [0, -1, 2.5, True, "2"])
def test_period_validation(key, value):
    """Reject invalid periods even for CPU configurations."""
    with pytest.raises(ValueError, match=key):
        CUDACachePolicy.from_config({key: value}, 0)


@pytest.mark.parametrize("value", [-1, 0, 1, 1.1, True, "0.5", float("nan")])
def test_threshold_validation(value):
    """Only finite fractions inside the unit interval are meaningful."""
    with pytest.raises(ValueError, match="clear_threshold"):
        CUDACachePolicy.from_config({"clear_threshold": value}, 1)


def test_inactive(monkeypatch):
    """Missing keys, nulls and CPU execution do not touch the CUDA allocator."""
    assert CUDACachePolicy.from_config(None, 1) is None
    assert CUDACachePolicy.from_config({}, 1) is None
    assert CUDACachePolicy.from_config({"clear_step": None}, 1) is None
    assert CUDACachePolicy.from_config({"clear_step": 1}, 0) is None
    monkeypatch.setattr(cache.runtime, "cuda_is_available", lambda: False)
    assert CUDACachePolicy.from_config({"clear_step": 1}, 1) is None
    with pytest.raises(TypeError, match="mapping"):
        CUDACachePolicy.from_config(True, 0)
    with pytest.raises(TypeError, match="typo"):
        CUDACachePolicy.from_config({"typo": 1}, 0)


def test_combined_triggers(cuda):
    """Use a strict local threshold and clear only once on overlapping triggers."""
    watch = StopwatchManager()
    watch.initialize("cuda_cache")
    policy = CUDACachePolicy.from_config(
        dict(clear_step=3, clear_epoch=2, clear_threshold=0.5), 4
    )
    cuda.memory_reserved.return_value = 50
    assert not policy.before_step(watch, 0, 0.25, 4)
    cuda.get_device_properties.assert_called_once_with(2)
    cuda.memory_reserved.return_value = 51
    assert policy.before_step(watch, None)
    assert policy.before_step(watch, 24, 6.25, 4)
    assert cuda.empty_cache.call_count == 2
    cuda.memory_reserved.return_value = 0
    assert [i for i in range(10) if policy.before_step(watch, i, (i + 1) / 4, 4)] == [
        3,
        6,
        8,
        9,
    ]
    # A resumed pass can cross the boundary partway through a batch.
    assert policy.before_step(watch, 7, 2.3, 4)
    assert not policy.before_step(watch, 8, 2.55, 4)
    assert not policy.before_step(watch, 8)
