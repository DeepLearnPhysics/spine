"""Regression tests for batching TensorBoard scalars without losing metrics."""

import numpy as np
import pytest

from spine.logging.manager import LogManager


def test_tensorboard_batches_and_filters_scalars(monkeypatch):
    """One iteration should enqueue once, preserving the accepted scalar types."""
    from spine.utils.torch import runtime

    manager = LogManager.__new__(LogManager)
    manager.tb_logger = object()
    calls = []
    monkeypatch.setattr(
        runtime,
        "append_summary_scalars",
        lambda *args: calls.append(args),
    )
    manager.append_tensorboard(
        {
            "iter": 7,
            "loss": 1.25,
            "flag": True,
            "count": np.int64(3),
            "accuracy": np.float32(0.5),
            "text": "ignored",
            "array": np.array([1, 2]),
            "missing": None,
        },
        7,
    )
    assert calls == [
        (manager.tb_logger, {"loss": 1.25, "flag": 1, "count": 3.0, "accuracy": 0.5}, 7)
    ]
    manager.append_tensorboard({"iter": 8, "text": "ignored"}, 8)
    assert len(calls) == 1


def test_tensorboard_event_round_trip(tmp_path):
    """Readers must see the same tags/values/steps with 38x fewer events."""
    pytest.importorskip("torch")
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensorboard.backend.event_processing.event_file_loader import (
        RawEventFileLoader,
    )
    from tensorboard.compat.proto.event_pb2 import Event
    from torch.utils.tensorboard import SummaryWriter

    from spine.utils.torch import runtime

    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old = SummaryWriter(str(old_dir), max_queue=2)
    new = SummaryWriter(str(new_dir), max_queue=2)
    manager = LogManager.__new__(LogManager)
    manager.tb_logger = new
    steps = [0, 7, 100]
    try:
        for step in steps:
            scalars = {f"metric/{i}": float(i + step) / 7 for i in range(32)}
            scalars.update(
                {
                    "flag": True,
                    "numpy_int": np.int64(step),
                    "numpy_float": np.float32(0.125),
                    "tag with spaces?": 1.5,
                    "nan": float("nan"),
                    "infinity": float("inf"),
                }
            )
            assert len(scalars) == 38
            for key, value in scalars.items():
                old.add_scalar(key, float(value), step)
            manager.append_tensorboard({"iter": step, **scalars}, step)
        # Empty batches must not generate an event.
        runtime.append_summary_scalars(new, {}, 101)
    finally:
        old.close()
        new.close()

    readers = [EventAccumulator(str(path)).Reload() for path in (old_dir, new_dir)]
    assert readers[0].Tags()["scalars"] == readers[1].Tags()["scalars"]
    for tag in readers[0].Tags()["scalars"]:
        records = [reader.Scalars(tag) for reader in readers]
        assert [row.step for row in records[0]] == steps
        assert [row.step for row in records[1]] == steps
        np.testing.assert_equal(
            [row.value for row in records[0]], [row.value for row in records[1]]
        )

    for directory, count, width in ((old_dir, 114, 1), (new_dir, 3, 38)):
        path = next(directory.glob("events.out.tfevents.*"))
        events = [Event.FromString(raw) for raw in RawEventFileLoader(str(path)).Load()]
        summaries = [event for event in events if event.HasField("summary")]
        assert len(summaries) == count
        assert all(len(event.summary.value) == width for event in summaries)
