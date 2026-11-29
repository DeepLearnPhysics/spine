"""Tests for structured scalar logging utilities."""

from __future__ import annotations

import stat
from types import SimpleNamespace

import numpy as np
import pytest

import spine.logging.manager as log_manager_mod
from spine.logging import LogManager
from spine.logging.manager import get_first_entry
from spine.utils.stopwatch import StopwatchManager


class FakeTime:
    """Small stopwatch time payload."""

    wall = 2.0
    cpu = 1.0


class FakeWatch:
    """Stopwatch-like object."""

    time = FakeTime()
    time_sum = FakeTime()


class FakeWatchManager:
    """Minimal stopwatch manager."""

    def __init__(self) -> None:
        self.watches = {"iteration": FakeWatch(), "model": FakeWatch()}

    def items(self):
        return self.watches.items()

    def time(self, key: str) -> FakeTime:
        return self.watches[key].time


class FakeCSVLogger:
    """CSV writer stand-in."""

    def __init__(self, file_name, overwrite=False, buffer_size=1):
        self.file_name = file_name
        self.overwrite = overwrite
        self.buffer_size = buffer_size
        self.rows = []
        self.closed = False

    def append(self, row):
        self.rows.append(row)

    def close(self):
        self.closed = True


def test_log_manager_collects_and_writes_scalars(monkeypatch, tmp_path):
    """LogManager should collect memory, timing, scalar and tensor metrics."""
    writers: list[FakeCSVLogger] = []
    tb_scalars: list[tuple[str, float, int]] = []

    monkeypatch.setattr(
        log_manager_mod,
        "CSVLogger",
        lambda *args, **kwargs: writers.append(FakeCSVLogger(*args, **kwargs))
        or writers[-1],
    )
    monkeypatch.setattr(
        log_manager_mod.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(used=4.0e9, percent=50.0),
    )
    monkeypatch.setattr(log_manager_mod.runtime, "cuda_is_available", lambda: True)
    monkeypatch.setattr(
        log_manager_mod.runtime, "cuda_mem_info", lambda: (3.0e9, 8.0e9)
    )
    monkeypatch.setattr(log_manager_mod.runtime, "cuda_memory_allocated", lambda: 1.0e9)
    monkeypatch.setattr(
        log_manager_mod.runtime, "cuda_max_memory_allocated", lambda: 2.0e9
    )
    monkeypatch.setattr(log_manager_mod.runtime, "cuda_memory_reserved", lambda: 3.0e9)
    monkeypatch.setattr(
        log_manager_mod.runtime, "cuda_max_memory_reserved", lambda: 4.0e9
    )
    monkeypatch.setattr(
        log_manager_mod.runtime,
        "cuda_memory_stats",
        lambda: {
            "inactive_split_bytes.all.current": 0.5e9,
            "num_alloc_retries": 1,
            "num_ooms": 2,
        },
    )
    monkeypatch.setattr(
        log_manager_mod.runtime, "create_summary_writer", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        log_manager_mod.runtime, "is_tensor", lambda value: hasattr(value, "dim")
    )

    class ScalarTensor:
        def dim(self):
            return 0

        def item(self):
            return 3.5

    manager = LogManager(
        str(tmp_path / "log.csv"),
        overwrite=True,
        buffer_size=10,
        log_gpu_memory=True,
    )
    manager.tb_logger = SimpleNamespace(
        flush=lambda: tb_scalars.append(("flush", 0, 0)),
        close=lambda: tb_scalars.append(("close", 0, 0)),
    )
    monkeypatch.setattr(
        log_manager_mod.runtime,
        "append_summary_scalars",
        lambda writer, scalars, step: tb_scalars.extend(
            (key, value, step) for key, value in scalars.items()
        ),
    )
    row = manager.append(
        {
            "index": np.array([7, 8]),
            "loss": 1.25,
            "accuracy": 0.5,
            "tensor_metric": ScalarTensor(),
        },
        FakeWatchManager(),
        iteration=0,
        epoch=0.5,
    )

    assert writers[0].overwrite is True
    assert writers[0].buffer_size == 10
    assert writers[0].rows == [row]
    assert row["first_entry"] == 7
    assert row["cpu_mem"] == 4.0
    assert row["gpu_mem"] == 5.0
    assert row["gpu_mem_perc"] == 62.5
    assert row["gpu_mem_allocated"] == 1.0
    assert row["gpu_mem_allocated_peak"] == 2.0
    assert row["gpu_mem_reserved"] == 3.0
    assert row["gpu_mem_reserved_peak"] == 4.0
    assert row["gpu_mem_total"] == 8.0
    assert row["gpu_mem_inactive_split"] == 0.5
    assert row["gpu_alloc_retries"] == 1
    assert "gpu_mem_free" not in row
    assert "gpu_ooms" not in row
    assert row["iteration_time"] == 2.0
    assert row["tensor_metric"] == 3.5
    assert ("loss", 1.25, 0) in tb_scalars
    assert ("tensor_metric", 3.5, 0) in tb_scalars

    manager.append_tensorboard({"iter": 1, "flag": True}, iteration=1)
    assert ("flag", 1, 1) in tb_scalars
    manager.close()
    assert writers[0].closed is True


def test_log_manager_omits_gpu_metrics_without_cuda(monkeypatch):
    """CPU-only runs should not emit inapplicable GPU fields."""
    monkeypatch.setattr(log_manager_mod.runtime, "cuda_is_available", lambda: False)
    metrics = LogManager.get_memory_metrics()
    assert "cpu_mem" in metrics
    assert not any(key.startswith("gpu_") for key in metrics)


def test_log_manager_preserves_timer_columns_before_first_measurement(tmp_path):
    """Aggregated model-save columns should remain stable across first use."""
    watch = StopwatchManager()
    watch.initialize("iteration")
    model_watch = StopwatchManager()
    model_watch.initialize("save")
    watch.start("iteration")
    watch.stop("iteration")
    watch.update(model_watch, "model")
    manager = LogManager(str(tmp_path / "log.csv"))

    first = manager.append({"index": np.array([0])}, watch, iteration=0)
    assert np.isnan(first["model_save_time"])
    assert np.isnan(first["model_save_time_cpu"])
    assert np.isnan(first["model_save_time_sum"])
    assert np.isnan(first["model_save_time_sum_cpu"])

    watch.start("iteration")
    model_watch.start("save")
    watch.stop("iteration")
    model_watch.stop("save")
    watch.update(model_watch, "model")
    second = manager.append({"index": np.array([1])}, watch, iteration=1)
    manager.close()

    assert second["model_save_time"] >= 0.0
    lines = (tmp_path / "log.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert len(lines[0].split(",")) == len(lines[1].split(","))
    assert len(lines[0].split(",")) == len(lines[2].split(","))


def test_log_manager_tensorboard_paths(monkeypatch, tmp_path):
    """TensorBoard config should resolve default and relative directories."""
    tb_calls: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(log_manager_mod, "CSVLogger", FakeCSVLogger)
    monkeypatch.setattr(
        log_manager_mod.runtime,
        "create_summary_writer",
        lambda log_dir, **kwargs: tb_calls.append((log_dir, kwargs)) or object(),
    )

    LogManager(
        str(tmp_path / "log.csv"),
        tensorboard=True,
        tensorboard_dir=str(tmp_path / "tensorboard"),
    )
    assert tb_calls[-1] == (str(tmp_path / "tensorboard"), {})

    LogManager(
        "log.csv",
        tensorboard=True,
        tensorboard_dir="logs/tensorboard",
    )
    assert tb_calls[-1] == ("logs/tensorboard", {})

    LogManager(
        str(tmp_path / "log.csv"),
        tensorboard={"log_dir": "tb", "flush_secs": 5},
        tensorboard_dir=str(tmp_path / "tensorboard"),
    )
    assert tb_calls[-1] == (str(tmp_path / "tb"), {"flush_secs": 5})

    with pytest.raises(ValueError, match="directory"):
        LogManager(str(tmp_path / "log.csv"), tensorboard=True)


def test_log_manager_normalizes_tensorboard_tree(monkeypatch, tmp_path):
    """TensorBoard-owned event files should become collaboration-readable."""

    class Writer:
        def __init__(self, log_dir):
            self.log_dir = log_dir
            self.path = tmp_path / "tensorboard"
            self.path.mkdir()
            (self.path / "initial.event").write_text("initial", encoding="utf-8")

        def flush(self):
            pass

        def close(self):
            (self.path / "final.event").write_text("final", encoding="utf-8")

    monkeypatch.setattr(log_manager_mod, "CSVLogger", FakeCSVLogger)
    monkeypatch.setattr(
        log_manager_mod.runtime,
        "create_summary_writer",
        lambda log_dir, **_kwargs: Writer(log_dir),
    )

    directory = tmp_path / "tensorboard"
    manager = LogManager(
        str(tmp_path / "log.csv"),
        tensorboard=True,
        tensorboard_dir=str(directory),
    )
    assert stat.S_IMODE(directory.stat().st_mode) == 0o2775
    assert stat.S_IMODE((directory / "initial.event").stat().st_mode) == 0o664

    manager.close()
    assert stat.S_IMODE((directory / "final.event").stat().st_mode) == 0o664


def test_log_manager_stdout_summary(monkeypatch):
    """LogManager should emit the formatted progress table."""
    infos: list[str] = []
    barriers: list[None] = []
    monkeypatch.setattr(
        log_manager_mod.logger,
        "info",
        lambda msg, *args: infos.append(msg % args if args else msg),
    )
    monkeypatch.setattr(
        log_manager_mod.runtime, "distributed_barrier", lambda: barriers.append(None)
    )
    monkeypatch.setattr(
        log_manager_mod.runtime,
        "distributed_all_gather_object",
        lambda obj: [
            obj,
            (
                1,
                "  | 1    | 1.50 s (90.00 %)    | 1.00 GB (10.00 %)    | 1.000    | 0.250    |",
            ),
        ],
    )

    LogManager.log_stdout_summary(
        {
            "cpu_mem": 4.0,
            "cpu_mem_perc": 50.0,
            "gpu_mem": 2.0,
            "gpu_mem_perc": 25.0,
            "gpu_mem_allocated_peak": 1.5,
            "gpu_mem_total": 8.0,
            "model_time": 1.0,
        },
        {"loss": 1.25, "accuracy": 0.5},
        FakeWatchManager(),
        "2026-01-01 00:00:00",
        iteration=0,
        epoch=0.5,
        model_train=True,
        rank=0,
        distributed=True,
        main_process=True,
        log_ranks=True,
    )

    assert barriers == []
    assert any("Iter. 0" in msg for msg in infos)
    assert any("train" in msg for msg in infos)
    assert any("GPU peak allocated" in msg for msg in infos)
    assert any("1.50 GB (18.75 %)" in msg for msg in infos)
    assert any("| 0    |" in msg for msg in infos)
    assert any("| 1    |" in msg for msg in infos)


def test_log_manager_optional_branches(monkeypatch, tmp_path):
    """Optional branches should be explicit and stable."""
    monkeypatch.setattr(log_manager_mod, "CSVLogger", FakeCSVLogger)
    manager = LogManager(str(tmp_path / "log.csv"))

    manager.append_tensorboard({"loss": 1.0}, iteration=0)

    infos: list[str] = []
    monkeypatch.setattr(
        log_manager_mod.logger,
        "info",
        lambda msg, *args: infos.append(msg % args if args else msg),
    )

    watch = FakeWatchManager()
    watch.watches["iteration"].time.wall = 0.0
    LogManager.log_stdout_summary(
        {
            "cpu_mem": 4.0,
            "cpu_mem_perc": 50.0,
            "gpu_mem": 0.0,
            "gpu_mem_perc": 0.0,
        },
        {},
        watch,
        "2026-01-01 00:00:00",
        iteration=1,
        epoch=None,
        model_train=False,
        rank=None,
        distributed=False,
        main_process=True,
    )

    assert infos[-1] == ""


def test_log_manager_labels_bounded_validation_progress(monkeypatch):
    """Validation summaries should be distinct from inference output."""
    infos: list[str] = []
    monkeypatch.setattr(
        log_manager_mod.logger,
        "info",
        lambda msg, *args: infos.append(msg % args if args else msg),
    )

    LogManager.log_stdout_summary(
        {
            "cpu_mem": 4.0,
            "cpu_mem_perc": 50.0,
            "gpu_mem": 0.0,
            "gpu_mem_perc": 0.0,
            "model_time": 1.0,
        },
        {"loss": 1.25, "accuracy": 0.5},
        FakeWatchManager(),
        "2026-01-01 00:00:00",
        iteration=1,
        epoch=0.5,
        model_train=False,
        rank=None,
        distributed=False,
        main_process=True,
        mode="validation",
        total_iterations=4,
    )

    assert any("Val. 2/4" in msg for msg in infos)
    assert any("Time (validation)" in msg for msg in infos)
    assert LogManager.stdout_table_width() == 69
    assert LogManager.stdout_table_width(distributed=True) == 76


def test_log_manager_formats_checkpoint_lifecycle(monkeypatch):
    """Checkpoint presentation should be owned by the logging package."""
    infos: list[str] = []
    monkeypatch.setattr(
        log_manager_mod.logger,
        "info",
        lambda msg, *args: infos.append(msg % args if args else msg),
    )

    LogManager.log_checkpoint_start(12, 1.5, 4, reason="graceful completion")
    LogManager.log_validation_start()
    LogManager.log_validation_complete({"loss": 0.25, "accuracy": 0.9})
    LogManager.log_checkpoint_saving()
    LogManager.log_checkpoint_complete(
        "snapshot-12.ckpt",
        best_path="snapshot-best.ckpt",
    )
    LogManager.log_checkpoint_start(13, 1.6, None, distributed=True)

    output = "\n".join(infos)
    assert "CHECKPOINT\nReason:             graceful completion" in output
    assert "Training iteration: 12" in output
    assert "Validation batches: 4" in output
    assert "VALIDATION START" in output
    assert "VALIDATION COMPLETE\nMetrics:" in output
    assert "  accuracy: 0.9" in output
    assert "  loss    : 0.25" in output
    assert "Saving checkpoint..." in output
    assert "Checkpoint saved: snapshot-12.ckpt" in output
    assert "Best checkpoint updated: snapshot-best.ckpt" in output
    assert "Validation batches: disabled" in output
    assert "Reason:             scheduled" in output
    assert infos[0].startswith("\n")
    assert infos[2].startswith("\nVALIDATION COMPLETE")
    assert len(infos[0].splitlines()[1]) == 69
    assert infos[-1].startswith("\n")
    assert len(infos[-1].splitlines()[1]) == 76


@pytest.mark.parametrize(
    "status,expected",
    [
        (
            {
                "monitor": "loss",
                "mode": "min",
                "value": 0.5,
                "previous_best": None,
                "min_delta": 0.01,
                "improved": True,
                "bad_checks": 0,
                "patience": 3,
                "stopping": False,
            },
            ["initial best", "Previous best   : n/a", "Patience        : 0/3 (reset)"],
        ),
        (
            {
                "monitor": "loss",
                "mode": "min",
                "value": 0.4,
                "previous_best": 0.5,
                "min_delta": 0.01,
                "improved": True,
                "bad_checks": 0,
                "patience": 3,
                "stopping": False,
            },
            [
                "improved",
                "Change from best: -0.1",
                "Patience        : 0/3 (reset)",
            ],
        ),
        (
            {
                "monitor": "loss",
                "mode": "min",
                "value": 0.6,
                "previous_best": 0.5,
                "min_delta": 0.01,
                "improved": False,
                "bad_checks": 2,
                "patience": 3,
                "stopping": False,
            },
            [
                "no improvement",
                "Change from best: +0.1",
                "Patience        : 2/3 (1 check remaining)",
            ],
        ),
        (
            {
                "monitor": "score",
                "mode": "max",
                "value": 0.4,
                "previous_best": 0.5,
                "min_delta": 0.0,
                "improved": False,
                "bad_checks": 3,
                "patience": 3,
                "stopping": True,
            },
            ["stopping", "Patience        : 3/3 (exhausted)"],
        ),
        (
            {
                "monitor": "score",
                "mode": "max",
                "value": 0.4,
                "previous_best": 0.5,
                "min_delta": 0.0,
                "improved": False,
                "bad_checks": 1,
                "patience": 0,
                "stopping": True,
            },
            ["stopping", "none (stops on first non-improvement)"],
        ),
    ],
)
def test_log_manager_formats_early_stopping(monkeypatch, status, expected):
    """Early-stopping output should explain comparison and patience state."""
    infos: list[str] = []
    monkeypatch.setattr(
        log_manager_mod.logger,
        "info",
        lambda msg, *args: infos.append(msg % args if args else msg),
    )

    LogManager.log_early_stopping(status)

    output = "\n".join(infos)
    assert "EARLY STOPPING" in output
    for text in expected:
        assert text in output


def test_log_manager_stdout_summary_non_main_rank_only_contributes_row(monkeypatch):
    """Non-main distributed ranks should not print headers directly."""
    infos: list[str] = []
    monkeypatch.setattr(
        log_manager_mod.logger,
        "info",
        lambda msg, *args: infos.append(msg % args if args else msg),
    )
    monkeypatch.setattr(log_manager_mod.runtime, "distributed_barrier", lambda: None)
    monkeypatch.setattr(
        log_manager_mod.runtime,
        "distributed_all_gather_object",
        lambda obj: [obj],
    )

    LogManager.log_stdout_summary(
        {
            "cpu_mem": 4.0,
            "cpu_mem_perc": 50.0,
            "gpu_mem": 2.0,
            "gpu_mem_perc": 25.0,
            "gpu_mem_allocated_peak": 1.5,
            "gpu_mem_total": 8.0,
            "model_time": 1.0,
        },
        {"loss": 1.25, "accuracy": 0.5},
        FakeWatchManager(),
        "2026-01-01 00:00:00",
        iteration=0,
        epoch=0.5,
        model_train=True,
        rank=1,
        distributed=True,
        main_process=False,
    )

    assert infos == []
    assert get_first_entry([1, 2]) == 1
    assert get_first_entry((3, 4)) == 3
    assert get_first_entry(np.array([5, 6])) == 5
    assert get_first_entry(7) == 7


@pytest.mark.parametrize("main_process", [False, True])
@pytest.mark.parametrize("mode", [None, "validation"])
def test_compact_distributed_summary(monkeypatch, main_process, mode):
    """One numeric collective supplies a narrow rank-zero summary with ranges."""
    messages, calls = [], []
    monkeypatch.setattr(log_manager_mod.logger, "info", messages.append)

    def forbidden(*args):
        pytest.fail("Compact logging must not use barriers or object collectives")

    monkeypatch.setattr(log_manager_mod.runtime, "distributed_barrier", forbidden)
    monkeypatch.setattr(
        log_manager_mod.runtime, "distributed_all_gather_object", forbidden
    )

    def gather(values):
        calls.append(values)
        return [[1.0, 2.0, 0.4, 0.6], [3.0, 4.0, 0.8, 0.2]]

    monkeypatch.setattr(
        log_manager_mod.runtime, "distributed_all_gather_scalars", gather
    )
    LogManager.log_stdout_summary(
        {"gpu_mem_allocated_peak": 2.0},
        {"loss": 0.4, "accuracy": 0.6},
        FakeWatchManager(),
        "2026-11-24 14:32:10",
        iteration=0,
        epoch=0.5,
        model_train=mode is None,
        rank=0 if main_process else 1,
        distributed=True,
        main_process=main_process,
        mode=mode,
        total_iterations=2,
    )
    assert len(calls) == 1
    assert calls[0][1:] == [2.0, 0.4, 0.6]
    if not main_process:
        assert messages == []
        return
    assert len(messages) == 1
    assert ("Val 1/2" if mode else "Iter 0") in messages[0]
    assert "2 ranks" in messages[0]
    assert "time 1.00-3.00 s" in messages[0]
    assert "GPU peak 2.00-4.00 GB" in messages[0]
    assert "loss 0.6000" in messages[0]
    assert "acc 0.4000" in messages[0]


@pytest.mark.parametrize("times", [(0.058, 0.062), (1.0, 3.0)])
def test_compact_summary_fits_terminal(monkeypatch, times):
    """Normal progress uses two <=100-column lines, with subsecond times in ms."""
    messages = []
    monkeypatch.setattr(log_manager_mod.logger, "info", messages.append)
    monkeypatch.setattr(
        log_manager_mod.runtime,
        "distributed_all_gather_scalars",
        lambda values: [[times[0], 0.34, 0.0013, 1.0], [times[1], 0.34, 0.0013, 1.0]],
    )
    LogManager.log_stdout_summary(
        {"gpu_mem_allocated_peak": 0.34},
        {"loss": 0.0013, "accuracy": 1.0},
        FakeWatchManager(),
        "2026-11-24 15:38:07",
        999,
        125.0,
        model_train=True,
        rank=0,
        distributed=True,
        main_process=True,
    )
    lines = messages[0].splitlines()
    assert len(lines) == 2
    assert all(len(line) <= 100 for line in lines)
    assert lines[0] == "Iter 999 | epoch 125.000 | train | 2 ranks | 15:38:07"
    assert "2026-11-24" not in messages[0]
    assert ("58-62 ms" if times[1] < 1 else "1.00-3.00 s") in lines[1]
    assert lines[1].startswith("  loss 0.0013 | acc 1.0000 |")


def test_completed_iteration_timing_sidecar(tmp_path):
    """Timing rows retain step identity and flush on close, including the last."""
    import csv

    manager = LogManager(str(tmp_path / "train_log-0000000.csv"))
    path = tmp_path / "train_log-0000000.timing.csv"
    assert not path.exists()
    rows = [
        dict(
            iter=step,
            epoch=step / 2,
            iteration_total_time=26.0,
            processing_time=5.0,
            logging_time=20.0,
            other_time=1.0,
        )
        for step in (0, 1)
    ]
    for row in rows:
        manager.append_timing(row)
    manager.close()
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    assert [
        {key: float(value) for key, value in row.items()} for row in records
    ] == rows
    assert manager.timing_logger.file_handle is None
