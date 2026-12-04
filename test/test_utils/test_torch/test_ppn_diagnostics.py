"""Exercise diagnostic output and OOM propagation without requiring a GPU."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def diag(monkeypatch):
    class OOM(RuntimeError):
        pass

    cuda = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        memory_stats=lambda device: {
            "inactive_split_bytes.all.current": 20,
            "num_alloc_retries": 3,
        },
        mem_get_info=lambda device: (100, 1000),
        memory_allocated=lambda device: 600,
        memory_reserved=lambda device: 900,
        max_memory_allocated=lambda device: 700,
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            distributed=SimpleNamespace(
                is_initialized=lambda: True, get_rank=lambda: 2
            ),
            OutOfMemoryError=OOM,
        ),
    )
    path = (
        Path(__file__).resolve().parents[3] / "src/spine/utils/torch/ppn_diagnostics.py"
    )
    spec = importlib.util.spec_from_file_location("diagnostic_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv("SPINE_PPN_DIAGNOSTICS", raising=False)
    return module


class Coordinates:
    device = SimpleNamespace(type="cuda")
    dtype = "torch.float32"

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def element_size(self):
        return 4


def test_context_matching_and_memory(diag, capsys):
    diag.begin_batch(
        {
            "index": [560, 10],
            "file_index": [0, 0],
            "file_entry_index": [560, 10],
            "data": SimpleNamespace(counts=[310287, 100]),
            "ppn_label": SimpleNamespace(counts=[2538, 2]),
        },
        1314,
        2.63,
        True,
    )
    with diag.matching(Coordinates(123), Coordinates(2538), 0):
        pass
    rows = [
        json.loads(line.removeprefix("PPN_DIAG "))
        for line in capsys.readouterr().out.splitlines()
    ]
    assert [r["phase"] for r in rows] == ["batch_start", "before_match", "after_match"]
    row = rows[1]
    assert row["entry"] == 560 and row["rank"] == 2 and row["iteration"] == 1314
    assert row["pairs"] == 123 * 2538 and row["data_counts"] == [310287, 100]
    assert row["allocated_bytes"] == 600 and row["free_bytes"] == 100


def test_oom_reraised_without_success_record(diag, capsys):
    error = diag.torch.OutOfMemoryError("synthetic failure")
    with pytest.raises(diag.torch.OutOfMemoryError) as caught:
        with diag.matching(Coordinates(10), Coordinates(3), None):
            raise error
    assert caught.value is error
    output = capsys.readouterr().out
    assert '"phase": "oom"' in output and '"phase": "after_match"' not in output


def test_disabled(diag, monkeypatch, capsys):
    monkeypatch.setenv("SPINE_PPN_DIAGNOSTICS", "0")
    diag.begin_batch({}, 1, 0.1, False)
    with diag.matching(None, None, None):
        pass
    assert capsys.readouterr().out == ""
