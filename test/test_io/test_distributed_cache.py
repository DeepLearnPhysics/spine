"""Distributed inference must publish complete, disjoint source shards."""

from copy import deepcopy

import numpy as np
import pytest
import yaml

from spine import main
from spine.io import IOManager
from spine.io.cache import CacheRepository
from spine.io.cache.partition import (
    IdleCacheRank,
    _entry_range,
    begin_cache_launch,
    partition_cache,
)
from spine.io.filter import HDF5EntryInspector
from spine.io.read import CacheReader
from spine.io.write import HDF5Writer
from spine.utils.conditional import TORCH_AVAILABLE


def write_sources(directory, counts):
    """Write identifiable values to variable-length V2 input files."""
    paths = []
    for index, count in enumerate(counts):
        path = str(directory / f"part{index}.h5")
        writer = HDF5Writer(file_name=path, keys=["x"], format_version=2)
        writer({"index": np.arange(count), "x": np.arange(count) + 100 * index}, {})
        writer.finalize()
        writer.close()
        paths.append(path)
    return paths


def run_worker(io, rank, product="x"):
    """Drive a CPU loader and the real cache transaction for one logical GPU."""
    manager = IOManager(
        **io, rank=rank, distributed=True, world_size=4, unwrap=True, iterations=-1
    )
    assert not manager.distributed
    assert manager.loader.batch_size == 3
    for iteration in range(manager.iterations):
        manager.prepare_iteration(iteration)
        batch = manager.unwrap(manager.load())
        batch[manager.writer.stage] = batch[product]
        manager.write(batch, {})
    manager.close()
    return manager.iterations


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="DataLoader requires PyTorch.")
def test_uneven_cache_ranks_and_downstream_stages(tmp_path):
    """Every accepted entry survives initial, mixed and cache-only publication."""
    paths = write_sources(tmp_path, [5, 7, 3, 1, 1, 2])
    source_list = tmp_path / "sources.txt"
    source_list.write_text("\n".join(reversed(paths)), encoding="utf-8")
    repo = str(tmp_path / "train.spine-cache")
    inspector = HDF5EntryInspector()
    records = [
        dict(
            inspector.fingerprint(path).to_dict(),
            num_entries=n,
            rejected_entries=reject,
        )
        for path, n, reject in zip(
            paths, [5, 7, 3, 1, 1, 2], [[1], [], [], [], [], [0, 1]]
        )
    ]
    manifest = tmp_path / "filter.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "format": "spine-entry-filter",
                "schema_version": 1,
                "input": {"name": "hdf5"},
                "inspector_version": inspector.version,
                "sources": records,
            }
        ),
        encoding="utf-8",
    )
    raw = {"provider": "hdf5", "file_list": str(source_list)}
    cache = {"provider": "cache", "path": repo, "stage": "first"}
    for stage, dataset in (
        ("first", {**raw, "entry_filter": str(manifest)}),
        (
            "mixed",
            {
                "provider": "mixed",
                "primary": raw,
                "cache": cache,
                "entry_filter": str(manifest),
            },
        ),
        ("last", cache),
    ):
        io = {
            "loader": {"dataset": dataset, "batch_size": 12, "collate_fn": "all"},
            "writer": {"provider": "cache", "stage": stage, "keys": [stage]},
        }
        if stage == "first":
            io["writer"]["path"] = repo
        if stage == "last":
            io["writer"] = {
                "provider": "cache",
                "config": {"stage": stage, "keys": [stage]},
            }
        with begin_cache_launch(io, 4):
            original = deepcopy(io)
            for rank in [1, 2, 3, 0]:
                iterations = run_worker(io, rank, "first" if stage == "last" else "x")
                assert iterations == 2
                assert stage not in CacheRepository(repo).load().stages
            assert io == original
        state = CacheRepository(repo).load().stages[stage]
        assert state.complete and state.expected_sources == 5
        assert len(state.shards) == 5
        reader = CacheReader(path=repo, stage=stage)
        events = reader.get_many(range(len(reader)))
        assert [int(event[stage]) for event in events] == [
            0,
            2,
            3,
            4,
            100,
            101,
            102,
            103,
            104,
            105,
            106,
            200,
            201,
            202,
            300,
            400,
        ]
        assert [event["source_file_entry_index"] for event in events[:4]] == [
            0,
            2,
            3,
            4,
        ]
        reader.close()


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="DataLoader requires PyTorch.")
@pytest.mark.parametrize("entries", [8, 2])
def test_cache_launcher_single_source_and_idle_ranks(tmp_path, monkeypatch, entries):
    """Share a single source across as many ranks as there are entries."""
    repo = str(tmp_path / "cache")
    paths = write_sources(tmp_path, [entries])
    cfg = {
        "base": {
            "world_size": 4,
            "iterations": -1,
            "unwrap": True,
            "split_output": True,
            "log_dir": str(tmp_path / "logs"),
        },
        "io": {
            "loader": {
                "dataset": {"provider": "hdf5", "file_keys": paths},
                "minibatch_size": 3,
                "collate_fn": "all",
            },
            "writer": {
                "provider": "cache",
                "path": repo,
                "stage": "first",
                "keys": ["x"],
            },
        },
    }
    devices = []
    cfg["geo"] = {"detector": "sbnd"}
    monkeypatch.setattr(main.GeoManager, "initialize_or_get", lambda **kwargs: None)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(main, "process_world", lambda base: (True, 4, None))
    monkeypatch.setattr(main, "set_process_device", devices.append)

    def spawn(worker, args, nprocs):
        """Exercise the actual worker entry point without requiring CUDA."""
        for rank in reversed(range(nprocs)):
            worker(rank, *args)

    monkeypatch.setattr(main.torch.multiprocessing, "spawn", spawn)
    monkeypatch.setattr("spine.driver.set_visible_devices", lambda **kwargs: 4)
    monkeypatch.setattr(
        "spine.driver.LogManager.get_memory_metrics",
        staticmethod(lambda gpu: {"gpu_mem_allocated_peak": 0.0, "gpu_mem_total": 1.0}),
    )
    with pytest.raises(ValueError, match="complete pass"):
        main.run(dict(cfg, base={"iterations": 2, "world_size": 4}))
    assert not (tmp_path / "cache").exists()
    main.run(cfg)
    assert len(list((tmp_path / "logs").glob("spine_proc*_log.csv"))) == min(4, entries)
    assert devices == [3, 2, 1, 0]
    assert "parallel" not in cfg["io"]["writer"]
    reader = CacheReader(path=repo, stage="first")
    assert [int(event["x"]) for event in reader.get_many(range(len(reader)))] == list(
        range(entries)
    )
    reader.close()


def test_scheduler_cache_preserves_publication_and_count(tmp_path):
    """Each scheduler task partitions only its own files under the common fence."""
    paths = write_sources(tmp_path, [1, 1])
    io = {
        "reader": {"provider": "hdf5", "file_keys": str(tmp_path / "*.h5")},
        "writer": {
            "provider": "cache",
            "parallel": True,
            "path": str(tmp_path / "cache"),
            "stage": "first",
            "expected_sources": 10,
            "publication_id": "existing",
        },
    }
    original = deepcopy(io)
    with pytest.raises(ValueError, match="publication_id"):
        with begin_cache_launch(dict(io, writer=dict(io["writer"], parallel=False)), 4):
            pytest.fail("Invalid publication was accepted.")
    with begin_cache_launch(io, 4):
        assert io["_cache_plan"]["generation"] is None
    assert io["writer"] == original["writer"]
    assert io["reader"]["file_keys"] == paths
    with pytest.raises(IdleCacheRank):
        partition_cache(deepcopy(io["reader"]), io["writer"], 3, 4, direct=True)
    partition_cache(io["reader"], io["writer"], 1, 4, direct=True)
    assert io["reader"]["file_keys"] == paths[1:]
    assert io["writer"] == original["writer"]


@pytest.mark.parametrize(
    "loader",
    [
        {"drop_last": True},
        {"shuffle": True},
        {"sampler": "sequential"},
        {"entry_list": [1]},
    ],
)
def test_cache_rejects_unsafe_sampling(loader):
    """Do not truncate, pad or reorder rank-local entries."""
    with pytest.raises(ValueError, match="ordered loader"):
        IOManager(
            loader=loader,
            rank=0,
            world_size=4,
            distributed=True,
            iterations=-1,
            writer={"provider": "cache"},
        )


def test_cache_invalid_publications(tmp_path, monkeypatch):
    """Fail before opening transactions for unsupported configurations."""
    writer = {"provider": "cache"}
    with pytest.raises(ValueError, match="path and stage"):
        with begin_cache_launch({"writer": writer}, 4):
            pytest.fail("Missing stage was accepted.")
    with pytest.raises(ValueError, match="valid rank"):
        IOManager(reader={}, writer=writer, distributed=True, world_size=4)
    with pytest.raises(ValueError, match="complete pass"):
        IOManager(
            reader={},
            writer=writer,
            distributed=True,
            world_size=4,
            rank=0,
            iterations=1,
        )
    with pytest.raises(ValueError, match="parallel"):
        partition_cache({}, writer, 0, 4)
    writer["parallel"] = True
    with pytest.raises(ValueError, match="whole sources"):
        partition_cache({"entry_list": [0]}, writer, 0, 4)
    repo = str(tmp_path / "cache")
    CacheRepository(repo, create=True)
    with pytest.raises(ValueError, match="contains no stages"):
        partition_cache(
            {"provider": "cache", "path": repo, "source_ids": ["bad"]}, writer, 0, 4
        )
    paths = write_sources(tmp_path, [1, 1])
    with pytest.raises(ValueError, match="unique"):
        partition_cache({"provider": "hdf5", "file_keys": paths * 2}, writer, 0, 4)
    with pytest.raises(ValueError, match="expected_sources"):
        partition_cache(
            {"provider": "hdf5", "file_keys": paths},
            dict(writer, expected_sources=1),
            0,
            4,
        )
    monkeypatch.setattr(main, "TORCH_AVAILABLE", True)
    with pytest.raises(ValueError, match="inference mode"):
        main.run_single(0, {"base": {}, "io": {"writer": writer}, "train": {}}, True, 4)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="DataLoader requires PyTorch.")
def test_incomplete_launch_and_scheduler_retry(tmp_path, monkeypatch):
    """Retry a missing worker without resetting other tasks' contributions."""
    paths = write_sources(tmp_path, [5, 7, 3])
    path = str(tmp_path / "cache")
    io = {
        "loader": {
            "dataset": {"provider": "hdf5", "file_keys": paths},
            "minibatch_size": 3,
            "collate_fn": "all",
        },
        "writer": {
            "provider": "cache",
            "path": path,
            "stage": "first",
            "keys": ["first"],
        },
    }
    repository = CacheRepository(path, create=True)
    repository.begin_publication("first", "shared")
    monkeypatch.setenv("SPINE_CACHE_PUBLICATION_ID", "shared")
    io["writer"].update(parallel=True, expected_sources=3)
    other = deepcopy(io)
    io["loader"]["dataset"]["file_keys"] = paths[:2]
    other["loader"]["dataset"]["file_keys"] = paths[2:]

    with pytest.raises(RuntimeError, match="rank 1 did not finish"):
        with begin_cache_launch(io, 4):
            run_worker(io, 0)
            failed = IOManager(
                **io, rank=1, distributed=True, world_size=4, unwrap=True, iterations=-1
            )
            failed.close(finalize=False)
    assert not list(repository.pending_dir.iterdir())
    assert not repository.load().stages

    # Publish another scheduler task before retrying the entire failed task.
    with begin_cache_launch(other, 4):
        for rank in range(3):
            run_worker(other, rank)
    with pytest.raises(RuntimeError, match="parallel contributions"):
        CacheReader(path=path, stage="first")
    for _ in range(2):
        with begin_cache_launch(io, 4):
            for rank in range(4):
                run_worker(io, rank)
    assert [s.num_entries for s in repository.load().sources] == [5, 7, 3]
    assert repository.load().stages["first"].complete


def test_entry_windows():
    """Cover every eligible entry once with at most one entry of imbalance."""

    for counts in ([8], [5, 7, 3, 1, 1], [1000] * 5, [3] * 4, [1, 1]):
        entries = [(i, j) for i, count in enumerate(counts) for j in range(count)]
        for world in range(1, 9):
            selected = []
            lengths = []
            for rank in range(world):
                if rank >= len(entries):
                    with pytest.raises(IdleCacheRank):
                        _entry_range(counts, rank, world)
                    lengths.append(0)
                    continue
                first, stop, skip, length = _entry_range(counts, rank, world)
                window = [pair for pair in entries if first <= pair[0] < stop]
                chunk = window[skip : skip + length]
                assert (chunk[0][0], chunk[-1][0]) == (first, stop - 1)
                selected.extend(chunk)
                lengths.append(length)
            assert selected == entries
            assert max(lengths) - min(lengths) <= 1


def test_aligned_launch_does_not_consolidate(tmp_path):
    """Aligning on file boundaries needs no coordinator or fragment copies."""
    paths = write_sources(tmp_path, [3] * 4)
    io = {
        "reader": {"provider": "hdf5", "file_keys": paths},
        "writer": {
            "provider": "cache",
            "path": str(tmp_path / "repo"),
            "stage": "x",
            "keys": ["x"],
        },
    }
    with pytest.raises(RuntimeError, match="did not finish publication"):
        with begin_cache_launch(deepcopy(io), 4):
            pass
    with begin_cache_launch(io, 4):
        assert io["_cache_plan"]["generation"] is None
        for rank in range(4):
            manager = IOManager(
                **io, rank=rank, distributed=True, world_size=4, iterations=-1
            )
            assert manager.reader.file_paths == paths[rank : rank + 1]
            for i in range(3):
                manager.write(manager.load(i), {})
            manager.close()
    assert CacheRepository(io["writer"]["path"]).load().stages["x"].complete


@pytest.mark.parametrize(
    "error", ["upstream generations", "Unexpected source", "fragment counts"]
)
def test_failed_consolidation_preserves_previous_stage(tmp_path, error):
    """A bad replacement must leave the entire old generation readable."""
    paths = write_sources(tmp_path, [6])
    path = str(tmp_path / "repo")
    io = {
        "reader": {"provider": "hdf5", "file_keys": paths},
        "writer": {
            "provider": "cache",
            "path": path,
            "stage": "x",
            "keys": ["x"],
            "overwrite_stage": True,
        },
    }

    def publish(failure=None):
        """Inject a worker-side discrepancy in the second attempt."""
        attempt = deepcopy(io)
        with begin_cache_launch(attempt, 2):
            for rank in range(2):
                manager = IOManager(
                    **attempt, rank=rank, world_size=2, distributed=True, iterations=-1
                )
                if rank and failure == "upstream generations":
                    manager.writer.transaction.dependencies["prior"] = "obsolete"
                for i in range(manager.iterations):
                    if rank and i == 1 and failure == "fragment counts":
                        continue
                    data = manager.load(i)
                    if rank and failure == "Unexpected source":
                        data["source_file_name"] = "other.h5"
                    manager.write(data, {})
                manager.close()

    publish()
    repository = CacheRepository(path)
    original = repository.load().stages["x"]
    with pytest.raises((ValueError, RuntimeError), match=error):
        publish(error)
    assert repository.load().stages["x"] == original
    assert not list(repository.pending_dir.iterdir())
