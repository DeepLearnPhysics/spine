"""Tests for worker-side LArCV particle serialization."""

from multiprocessing.reduction import ForkingPickler

import numpy as np
import pytest

from spine.data import ObjectListData
from spine.data.larcv.particle import Particle
from spine.io import factories
from spine.io.transfer import _reduce_particles, _restore_particles
from spine.utils.conditional import TORCH_AVAILABLE


def _particles():
    """Construct an event with nonuniform child counts and precise positions."""
    return ObjectListData(
        [
            Particle(
                id=i, position=np.array([i, i / 3, -i]), children_id=np.arange(i % 4)
            )
            for i in range(128)
        ],
        Particle(),
        index_shifts={"particle": 500},
    )


def test_particle_round_trip():
    """Packing preserves values, defaults, precision and independent writes."""
    objects = _particles()
    for obj in objects:
        obj.set_precision(8)
    restore, args = _reduce_particles(objects)
    assert restore is _restore_particles
    result = restore(*args)
    assert result.index_shifts == objects.index_shifts
    assert result.default is objects.default
    assert len(result) == len(objects)
    for obj, ref in zip(result, objects):
        assert obj == ref
        assert obj.position.dtype == ref.position.dtype
        assert obj.children_id.dtype == ref.children_id.dtype
    result[0].position[:] = 4
    assert result[1] == objects[1]


def test_particle_fallback():
    """Leave short, mixed, shared and irregular collections to pickle."""
    objects = _particles()
    assert (
        _reduce_particles(ObjectListData([], Particle()))[0] is not _restore_particles
    )
    objects[1] = objects[0]
    assert _reduce_particles(objects)[0] is not _restore_particles
    objects[1] = None
    assert _reduce_particles(objects)[0] is not _restore_particles
    objects[1] = Particle()
    objects[1].set_precision(8)
    assert _reduce_particles(objects)[0] is not _restore_particles
    objects[1] = Particle()
    vars(objects[1])["position"] = np.zeros(2, dtype=np.float32)
    assert _reduce_particles(objects)[0] is not _restore_particles


class ParticleDataset:
    """Minimal picklable input for a real worker queue."""

    data_keys = ("particles",)
    overlay_methods = {}

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {"particles": _particles()}


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="A worker requires torch.")
def test_compact_worker(monkeypatch):
    """Exercise the queue and ensure the parent keeps its original reducers."""
    monkeypatch.setattr(factories, "dataset_factory", lambda *args: ParticleDataset())
    before = ForkingPickler._extra_reducers.get(ObjectListData)
    loader = factories.loader_factory(
        dataset="particles",
        dtype="float32",
        batch_size=1,
        collate_fn="all",
        compact_particles=True,
        num_workers=1,
        multiprocessing_context="spawn",
    )
    event = next(iter(loader))["particles"][0]
    assert type(event) is ObjectListData
    assert event == _particles()
    assert event.index_shifts == {"particle": 500}
    assert ForkingPickler._extra_reducers.get(ObjectListData) is before


def test_worker_registration(monkeypatch):
    """Register the queue reduction before invoking the caller's initializer."""
    calls = []
    monkeypatch.setattr(
        ForkingPickler, "register", lambda cls, fn: calls.append((cls, fn))
    )
    factories._initialize_loader_worker(2, None, calls.append, compact_particles=True)
    assert calls == [(ObjectListData, _reduce_particles), 2]
