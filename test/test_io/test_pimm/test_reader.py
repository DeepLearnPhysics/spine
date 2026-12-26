"""Exercise the production PIMM API, selection and worker serialization."""

import json
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest

from spine.io.dataset import PIMMDataset
from spine.io.read import PIMMReader

from .conftest import FULL_SCHEMA


@pytest.fixture
def corpus(tmp_path, raw):
    """Write a two-task production campaign using the upstream fixture."""
    pytest.importorskip("pimm_data")
    from pimm_data.testing import make_production_sample

    root = make_production_sample(
        str(tmp_path / "corpus"), "pixel", n_events=2, n_tasks=2, merge=1
    )
    for path in Path(root).glob("supera_pixel/*/*/*.h5"):
        with h5py.File(path, "r+") as file:
            meta = raw["pimm"]["metadata"]
            file.attrs["pixel_geometry"] = json.dumps(meta["pixel_geometry"] * 2)
            file.attrs["hit_x_from"] = "nominal"
            file.attrs["hit_energy"] = "charge"
    return root


def test_reader_selection_pickle_and_labels(corpus):
    """Selection crosses tasks without changing event or particle identity."""
    reader = PIMMReader(data_root=corpus, entry_list=[3, 0, 2])
    assert reader.input_mode == "hits"
    assert reader.dataset._hits_on_sensor_only
    first = reader[0]
    assert first["file_index"] == 1
    assert first["file_entry_index"] == 1
    assert first["source_file_entry_index"] == 1
    assert first["pimm"]["identity"]["job_id"] == 1
    assert first["pimm"]["identity"]["job_event"] == 1
    assert (
        first["pimm"]["identity"]["event_id"]
        != reader[1]["pimm"]["identity"]["event_id"]
    )
    restored = pickle.loads(pickle.dumps(reader))
    np.testing.assert_array_equal(
        first["pimm"]["image"]["energy"], restored[0]["pimm"]["image"]["energy"]
    )
    reader.close()
    restored.close()


def test_reader_releases_all_shards(corpus):
    """Closing releases every modality and permits the next worker to reopen."""
    reader = PIMMReader(data_root=corpus)
    first = reader[0]
    dataset = reader.dataset
    handles = [
        source._h5data
        for source in (
            dataset.hits_reader,
            dataset.sensor_reader,
            dataset.label_reader,
            dataset.step_deposit_reader,
        )
    ]
    assert all(files.n_open for files in handles)
    reader.close()
    assert all(files.n_open == 0 for files in handles)
    assert reader[0]["pimm"]["identity"] == first["pimm"]["identity"]
    reader.close()


@pytest.mark.parametrize("mode", ["sensor", "hits"])
@pytest.mark.parametrize("on_sensor_only", [False, True])
def test_input_modes_delegate_to_pimm(corpus, mode, on_sensor_only):
    """SPINE preserves the image and labels selected by the upstream API."""
    reader = PIMMReader(
        data_root=corpus, input_mode=mode, on_sensor_only=on_sensor_only
    )
    expected = reader.dataset.get_data(0)["hits" if mode == "hits" else "sensor"]
    actual = reader[0]["pimm"]["image"]
    for key in (
        "coord",
        "energy",
        "plane_id",
        "segment_fragment",
        "segment_motif",
        "instance_particle",
    ):
        np.testing.assert_array_equal(actual[key], expected[key])
    reader.close()


def test_sensor_mode_keeps_unlabelled_sensor_cells(corpus):
    """Unknown truth must not silently remove observable sensor charge."""
    ds = PIMMDataset(
        data_root=corpus, input_mode="sensor", schema=FULL_SCHEMA, dtype="float32"
    )
    raw = ds.reader[0]["pimm"]["image"]
    event = ds[0]
    assert np.any(raw["segment_motif"] < 0)
    np.testing.assert_allclose(
        event["data"].features.sum(), raw["energy"].sum(), rtol=1e-6
    )
    np.testing.assert_array_equal(event["data"].coords, event["seg_label"].coords)
    assert np.isnan(event["particles"][0].energy_deposit)
    assert set(event) == set(ds.__getitems__([0])[0])
    ds.reader.close()


def test_tasks_volume_and_factories(corpus):
    """Task selection and volume filtering use the public PIMM arguments."""
    from spine.io.factories import dataset_factory, reader_factory

    task = next(Path(corpus).glob("jaxtpc_pixel/*/*")).name.removeprefix(
        "jaxtpc_pixel_"
    )
    cfg = dict(provider="pimm", data_root=corpus, tasks=task, volume=1)
    reader = reader_factory(cfg)
    assert len(reader) == 2
    assert reader[0]["pimm"]["image"]["planes"] == ["volume_1_Pixel"]
    reader.close()
    ds = dataset_factory(dict(cfg, schema=FULL_SCHEMA), dtype="float32")
    assert len(ds[0]["data"].features)
    ds.reader.close()
    with pytest.raises(ValueError, match="same voxel"):
        PIMMDataset(
            data_root=corpus,
            dtype="float32",
            schema={
                "data": dict(provider="tensor", voxel_size_mm=1),
                "seg_label": dict(provider="segmentation", voxel_size_mm=3),
            },
        )


def test_invalid_projection_and_mode():
    """Reject unsupported products and input choices before opening files."""
    with pytest.raises(ValueError, match="aligned"):
        PIMMReader(keys=["points"])
    with pytest.raises(ValueError, match="input_mode"):
        PIMMReader(input_mode="unknown")


def test_missing_dependency(monkeypatch):
    """Missing optional dependencies fail with an actionable message."""
    from spine.io.read import pimm

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(pimm, "import_module", missing)
    with pytest.raises(ImportError, match=r"spine\[pimm\]"):
        PIMMReader()


def test_missing_optional_metadata(corpus, monkeypatch, tmp_path):
    """Absent geometry and identities are never fabricated."""
    reader = PIMMReader(data_root=corpus)
    monkeypatch.setattr(reader.dataset.hits_reader, "event_id_of", lambda _: None)
    with h5py.File(reader.dataset.label_reader.h5_files[0], "r+") as file:
        for key in ("job_id", "job_event"):
            del file["entry_000000"].attrs[key]
    assert set(reader[0]["pimm"]["identity"]) == {"entry"}
    reader.close()
    path = tmp_path / "metadata.h5"
    with h5py.File(path, "w"):
        pass
    assert PIMMReader._read_metadata(str(path))["pixel_geometry"] is None


def test_hit_file_selection(corpus, tmp_path):
    """Select one task at a time without accidentally reading the full split."""
    hits = sorted(Path(corpus).glob("jaxtpc_pixel/*/*/hits/*.h5"))
    manifest = tmp_path / "sources.txt"
    manifest.write_text(str(hits[1]) + "\n")
    for selection in ({"file_list": str(manifest)}, {"file_keys": [str(hits[1])]}):
        reader = PIMMReader(data_root=corpus, **selection)
        assert list(map(Path, reader.file_paths)) == hits[1:]
        assert len(reader) == 2
        assert reader[0]["file_index"] == 0
        reader.close()

    with pytest.raises(ValueError, match="not both"):
        PIMMReader(data_root=corpus, tasks="wrong", file_list=str(manifest))
    with pytest.raises(ValueError, match="distinct"):
        PIMMReader(data_root=corpus, file_keys=[str(hits[0])] * 2)
    with pytest.raises(ValueError, match="pixel hits"):
        PIMMReader(data_root=corpus, file_keys=str(manifest))

    # A copied shard with the same task token is not the selected source.
    copy = tmp_path / hits[0].parent.parent.name / "hits" / hits[0].name
    copy.parent.mkdir(parents=True)
    copy.touch()
    with pytest.raises(ValueError, match="differ from"):
        PIMMReader(data_root=corpus, file_keys=[str(copy)])
