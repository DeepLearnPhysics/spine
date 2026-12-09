"""Tests for the HDF5 reader."""

import multiprocessing
import pickle

import h5py
import numpy as np
import pytest
import yaml
from yaml.parser import ParserError

import spine.data
from spine.constants import NuInteractionScheme
from spine.data import Neutrino, ObjectList, RecoParticle, RunInfo
from spine.data.larcv.meta import ImageMeta2D, ImageMeta3D
from spine.io.cache.backend.hdf5.reader import HDF5ShardReader
from spine.io.cache.backend.hdf5.writer import HDF5ShardWriter
from spine.io.filter import eligible_cache_entries_from_manifest
from spine.io.filter.larcv import LArCVEntryInspector
from spine.io.read import HDF5Reader
from spine.io.read.hdf5.common import (
    decode_string_attribute,
    require_dataset,
    require_group,
)
from spine.io.read.hdf5.product import _ProductHandles
from spine.io.write import HDF5Writer


def _read_hdf5_entry(path, queue):
    """Read one HDF5 entry in a child process and report a stable subset."""
    reader = HDF5Reader(path, build_classes=False)
    entry = reader.get(0)
    queue.put((entry["index"], entry["file_entry_index"]))
    reader.close()


def _write_cache_shard(path, cfg=None):
    """Write one valid cache-shard V2 cache for reader-focused tests."""
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "dummy_data": [np.asarray([[1.0, 2.0]])],
        },
        cfg=cfg,
    )
    writer.finalize_stage("deghosting")
    writer.close()


def _write_source_manifest(path, source, num_entries, rejected):
    """Write a minimal valid LArCV manifest for one source file."""
    source = source.resolve()
    stat_result = source.stat()
    manifest = {
        "format": "spine-entry-filter",
        "schema_version": 1,
        "input": {"name": "larcv"},
        "inspector_version": LArCVEntryInspector.version,
        "sources": [
            {
                "path": str(source),
                "size": stat_result.st_size,
                "mtime_ns": stat_result.st_mtime_ns,
                "num_entries": num_entries,
                "rejected_entries": list(rejected),
            }
        ],
    }
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")


def _remove_object_field(path, format_version, key, field):
    """Rewrite one object table without a selected fixed-width field."""
    with h5py.File(path, "a") as out_file:
        if format_version == 1:
            parent = out_file
            dataset_name = key
            event_rows = out_file["events"][:]
        else:
            parent = out_file["products"][key]
            dataset_name = "fixed"
            event_rows = None

        dataset = parent[dataset_name]
        names = tuple(name for name in dataset.dtype.names or () if name != field)
        dtype = np.dtype([(name, dataset.dtype.fields[name][0]) for name in names])
        values = np.empty(dataset.shape, dtype=dtype)
        for name in names:
            values[name] = dataset[name]
        attrs = dict(dataset.attrs)

        del parent[dataset_name]
        replacement = parent.create_dataset(dataset_name, data=values)
        for name, value in attrs.items():
            replacement.attrs[name] = value

        if event_rows is not None:
            event_rows[key][0] = replacement.regionref[0 : len(replacement)]
            out_file["events"][...] = event_rows


@pytest.mark.parametrize("format_version", [1, 2])
def test_hdf5_reader_applies_missing_object_defaults(tmp_path, format_version):
    """Object defaults should fill absent fields in both HDF5 layouts."""
    path = tmp_path / f"missing_scheme_v{format_version}.h5"
    neutrino = Neutrino(
        id=0,
        interaction_scheme=int(NuInteractionScheme.GENIE),
        interaction_mode=1,
    )
    data = {
        "index": np.asarray([0]),
        "neutrinos": [ObjectList([neutrino], Neutrino())],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=format_version) as writer:
        writer(data, cfg={})
    _remove_object_field(path, format_version, "neutrinos", "interaction_scheme")

    defaults = {"Neutrino": {"interaction_scheme": "larsoft"}}
    reader = HDF5Reader(str(path), object_defaults=defaults)
    loaded = reader.get(0)["neutrinos"][0]
    assert loaded.interaction_scheme == int(NuInteractionScheme.LARSOFT)
    reader.close()

    raw_reader = HDF5Reader(str(path), build_classes=False, object_defaults=defaults)
    raw = raw_reader.get(0)["neutrinos"][0]
    assert raw["interaction_scheme"] == int(NuInteractionScheme.LARSOFT)
    raw_reader.close()

    columnar = HDF5Reader(str(path), columnar=True, object_defaults=defaults)
    columnar.configure_columnar({"neutrinos": (("id", "interaction_scheme"), True)})
    values = columnar.get_columnar(0)["neutrinos"]
    assert values["interaction_scheme"].tolist() == [int(NuInteractionScheme.LARSOFT)]
    columnar.close()


def test_hdf5_reader_object_defaults_preserve_stored_values(tmp_path):
    """Object defaults must not replace fields present in the stored schema."""
    path = tmp_path / "stored_scheme.h5"
    neutrino = Neutrino(interaction_scheme=int(NuInteractionScheme.GENIE))
    data = {
        "index": np.asarray([0]),
        "neutrinos": [ObjectList([neutrino], Neutrino())],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=2) as writer:
        writer(data, cfg={})

    reader = HDF5Reader(
        str(path),
        object_defaults={"Neutrino": {"interaction_scheme": "larsoft"}},
    )
    loaded = reader.get(0)["neutrinos"][0]
    assert loaded.interaction_scheme == int(NuInteractionScheme.GENIE)
    reader.close()


def test_hdf5_reader_validates_object_defaults():
    """Object-default configuration should reject invalid targets and values."""
    normalize = HDF5Reader._normalize_object_defaults
    with pytest.raises(TypeError, match="must be a mapping"):
        normalize([])
    with pytest.raises(TypeError, match="class names must be strings"):
        normalize({1: {}})
    with pytest.raises(ValueError, match="Unknown SPINE object class"):
        normalize({"MissingClass": {"id": 1}})
    with pytest.raises(TypeError, match="Defaults for `Neutrino` must be a mapping"):
        normalize({"Neutrino": []})
    with pytest.raises(ValueError, match="Unknown SPINE object class"):
        normalize({"pdg_name": {}})
    with pytest.raises(TypeError, match="attributes.*must be strings"):
        normalize({"Neutrino": {1: 0}})
    with pytest.raises(ValueError, match="Unknown `Neutrino` object field"):
        normalize({"Neutrino": {"missing": 1}})
    with pytest.raises(ValueError, match="Unknown `Neutrino` object field"):
        normalize({"Neutrino": {"interaction_mode_enum": 1}})
    with pytest.raises(TypeError, match="must be scalar"):
        normalize({"Neutrino": {"interaction_scheme": [0]}})
    with pytest.raises(TypeError, match="must be fixed-width"):
        normalize({"Neutrino": {"creation_process": "unknown"}})
    with pytest.raises(ValueError, match="enum value"):
        normalize({"Neutrino": {"interaction_scheme": "missing"}})


def test_cache_manifest_projection_validates_manifest_and_provenance(tmp_path):
    """Cache projection should reject every unsafe provenance ambiguity."""
    source = tmp_path / "source.root"
    source.write_bytes(b"source")
    manifest_path = tmp_path / "accepted.yaml"
    _write_source_manifest(manifest_path, source, 2, rejected=[])
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    source_stat = source.stat()
    provenance = {
        "source_file_name": source.name,
        "source_file_size": source_stat.st_size,
        "source_file_mtime_ns": source_stat.st_mtime_ns,
        "source_file_entry_index": 0,
    }

    cases = (
        ("backend", ValueError, "requires a LArCV manifest"),
        ("version", ValueError, "inspector version"),
        ("source_record", TypeError, "source must be a mapping"),
        ("missing_provenance", KeyError, "complete provenance"),
        ("source_name", TypeError, "must be a string"),
        ("missing_source", KeyError, "missing from"),
        ("ambiguous_source", ValueError, "multiple manifest records"),
        ("source_entry", ValueError, "Invalid source entry"),
        ("fingerprint", TypeError, "must be an integer"),
        ("entry_count", ValueError, "Invalid entry count"),
        ("rejected_entries", ValueError, "Invalid rejected entry list"),
        ("duplicate_rejections", ValueError, "Duplicate rejected entries"),
    )
    for case, error, match in cases:
        test_manifest = yaml.safe_load(yaml.safe_dump(manifest))
        test_provenance = dict(provenance)
        if case == "backend":
            test_manifest["input"]["name"] = "hdf5"
        elif case == "version":
            test_manifest["inspector_version"] += 1
        elif case == "source_record":
            test_manifest["sources"] = [None]
        elif case == "missing_provenance":
            test_provenance.pop("source_file_entry_index")
        elif case == "source_name":
            test_provenance["source_file_name"] = 3
        elif case == "missing_source":
            test_provenance["source_file_name"] = "other.root"
        elif case == "ambiguous_source":
            test_manifest["sources"].append(dict(test_manifest["sources"][0]))
        elif case == "source_entry":
            test_provenance["source_file_entry_index"] = 2
        elif case == "fingerprint":
            test_provenance["source_file_size"] = "six"
        elif case == "entry_count":
            test_manifest["sources"][0]["num_entries"] = -1
        elif case == "rejected_entries":
            test_manifest["sources"][0]["rejected_entries"] = [2]
        else:
            test_manifest["sources"][0]["rejected_entries"] = [1, 1]

        manifest_path.write_text(
            yaml.safe_dump(test_manifest),
            encoding="utf-8",
        )
        with pytest.raises(error, match=match):
            eligible_cache_entries_from_manifest(manifest_path, [test_provenance])


def test_cache_manifest_projection_accepts_remote_fingerprints(tmp_path):
    """Unknown remote fingerprints should match without positional guesses."""
    manifest_path = tmp_path / "accepted.yaml"
    manifest = {
        "format": "spine-entry-filter",
        "schema_version": 1,
        "input": {"name": "larcv"},
        "inspector_version": LArCVEntryInspector.version,
        "sources": [
            {
                "path": "root://host/source.root",
                "size": None,
                "mtime_ns": None,
                "num_entries": 1,
                "rejected_entries": [],
            }
        ],
    }
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    provenance = {
        "source_file_name": "source.root",
        "source_file_size": -1,
        "source_file_mtime_ns": -1,
        "source_file_entry_index": 0,
    }

    assert eligible_cache_entries_from_manifest(manifest_path, [provenance]) == [0]


@pytest.mark.parametrize("format_version", [1, 2])
def test_hdf5_reader_applies_larcv_manifest_through_provenance(
    tmp_path, format_version
):
    """Flat caches should translate raw manifest entries in either layout."""
    source = tmp_path / "source.root"
    source.write_bytes(b"source")
    source_stat = source.stat()
    cache = tmp_path / f"cache-v{format_version}.h5"
    writer = HDF5Writer(cache, overwrite=True, format_version=format_version)
    writer(
        {
            "index": np.arange(3),
            "source_file_name": np.asarray([source.name] * 3),
            "source_file_size": np.asarray([source_stat.st_size] * 3),
            "source_file_mtime_ns": np.asarray([source_stat.st_mtime_ns] * 3),
            "source_file_entry_index": np.asarray([0, 1, 2]),
            "value": np.asarray([10, 11, 12]),
        },
        cfg={},
    )
    writer.finalize()
    writer.close()

    manifest = tmp_path / "accepted.yaml"
    _write_source_manifest(manifest, source, 3, rejected=[1])
    reader = HDF5Reader(
        str(cache),
        build_classes=False,
        keys=("value",),
        entry_filter=str(manifest),
    )

    np.testing.assert_array_equal(reader.entry_index, [0, 2])
    assert reader.get(1)["value"] == 12
    reader.close()


def test_hdf5_reader_source_manifest_composes_with_selection(tmp_path):
    """Ordinary selectors should act on the manifest's survivor population."""
    source = tmp_path / "source.root"
    source.write_bytes(b"source")
    source_stat = source.stat()
    cache = tmp_path / "cache.h5"
    writer = HDF5Writer(cache, overwrite=True, format_version=2)
    writer(
        {
            "index": np.arange(4),
            "source_file_name": np.asarray([source.name] * 4),
            "source_file_size": np.asarray([source_stat.st_size] * 4),
            "source_file_mtime_ns": np.asarray([source_stat.st_mtime_ns] * 4),
            "source_file_entry_index": np.arange(4),
            "value": np.arange(4),
        },
        cfg={},
    )
    writer.finalize()
    writer.close()

    manifest = tmp_path / "accepted.yaml"
    _write_source_manifest(manifest, source, 4, rejected=[1])
    reader = HDF5Reader(
        str(cache),
        entry_filter=str(manifest),
        n_skip=1,
        n_entry=1,
    )

    np.testing.assert_array_equal(reader.eligible_entry_index, [0, 2, 3])
    np.testing.assert_array_equal(reader.entry_index, [2])
    reader.close()


def test_hdf5_reader_rejects_source_manifest_without_provenance(tmp_path):
    """A flat cache must not infer raw-source identity from physical order."""
    source = tmp_path / "source.root"
    source.write_bytes(b"source")
    cache = tmp_path / "cache.h5"
    writer = HDF5Writer(
        cache,
        overwrite=True,
        format_version=2,
        keys=("value",),
    )
    writer({"index": np.asarray([0]), "value": np.asarray([1])})
    writer.finalize()
    writer.close()
    manifest = tmp_path / "accepted.yaml"
    _write_source_manifest(manifest, source, 1, rejected=[])

    with pytest.raises(KeyError, match="persisted source provenance"):
        HDF5Reader(str(cache), entry_filter=str(manifest))


def test_hdf5_v1_reader_rejects_missing_event_provenance_reference(tmp_path):
    """A V1 cache product without its event reference is not readable provenance."""
    source = tmp_path / "source.root"
    source.write_bytes(b"source")
    source_stat = source.stat()
    cache = tmp_path / "cache.h5"
    writer = HDF5Writer(cache, overwrite=True, format_version=1)
    writer(
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray([source.name]),
            "source_file_size": np.asarray([source_stat.st_size]),
            "source_file_mtime_ns": np.asarray([source_stat.st_mtime_ns]),
            "source_file_entry_index": np.asarray([0]),
        },
        cfg={},
    )
    writer.finalize()
    writer.close()

    # Preserve the product itself while removing only its per-event reference.
    with h5py.File(cache, "r+") as out_file:
        events = out_file["events"][:]
        keep_names = tuple(
            name for name in events.dtype.names if name != "source_file_entry_index"
        )
        reduced = np.empty(
            events.shape, dtype=[(name, events.dtype[name]) for name in keep_names]
        )
        for name in keep_names:
            reduced[name] = events[name]
        del out_file["events"]
        out_file.create_dataset("events", data=reduced)

    manifest = tmp_path / "accepted.yaml"
    _write_source_manifest(manifest, source, 1, rejected=[])
    with pytest.raises(KeyError, match="event provenance references"):
        HDF5Reader(str(cache), entry_filter=str(manifest))


def test_hdf5_shard_reader_applies_larcv_manifest_through_provenance(tmp_path):
    """A full cache shard should select physical rows by raw source entry."""
    source = tmp_path / "source.root"
    source.write_bytes(b"source")
    source_stat = source.stat()
    cache = tmp_path / "stage-cache.h5"
    writer = HDF5ShardWriter(str(cache), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.arange(3),
            "source_file_name": np.asarray([source.name] * 3),
            "source_file_size": np.asarray([source_stat.st_size] * 3),
            "source_file_mtime_ns": np.asarray([source_stat.st_mtime_ns] * 3),
            "source_file_entry_index": np.asarray([0, 2, 5]),
            "value": np.asarray([10, 12, 15]),
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    manifest = tmp_path / "accepted.yaml"
    _write_source_manifest(manifest, source, 6, rejected=[1, 2, 3])
    reader = HDF5ShardReader(
        "deghosting",
        str(cache),
        build_classes=False,
        keys=("value",),
        entry_filter=str(manifest),
    )

    np.testing.assert_array_equal(reader.entry_index, [0, 2])
    assert reader.get(1)["source_file_entry_index"] == 5
    assert reader.get(1)["value"] == 15
    reader.close()


def test_hdf5_shard_reader_rejects_source_manifest_without_entry_provenance(
    tmp_path,
):
    """A cache shard must persist raw entry indexes for manifest mapping."""
    source = tmp_path / "source.root"
    source.write_bytes(b"source")
    source_stat = source.stat()
    cache = tmp_path / "stage-cache.h5"
    writer = HDF5ShardWriter(str(cache), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray([source.name]),
            "source_file_size": np.asarray([source_stat.st_size]),
            "source_file_mtime_ns": np.asarray([source_stat.st_mtime_ns]),
            "value": np.asarray([10]),
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()
    manifest = tmp_path / "accepted.yaml"
    _write_source_manifest(manifest, source, 1, rejected=[])

    with pytest.raises(KeyError, match="source_file_entry_index"):
        HDF5ShardReader("deghosting", str(cache), entry_filter=str(manifest))


def test_hdf5_shard_reader_rejects_source_manifest_without_file_identity(tmp_path):
    """Staged filtering must not guess a source file from its entry indexes."""
    cache = tmp_path / "stage-cache.h5"
    _write_cache_shard(cache)
    reader = HDF5ShardReader.__new__(HDF5ShardReader)
    reader._source_info = [{}]

    with (
        h5py.File(cache, "r") as in_file,
        pytest.raises(KeyError, match="without source identity"),
    ):
        reader._read_stage_source_manifest_provenance(in_file, 0, 1)


@pytest.mark.parametrize("payload", [1, "value: invalid", "[valid, 2]"])
def test_hdf5_reader_rejects_malformed_post_provenance(tmp_path, payload):
    """Post-processing provenance must be encoded as a string list."""
    path = tmp_path / "malformed.h5"
    with h5py.File(path, "w") as out_file:
        out_file.create_group("info").attrs["post_processors"] = payload

    reader = object.__new__(HDF5Reader)
    reader.file_paths = [str(path)]
    with pytest.raises(TypeError, match="post_processors"):
        reader.process_post_processors()


def test_hdf5_reader_rejects_conflicting_post_provenance(tmp_path):
    """Multi-file inputs must not merge histories which apply only to a subset."""
    paths = [tmp_path / "first.h5", tmp_path / "second.h5"]
    for path, names in zip(paths, (("first",), ("second",))):
        with h5py.File(path, "w") as out_file:
            out_file.create_group("info").attrs["post_processors"] = yaml.dump(
                list(names)
            )

    reader = object.__new__(HDF5Reader)
    reader.file_paths = [str(path) for path in paths]
    with pytest.raises(ValueError, match="different post-processing provenance"):
        reader.process_post_processors()


def test_hdf5_reader(hdf5_data):
    """Tests the loading of an HDF5 file."""
    # Get the list of tree keys in the HDF5 file
    data_keys = None
    with h5py.File(hdf5_data, "r") as h5_file:
        data_keys = list(h5_file.keys())
        num_entries = len(h5_file["events"])

    # Intialize the reader
    reader = HDF5Reader(hdf5_data, create_run_map=True, build_classes=False)

    # Check that the number of events in the dataset is as expected
    assert reader.num_entries == num_entries

    # Load every entry, check that they contain what is expected
    for entry in reader:
        for key in data_keys:
            if key not in ["info", "events"]:
                assert key in entry

    # Check that the run map exists
    assert reader.run_map is not None
    assert reader.num_entries == len(reader.run_map)

    # Check all the available entry restriction modes
    reader.process_entry_list(n_entry=2)
    assert len(reader) == 2

    reader.process_entry_list(n_skip=2)
    assert len(reader) == reader.num_entries - 2

    reader.process_entry_list(n_entry=3, n_skip=2)
    assert len(reader) == 3

    reader.process_entry_list(entry_list=[1, 3, 4])
    assert len(reader) == 3

    reader.process_entry_list(skip_entry_list=[1, 3, 4])
    assert len(reader) == reader.num_entries - 3

    reader.process_entry_list(run_event_list=[tuple(reader.run_info[0])])
    reader.get_run_event(*reader.run_info[0])
    assert len(reader) == 1

    reader.process_entry_list(skip_run_event_list=[tuple(reader.run_info[0])])
    reader.get_run_event(*reader.run_info[1])
    assert len(reader) == reader.num_entries - 1

    # Try loading a file list
    reader = HDF5Reader([hdf5_data, hdf5_data], build_classes=False)
    assert reader.num_entries == 2 * num_entries
    for _ in reader:  # forces loading of all entries
        pass

    # Check that the internal indexing makes sense
    assert len(reader.file_index) == reader.num_entries
    assert len(reader.file_offsets) == 2
    assert reader.file_offsets[0] == 0
    assert reader.file_offsets[1] == num_entries

    # Check that the internals do not get compromised on sequential
    # restrictions when using a file list
    reader.process_entry_list(n_entry=2)
    assert len(reader) == 2

    reader.process_entry_list(n_skip=2)
    assert len(reader) == reader.num_entries - 2

    # Try to restrict the number of files to be loaded
    reader = HDF5Reader([hdf5_data, hdf5_data], limit_num_files=1)
    assert reader.num_entries == num_entries


def test_hdf5_reader_requires_events_dataset(tmp_path):
    """Reader initialization should reject files with no event tree."""
    path = tmp_path / "missing_events.h5"
    with h5py.File(path, "w") as out_file:
        out_file.create_group("info")

    with pytest.raises(AssertionError, match="event tree"):
        HDF5Reader(str(path))


def test_hdf5_reader_rejects_incomplete_files(tmp_path):
    """Reader should reject files explicitly marked as incomplete by default."""
    path = tmp_path / "incomplete.h5"
    with h5py.File(path, "w") as out_file:
        info = out_file.create_group("info")
        info.attrs["version"] = "test"
        info.attrs["cfg"] = "{}"
        info.attrs["complete"] = False
        out_file.create_dataset("events", data=np.empty(0, dtype=[("dummy", np.int64)]))

    with pytest.raises(RuntimeError, match="marked incomplete"):
        HDF5Reader(str(path))


def test_hdf5_reader_can_ignore_incomplete_files(tmp_path):
    """Reader should allow explicitly incomplete files when requested."""
    path = tmp_path / "incomplete.h5"
    with h5py.File(path, "w") as out_file:
        info = out_file.create_group("info")
        info.attrs["version"] = "test"
        info.attrs["cfg"] = "{}"
        info.attrs["complete"] = False
        out_file.create_dataset(
            "events", data=np.asarray([(0,)], dtype=[("dummy", np.int64)])
        )

    reader = HDF5Reader(str(path), ignore_incomplete=True)
    assert len(reader) == 1
    reader.close()


def test_hdf5_reader_enables_run_map_for_run_event_filters(hdf5_data):
    """Run-event restrictions should force run-map creation during initialization."""
    reader = HDF5Reader(hdf5_data, run_event_list=[])
    assert reader.run_map is not None


def test_hdf5_reader_reuses_open_handles(monkeypatch, hdf5_data):
    """Repeated entry reads should reuse a persistent file handle by default."""
    open_calls = 0
    real_file = h5py.File

    def counted_file(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_file(*args, **kwargs)

    monkeypatch.setattr("spine.io.read.hdf5.reader.h5py.File", counted_file)
    reader = HDF5Reader(hdf5_data, build_classes=False)
    init_calls = open_calls

    reader.get(0)
    reader.get(0)
    assert open_calls - init_calls == 1

    reader.close()


def test_hdf5_reader_reopens_handles_after_pid_change(monkeypatch, hdf5_data):
    """Reader handles should be process-local and reopen after a PID change."""
    open_calls = 0
    real_file = h5py.File

    def counted_file(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_file(*args, **kwargs)

    pids = iter([100, 200])
    monkeypatch.setattr("spine.io.read.hdf5.reader.h5py.File", counted_file)
    monkeypatch.setattr("spine.io.read.hdf5.reader._get_reader_pid", lambda: next(pids))

    reader = HDF5Reader(hdf5_data, build_classes=False)
    init_calls = open_calls

    reader.get(0)
    reader.get(0)
    assert open_calls - init_calls == 2

    reader.close()


def test_hdf5_reader_supports_independent_concurrent_readers(hdf5_data):
    """Separate read-only reader instances should access the same file independently."""
    reader_a = HDF5Reader(hdf5_data, build_classes=False)
    reader_b = HDF5Reader(hdf5_data, build_classes=False)

    entry_a = reader_a.get(0)
    entry_b = reader_b.get(0)

    assert entry_a["index"] == entry_b["index"] == 0
    assert entry_a["file_entry_index"] == entry_b["file_entry_index"] == 0

    reader_a.close()
    reader_b.close()


def test_hdf5_reader_supports_concurrent_reads_across_processes(hdf5_data):
    """Separate processes should be able to read the same finished HDF5 file."""
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    processes = [
        ctx.Process(target=_read_hdf5_entry, args=(hdf5_data, queue)) for _ in range(2)
    ]

    for process in processes:
        process.start()

    results = [queue.get(timeout=10) for _ in processes]

    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0

    assert results == [(0, 0), (0, 0)]


def test_hdf5_reader_keep_open_false_opens_per_get(monkeypatch, hdf5_data):
    """Disabling persistent handles should reopen the file on every access."""
    open_calls = 0
    real_file = h5py.File

    def counted_file(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_file(*args, **kwargs)

    monkeypatch.setattr("spine.io.read.hdf5.reader.h5py.File", counted_file)
    reader = HDF5Reader(hdf5_data, build_classes=False, keep_open=False)
    init_calls = open_calls

    reader.get(0)
    reader.get(0)

    assert open_calls - init_calls == 2
    assert reader._file_handles == {}


def test_hdf5_reader_get_many_opens_once_per_file(monkeypatch, tmp_path):
    """Batch reads should preserve order while sharing transient handles."""
    paths = []
    for file_idx in range(2):
        path = tmp_path / f"batch_{file_idx}.h5"
        writer = HDF5Writer(str(path), format_version=2)
        writer(
            {
                "index": np.asarray([0, 1]),
                "value": [
                    np.asarray([10 * file_idx], dtype=np.int64),
                    np.asarray([10 * file_idx + 1], dtype=np.int64),
                ],
            },
            cfg={"io": {"writer": {"name": "hdf5"}}},
        )
        writer.finalize()
        writer.close()
        paths.append(str(path))

    open_calls = 0
    real_file = h5py.File

    def counted_file(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_file(*args, **kwargs)

    monkeypatch.setattr("spine.io.read.hdf5.reader.h5py.File", counted_file)
    reader = HDF5Reader(paths, build_classes=False, keep_open=False)
    init_calls = open_calls

    batch = reader.get_many([0, 1, 3, 2, 3])

    assert open_calls - init_calls == 2
    assert [entry["index"] for entry in batch] == [0, 1, 3, 2, 3]
    assert [entry["file_index"] for entry in batch] == [0, 0, 1, 1, 1]
    assert [entry["file_entry_index"] for entry in batch] == [0, 1, 1, 0, 1]
    assert [entry["value"].tolist() for entry in batch] == [
        [0],
        [1],
        [11],
        [10],
        [11],
    ]
    assert reader._file_handles == {}


def test_hdf5_reader_get_many_rejects_bad_index_before_open(monkeypatch, hdf5_data):
    """A malformed batch should fail before opening any event-read handle."""
    reader = HDF5Reader(hdf5_data, build_classes=False, keep_open=False)
    open_calls = 0
    real_file = h5py.File

    def counted_file(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_file(*args, **kwargs)

    monkeypatch.setattr("spine.io.read.hdf5.reader.h5py.File", counted_file)
    with pytest.raises(IndexError, match="out of bounds"):
        reader.get_many([0, len(reader)])

    assert open_calls == 0


def test_hdf5_v2_batch_array_uses_one_offset_and_value_read(tmp_path):
    """A contiguous array product should perform two physical dataset reads."""
    path = tmp_path / "batch_reads.h5"
    reader = HDF5Reader.__new__(HDF5Reader)
    reader.keep_open = True
    reader._initialize_product_backend()

    class CountingDataset:
        """Minimal dataset wrapper which records physical slice requests."""

        def __init__(self, values):
            self.values = np.asarray(values)
            self.calls = []

        def __getitem__(self, index):
            self.calls.append(index)
            return self.values[index]

    values = CountingDataset(np.arange(6, dtype=np.int64))
    offsets = CountingDataset([0, 2, 3, 6])
    with h5py.File(path, "w") as out_file:
        products = out_file.create_group("products")
        group = products.create_group("value")
        group.attrs["kind"] = "array"
        cache_key = (str(path), group.name)
        reader._product_handles[cache_key] = _ProductHandles(
            kind="array",
            values=values,
            event_offsets=offsets,
        )
        data = [{}, {}, {}]

        reader.load_product_many(products, 0, 3, data, "value")

        with pytest.raises(ValueError, match="destination count"):
            reader.load_product_many(products, 0, 2, [{}], "value")
        reader.load_product_many(products, 0, 0, [], "value")

    assert len(offsets.calls) == 1
    assert len(values.calls) == 1
    assert [event["value"].tolist() for event in data] == [
        [0, 1],
        [2],
        [3, 4, 5],
    ]


def test_hdf5_reader_close_swallows_handle_close_errors():
    """Reader cleanup should clear state even if a handle raises on close."""
    reader = HDF5Reader.__new__(HDF5Reader)
    reader._file_handles = {}
    reader._handle_pid = 123

    class BadHandle:
        def close(self):
            raise OSError("boom")

    reader._file_handles[0] = BadHandle()
    reader.close()

    assert reader._file_handles == {}
    assert reader._handle_pid is None


def test_hdf5_reader_v2_round_trip_and_projection(tmp_path):
    """The public reader should auto-detect V2 and project products at I/O time."""
    path = tmp_path / "v2.h5"
    particle = RecoParticle(
        id=4,
        index=np.asarray([1, 3, 8], dtype=np.int32),
        match_ids=np.asarray([12], dtype=np.int32),
        match_overlaps=np.asarray([0.5], dtype=np.float32),
    )
    data = {
        "index": np.asarray([0, 1]),
        "run_info": [RunInfo(run=1, event=10), RunInfo(run=1, event=11)],
        "meta": [
            ImageMeta3D(
                lower=np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
                upper=np.asarray([4.0, 6.0, 8.0], dtype=np.float32),
                size=np.asarray([1.0, 2.0, 2.0], dtype=np.float32),
                count=np.asarray([4, 3, 4], dtype=np.int64),
            ),
            ImageMeta3D(),
        ],
        "particles": [
            ObjectList([particle], RecoParticle()),
            ObjectList([], RecoParticle()),
        ],
        "tensor": [
            np.arange(6, dtype=np.float32).reshape(3, 2),
            np.ones((1, 2), dtype=np.float32),
        ],
        "label": ["first", "second"],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=2) as writer:
        writer(data, cfg={"format": 2})

    reader = HDF5Reader(str(path), create_run_map=True)
    assert reader.file_format_versions == [2]
    assert reader.run_map == {(1, -1, 10): 0, (1, -1, 11): 1}
    first = reader.get(0)
    second = reader.get(1)
    assert first["label"] == "first"
    assert first["particles"][0].size == 3
    assert np.array_equal(first["particles"][0].index, [1, 3, 8])
    assert np.array_equal(first["meta"].index_multipliers, [12, 4, 1])
    assert second["particles"] == []
    assert second["tensor"].shape == (1, 2)
    assert reader._product_object_schemas
    assert reader._product_object_handles
    assert reader._product_handles
    reader.close()
    assert reader._product_object_handles == {}
    assert reader._product_handles == {}

    # Closing a persistent reader invalidates cached h5py objects. A later
    # access must transparently rebuild those process-local handle caches.
    assert reader.get(0)["particles"][0].size == 3
    assert reader._product_object_handles
    reader.close()

    raw_reader = HDF5Reader(str(path), keys=["particles"], build_classes=False)
    assert isinstance(raw_reader.get(0)["particles"][0], dict)
    raw_reader.close()

    fixed_reader = HDF5Reader(
        str(path),
        keys=["particles"],
        build_classes=False,
        fixed_only=True,
    )
    fixed_particle = fixed_reader.get(0)["particles"][0]
    assert fixed_particle["id"] == 4
    assert fixed_particle["size"] == 3
    assert fixed_particle["best_match_id"] == 12
    assert fixed_particle["best_match_overlap"] == pytest.approx(0.5)
    assert "index" not in fixed_particle
    assert "match_ids" not in fixed_particle
    assert all(
        not pool_values
        for _, _, pool_values in fixed_reader._product_object_handles.values()
    )
    fixed_reader.close()

    fixed_class_reader = HDF5Reader(str(path), keys=["particles"], fixed_only=True)
    fixed_class_particle = fixed_class_reader.get(0)["particles"][0]
    assert fixed_class_particle.id == 4
    assert len(fixed_class_particle.index) == 0
    assert fixed_class_particle.size == 0
    fixed_class_reader.close()

    projected = HDF5Reader(str(path), keys=["tensor"])
    entry = projected.get(0)
    assert "tensor" in entry
    assert "particles" not in entry
    assert "label" not in entry
    projected.close()

    columnar = HDF5Reader(
        str(path),
        columnar=True,
        chunk_size=2,
    )
    columnar.configure_columnar(
        {
            "particles": (
                ("best_match_id", "best_match_overlap", "id", "size"),
                True,
            )
        }
    )
    chunk = columnar.get_columnar(0)
    assert chunk["index"].tolist() == [0, 1]
    assert chunk["particles"]["event_offsets"].tolist() == [0, 1, 1]
    assert chunk["particles"]["id"].tolist() == [4]
    assert chunk["particles"]["best_match_id"].tolist() == [12]
    assert chunk["particles"]["best_match_overlap"].tolist() == [0.5]
    columnar.close()


def test_hdf5_reader_v1_columnar_projection(tmp_path):
    """Legacy region references should support fixed-field projection."""
    path = tmp_path / "v1_columnar.h5"
    particle = RecoParticle(
        id=3,
        pid=2,
        index=np.asarray([1, 2], dtype=np.int32),
        match_ids=np.asarray([0], dtype=np.int32),
        match_overlaps=np.asarray([0.75], dtype=np.float32),
    )
    data = {
        "index": np.asarray([0]),
        "particles": [ObjectList([particle], RecoParticle())],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=1) as writer:
        writer(data, cfg={})

    reader = HDF5Reader(str(path), columnar=True)
    reader.configure_columnar(
        {
            "particles": (
                ("best_match_id", "best_match_overlap", "id", "pid", "size"),
                True,
            )
        }
    )
    chunk = reader.get_columnar(0)

    assert chunk["particles"]["event_offsets"].tolist() == [0, 1]
    assert chunk["particles"]["id"].tolist() == [3]
    assert chunk["particles"]["size"].tolist() == [2]
    assert chunk["particles"]["best_match_id"].tolist() == [0]
    reader.close()


@pytest.mark.parametrize("format_version", [1, 2])
def test_hdf5_reader_columnar_offsets_only(tmp_path, format_version):
    """Empty field projections should return boundaries without compound I/O."""
    path = tmp_path / f"offsets_only_v{format_version}.h5"
    data = {
        "index": np.asarray([0, 1]),
        "particles": [
            ObjectList([RecoParticle(id=3)], RecoParticle()),
            ObjectList([], RecoParticle()),
        ],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=format_version) as writer:
        writer(data, cfg={})

    reader = HDF5Reader(str(path), columnar=True)
    reader.configure_columnar({"particles": ((), True)})
    product = reader.get_columnar(0)["particles"]

    assert list(product) == ["event_offsets"]
    assert product["event_offsets"].tolist() == [0, 1, 1]
    reader.close()


def test_hdf5_reader_validates_columnar_state_and_bounds(tmp_path):
    """Columnar APIs should reject invalid mode, size, state and chunk IDs."""
    path = tmp_path / "columnar_validation.h5"
    data = {
        "index": np.asarray([0]),
        "particles": [ObjectList([], RecoParticle())],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=2) as writer:
        writer(data, cfg={})

    with pytest.raises(ValueError, match="positive integer"):
        HDF5Reader(str(path), columnar=True, chunk_size=0)

    event_reader = HDF5Reader(str(path))
    with pytest.raises(RuntimeError, match="event mode"):
        event_reader.configure_columnar({"particles": (("id",), True)})
    with pytest.raises(RuntimeError, match="not enabled"):
        event_reader.get_columnar(0)
    event_reader.close()

    reader = HDF5Reader(str(path), columnar=True)
    with pytest.raises(IndexError, match="out of bounds"):
        reader.get_columnar(1)
    with pytest.raises(RuntimeError, match="not configured"):
        reader.get_columnar(0)
    reader.close()


def test_hdf5_reader_columnar_missing_products_and_fields(tmp_path):
    """Columnar projections should distinguish optional and required data."""
    path = tmp_path / "columnar_missing.h5"
    data = {
        "index": np.asarray([0]),
        "particles": [
            ObjectList([RecoParticle(id=3)], RecoParticle()),
        ],
        "tensor": [np.ones((1, 2), dtype=np.float32)],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=2) as writer:
        writer(data, cfg={})

    optional = HDF5Reader(str(path), columnar=True, keep_open=False)
    optional.configure_columnar({"absent": (("id",), False)})
    assert "absent" not in optional.get_columnar(0)
    optional.close()

    required = HDF5Reader(str(path), columnar=True)
    required.configure_columnar({"absent": (("id",), True)})
    with pytest.raises(KeyError, match="Required columnar product"):
        required.get_columnar(0)
    required.close()

    missing_field = HDF5Reader(str(path), columnar=True)
    missing_field.configure_columnar({"particles": (("not_a_field",), True)})
    with pytest.raises(KeyError, match="missing fixed fields"):
        missing_field.get_columnar(0)
    missing_field.close()

    wrong_kind = HDF5Reader(str(path), columnar=True)
    wrong_kind.configure_columnar({"tensor": (None, True)})
    with pytest.raises(TypeError, match="object collection"):
        wrong_kind.get_columnar(0)
    wrong_kind.close()


def test_hdf5_reader_columnar_run_splitting_and_legacy_errors(tmp_path):
    """Run splitting and malformed legacy projections should be explicit."""
    assert HDF5Reader._contiguous_runs(np.empty(0, dtype=np.int64)) == []
    assert HDF5Reader._contiguous_runs(np.asarray([1, 2, 4, 7, 8])) == [
        (1, 3),
        (4, 5),
        (7, 9),
    ]

    path = tmp_path / "legacy_errors.h5"
    data = {
        "index": np.asarray([0]),
        "particles": [
            ObjectList([RecoParticle(id=3)], RecoParticle()),
        ],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=1) as writer:
        writer(data, cfg={})

    missing_field = HDF5Reader(str(path), columnar=True)
    missing_field.configure_columnar({"particles": (("not_a_field",), True)})
    with pytest.raises(KeyError, match="Region-reference product"):
        missing_field.get_columnar(0)
    missing_field.close()

    with h5py.File(path, "a") as out_file:
        out_file.create_dataset(
            "orphan",
            data=np.asarray([(4,)], dtype=[("id", np.int64)]),
        )

    missing_reference = HDF5Reader(str(path), columnar=True)
    missing_reference.configure_columnar({"orphan": (("id",), True)})
    with pytest.raises(KeyError, match="does not reference"):
        missing_reference.get_columnar(0)
    missing_reference.close()


def test_hdf5_reader_fixed_only_does_not_access_variable_group(tmp_path):
    """Fixed-only object reads must not require the variable-pool hierarchy."""
    path = tmp_path / "fixed_only.h5"
    particle = RecoParticle(
        id=9,
        index=np.asarray([1, 2, 3], dtype=np.int32),
    )
    data = {
        "index": np.asarray([0]),
        "particles": [ObjectList([particle], RecoParticle())],
    }
    with HDF5Writer(str(path), overwrite=True, format_version=2) as writer:
        writer(data, cfg={})

    with h5py.File(path, "a") as out_file:
        del out_file["products"]["particles"]["variables"]

    reader = HDF5Reader(
        str(path),
        keys=["particles"],
        build_classes=False,
        fixed_only=True,
    )
    loaded = reader.get(0)["particles"][0]
    assert loaded["id"] == 9
    assert loaded["size"] == 3
    assert "index" not in loaded
    reader.close()


def test_hdf5_reader_fixed_only_rejects_v1_and_mixed_files(tmp_path):
    """Fixed-only loading must not silently degrade on legacy inputs."""
    paths = [tmp_path / "v1.h5", tmp_path / "v2.h5"]
    data = {"index": np.asarray([0]), "value": [np.asarray([1])]}
    for version, path in enumerate(paths, start=1):
        with HDF5Writer(str(path), overwrite=True, format_version=version) as writer:
            writer(data, cfg={})

    with pytest.raises(ValueError, match="only for HDF5 format version 2"):
        HDF5Reader(str(paths[0]), fixed_only=True)
    with pytest.raises(ValueError, match="only for HDF5 format version 2"):
        HDF5Reader([str(path) for path in paths], fixed_only=True)


def test_hdf5_reader_v2_schema_helpers_reject_wrong_types(tmp_path):
    """V2 schema helpers should validate child and attribute types."""
    path = tmp_path / "bad_helpers.h5"
    with h5py.File(path, "w") as out_file:
        out_file.create_group("group")
        out_file.create_dataset("dataset", data=np.asarray([1]))

        with pytest.raises(TypeError, match="HDF5 dataset"):
            require_dataset(out_file, "group")
        with pytest.raises(TypeError, match="HDF5 group"):
            require_group(out_file, "dataset")

    assert decode_string_attribute(b"value", "test") == "value"
    with pytest.raises(TypeError, match="must be a string"):
        decode_string_attribute(3, "test")


def test_hdf5_reader_v2_rejects_bad_product_groups(tmp_path):
    """V2 dispatch should reject missing and unknown product kinds."""
    path = tmp_path / "bad_products.h5"
    reader = HDF5Reader.__new__(HDF5Reader)
    reader.keep_open = False
    reader._product_handles = {}

    with h5py.File(path, "w") as out_file:
        out_file.create_dataset("not_group", data=np.asarray([1]))
        unknown = out_file.create_group("unknown")
        unknown.attrs["kind"] = "future"

        with pytest.raises(ValueError, match="not a recognized product group"):
            reader.load_product(out_file, 0, {}, "not_group")
        with pytest.raises(ValueError, match="Unrecognized product kind"):
            reader.load_product(out_file, 0, {}, "unknown")


def test_hdf5_reader_v2_skips_non_group_reconstruction_products(tmp_path):
    """Product reconstruction should ignore physical datasets without metadata."""
    path = tmp_path / "physical_product.h5"
    reader = HDF5Reader.__new__(HDF5Reader)

    with h5py.File(path, "w") as out_file:
        products = out_file.create_group("products")
        products.create_dataset("physical", data=np.asarray([1]))
        data = {"physical": np.asarray([1])}

        reader.reconstruct_products(products, 0, data)
        reader.reconstruct_products_many(products, 0, 0, [])
        batch = [{"physical": np.asarray([1])}]
        reader.reconstruct_products_many(products, 0, 1, batch)

    np.testing.assert_array_equal(data["physical"], [1])
    np.testing.assert_array_equal(batch[0]["physical"], [1])


def test_hdf5_reader_v2_rejects_unlinked_product_group(tmp_path):
    """Product loading requires a stable HDF5 path for handle caching."""
    path = tmp_path / "unlinked_product.h5"
    reader = HDF5Reader.__new__(HDF5Reader)
    reader.keep_open = False
    reader._product_handles = {}

    with h5py.File(path, "w") as out_file:
        group = out_file.create_group("product")
        group.attrs["kind"] = "array"
        del out_file["product"]

        class UnlinkedContainer:
            """Expose an unlinked group through the minimal container interface."""

            file = out_file

            def __getitem__(self, key):
                return group

        with pytest.raises(ValueError, match="must have an HDF5 path"):
            reader.load_product(UnlinkedContainer(), 0, {}, "product")


@pytest.mark.parametrize("kind", ["array", "objects", "list"])
def test_hdf5_reader_v2_rejects_incomplete_cached_handles(tmp_path, kind):
    """Cached product descriptors must contain every handle their kind needs."""
    path = tmp_path / f"incomplete_{kind}.h5"
    reader = HDF5Reader.__new__(HDF5Reader)
    reader.keep_open = True

    with h5py.File(path, "w") as out_file:
        group = out_file.create_group("product")
        group.attrs["kind"] = kind
        cache_key = (str(path), group.name)
        reader._product_handles = {cache_key: _ProductHandles(kind=kind)}

        with pytest.raises(RuntimeError, match="missing|required|Incomplete"):
            reader.load_product(out_file, 0, {}, "product")
        with pytest.raises(RuntimeError, match="missing|required|Incomplete"):
            reader.load_product_many(out_file, 0, 1, [{}], "product")


def test_hdf5_reader_reconstructs_empty_cluster_particle_table(tmp_path, monkeypatch):
    """V2 reconstruction should retain fields for empty typed particle tables."""
    path = tmp_path / "products.h5"
    reader = HDF5Reader.__new__(HDF5Reader)
    particles = spine.data.ObjectList([], spine.data.ParticleLabel())

    with h5py.File(path, "w") as out_file:
        products = out_file.create_group("products")
        group = products.create_group("label")
        group.attrs["product_metadata"] = yaml.safe_dump(
            {
                "product_type": "cluster_label",
                "has_particles": True,
                "has_meta": False,
            }
        )
        monkeypatch.setattr(
            reader,
            "_load_product_child",
            lambda owner, name, entry_idx: particles,
        )
        data = {"label": np.empty((0, 6), dtype=np.float32)}

        reader.reconstruct_products(products, 0, data)

    assert isinstance(data["label"], spine.data.ClusterLabelData)
    assert set(data["label"].particles) == set(spine.data.ParticleLabel().as_dict())


def test_hdf5_reader_reconstruct_product_validation(tmp_path, monkeypatch):
    """V2 reconstruction should reject unknown and untyped empty products."""
    path = tmp_path / "products.h5"
    reader = HDF5Reader.__new__(HDF5Reader)

    with h5py.File(path, "w") as out_file:
        products = out_file.create_group("products")
        objects = products.create_group("objects")
        objects.attrs["product_metadata"] = yaml.safe_dump(
            {"product_type": "object_list", "index_shift_fields": None}
        )
        monkeypatch.setattr(
            reader,
            "_load_product_child",
            lambda owner, name, entry_idx: np.asarray([2]),
        )
        with pytest.raises(ValueError, match="without a stored default class"):
            reader.reconstruct_products(products, 0, {"objects": []})

        data = {"objects": [spine.data.Particle(id=3)]}
        reader.reconstruct_products(products, 0, data)
        assert isinstance(data["objects"], spine.data.ObjectListData)
        assert isinstance(data["objects"].default, spine.data.Particle)
        assert data["objects"].index_shifts == 2

        unknown = products.create_group("unknown")
        unknown.attrs["product_metadata"] = yaml.safe_dump({"product_type": "future"})
        with pytest.raises(ValueError, match="Unknown product type"):
            reader.reconstruct_products(products, 0, {"unknown": np.asarray([1])})


def test_hdf5_reader_requires_owned_product_children(tmp_path):
    """Owned V2 auxiliary payloads should fail clearly when absent."""
    path = tmp_path / "missing_child.h5"
    reader = HDF5Reader.__new__(HDF5Reader)

    with h5py.File(path, "w") as out_file:
        group = out_file.create_group("tensor")
        with pytest.raises(KeyError, match="missing child"):
            reader._load_product_child(group, "meta", 0)


def test_hdf5_reader_v2_rejects_anonymous_object_group(tmp_path):
    """Object products must have a stable path for schema caching."""
    path = tmp_path / "anonymous.h5"
    reader = HDF5Reader.__new__(HDF5Reader)

    with h5py.File(path, "w") as out_file:
        anonymous = out_file.create_group(None)
        with pytest.raises(ValueError, match="must have an HDF5 path"):
            reader.load_product_objects(anonymous, 0, {}, "objects")


@pytest.mark.parametrize("bad_fields", ["index", "[index, 3]"])
def test_hdf5_reader_v2_rejects_bad_variable_pool_fields(tmp_path, bad_fields):
    """Variable-pool field metadata must decode to string lists."""
    path = tmp_path / "bad_fields.h5"
    reader = HDF5Reader.__new__(HDF5Reader)
    reader._product_object_schemas = {}
    reader.fixed_only = False

    with h5py.File(path, "w") as out_file:
        objects = out_file.create_group("objects")
        objects.attrs["class_name"] = "RecoParticle"
        objects.attrs["scalar"] = False
        objects.create_dataset(
            "fixed",
            (0,),
            dtype=np.dtype([("_var_offsets_0", np.int64, (2,))]),
        )
        objects.create_dataset("event_offsets", data=np.asarray([0]))
        variables = objects.create_group("variables")
        pool = variables.create_group("pool_0")
        pool.attrs["kind"] = "array"
        pool.attrs["fields"] = bad_fields
        pool.create_dataset("values", data=np.asarray([], dtype=np.int64))

        with pytest.raises(TypeError, match="list of strings"):
            reader.load_product_objects(objects, 0, {}, "objects")


def test_hdf5_reader_v2_rejects_non_group_variable_pool(tmp_path):
    """Every entry below the variables group must itself be a pool group."""
    path = tmp_path / "bad_pool.h5"
    reader = HDF5Reader.__new__(HDF5Reader)
    reader._product_object_schemas = {}
    reader.fixed_only = False

    with h5py.File(path, "w") as out_file:
        objects = out_file.create_group("objects")
        objects.attrs["class_name"] = "RecoParticle"
        objects.attrs["scalar"] = False
        objects.create_dataset("fixed", (0,), dtype=np.dtype([("id", np.int64)]))
        objects.create_dataset("event_offsets", data=np.asarray([0]))
        variables = objects.create_group("variables")
        variables.create_dataset("pool_0", data=np.asarray([], dtype=np.int64))

        with pytest.raises(TypeError, match="must be a group"):
            reader.load_product_objects(objects, 0, {}, "objects")


def test_hdf5_reader_v2_append_and_nested_lists(tmp_path):
    """V2 offsets should remain valid across appends and both jagged layouts."""
    path = tmp_path / "v2_append.h5"

    def batch(base):
        return {
            "index": np.asarray([base, base + 1]),
            "clusters": [
                [np.asarray([1, 2]), np.asarray([3])],
                [np.asarray([], dtype=np.int64)],
            ],
            "features": [
                [
                    np.ones((2, 2), dtype=np.float32),
                    np.ones((3, 3), dtype=np.float32),
                ],
                [
                    np.zeros((1, 2), dtype=np.float32),
                    np.zeros((2, 3), dtype=np.float32),
                ],
            ],
        }

    with HDF5Writer(str(path), overwrite=True, format_version=2) as writer:
        writer(batch(0), cfg={})
    with HDF5Writer(str(path), append=True, format_version=2) as writer:
        writer(batch(2), cfg={})

    reader = HDF5Reader(str(path), build_classes=False)
    assert len(reader) == 4
    assert [array.tolist() for array in reader.get(0)["clusters"]] == [[1, 2], [3]]
    assert [array.shape for array in reader.get(1)["features"]] == [(1, 2), (2, 3)]
    assert [array.tolist() for array in reader.get(2)["clusters"]] == [[1, 2], [3]]
    reader.close()

    subset = HDF5Reader(
        str(path),
        build_classes=False,
        entry_fraction_range=(0.5, 1.0),
    )
    assert np.array_equal(subset.entry_index, [2, 3])
    assert subset[0]["file_entry_index"] == 2
    subset.close()


def test_hdf5_reader_dispatches_mixed_v1_v2_files(tmp_path):
    """One public reader should normalize legacy and offset files identically."""
    paths = [tmp_path / "v1.h5", tmp_path / "v2.h5"]
    data = {
        "index": np.asarray([0]),
        "value": [np.asarray([3, 4, 5], dtype=np.int32)],
        "other": [np.asarray([9], dtype=np.int32)],
    }
    for version, path in enumerate(paths, start=1):
        with HDF5Writer(str(path), overwrite=True, format_version=version) as writer:
            writer(data, cfg={})
    # Files predating explicit layout metadata are legacy V1 by definition.
    with h5py.File(paths[0], "a") as legacy_file:
        del legacy_file["info"].attrs["format_version"]

    reader = HDF5Reader([str(path) for path in paths], keys=["value"])
    assert reader.file_format_versions == [1, 2]
    assert np.array_equal(reader.get(0)["value"], [3, 4, 5])
    assert np.array_equal(reader.get(1)["value"], [3, 4, 5])
    assert "other" not in reader.get(0)
    assert "other" not in reader.get(1)
    reader.close()


def test_hdf5_reader_rejects_unknown_format_version(tmp_path):
    """Unknown physical layouts should fail clearly instead of guessing."""
    path = tmp_path / "future.h5"
    with h5py.File(path, "w") as out_file:
        info = out_file.create_group("info")
        info.attrs["format_version"] = 99
        info.attrs["version"] = "test"
        info.attrs["cfg"] = "{}"
        info.attrs["complete"] = True
        out_file.create_dataset("events", data=np.empty(0, dtype=np.int64))

    with pytest.raises(ValueError, match="Unsupported HDF5 format version 99"):
        HDF5Reader(str(path))


def test_hdf5_shard_reader_loads_one_stage(tmp_path):
    """Stage cache reader should load products from one named stage."""
    path = tmp_path / "stage_cache.h5"
    source_path = tmp_path / "source.root"
    source_path.write_bytes(b"source-bytes")
    source_stat = source_path.stat()
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray([source_path.name]),
            "source_file_size": np.asarray([source_stat.st_size]),
            "source_file_mtime_ns": np.asarray([source_stat.st_mtime_ns]),
            "dummy_data": [np.asarray([[1.0, 2.0]])],
            "file_index": np.asarray([7]),
            "file_entry_index": np.asarray([11]),
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    reader = HDF5ShardReader(
        "deghosting",
        str(path),
        build_classes=False,
        keys=("dummy_data",),
        entry_fraction_range=(0.0, 1.0),
    )
    entry = reader.get(0)
    np.testing.assert_array_equal(entry["dummy_data"], np.asarray([[1.0, 2.0]]))
    assert entry["file_entry_index"] == 0
    assert entry["source_file_entry_index"] == 11
    assert entry["source_file_name"] == source_path.name
    assert entry["source_file_size"] == source_path.stat().st_size
    reader.close()


def test_hdf5_shard_reader_rejects_legacy_cache(tmp_path):
    """Legacy cache shards should fail with a clear rebuild instruction."""
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as out_file:
        info = out_file.create_group("info")
        info.attrs["format"] = "legacy_cache"
        info.attrs["format_version"] = 1
        out_file.create_group("stages")

    with pytest.raises(ValueError, match="format version 1.*rebuild"):
        HDF5ShardReader("deghosting", str(path))


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({}, "missing its info group"),
        (
            {"format": "hdf5", "format_version": 2},
            "format 'hdf5'.*expected 'cache'",
        ),
    ],
)
def test_hdf5_shard_reader_rejects_invalid_container(tmp_path, metadata, message):
    """Readers must reject containers that are not cache-shard V2 caches."""
    path = tmp_path / "invalid.h5"
    with h5py.File(path, "w") as out_file:
        if metadata:
            info = out_file.create_group("info")
            for key, value in metadata.items():
                info.attrs[key] = value
        out_file.create_group("stages")

    with pytest.raises(ValueError, match=message):
        HDF5ShardReader("deghosting", str(path))


def test_hdf5_shard_reader_fills_missing_source_entry_index(tmp_path):
    """Older/minimal stage caches should expose source entry metadata."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0, 1]),
            "source_file_name": np.asarray(["source.root", "source.root"]),
            "source_file_size": np.asarray([10, 10]),
            "source_file_mtime_ns": np.asarray([20, 20]),
            "dummy_data": [
                np.asarray([[1.0, 2.0]]),
                np.asarray([[3.0, 4.0]]),
            ],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    reader = HDF5ShardReader("deghosting", str(path), build_classes=False)
    entry = reader.get(1)
    assert entry["file_entry_index"] == 1
    assert entry["source_file_entry_index"] == 1
    np.testing.assert_array_equal(entry["dummy_data"], np.asarray([[3.0, 4.0]]))
    reader.close()


def test_hdf5_shard_reader_get_many_reuses_transient_handle(monkeypatch, tmp_path):
    """Staged caches should inherit the batch-scoped file access path."""
    path = tmp_path / "stage_batch.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0, 1]),
            "source_file_name": np.asarray(["source.root", "source.root"]),
            "source_file_size": np.asarray([10, 10]),
            "source_file_mtime_ns": np.asarray([20, 20]),
            "source_file_entry_index": np.asarray([0, 2]),
            "dummy_data": [
                np.asarray([[1.0, 2.0]]),
                np.asarray([[3.0, 4.0]]),
            ],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    reader = HDF5ShardReader(
        "deghosting",
        str(path),
        build_classes=False,
        keep_open=False,
        keys=("dummy_data",),
    )
    open_calls = 0
    real_file = h5py.File

    def counted_file(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_file(*args, **kwargs)

    monkeypatch.setattr("spine.io.read.hdf5.reader.h5py.File", counted_file)
    batch = reader.get_many([1, 0, 1])

    assert open_calls == 1
    assert [entry["index"] for entry in batch] == [1, 0, 1]
    assert [entry["file_entry_index"] for entry in batch] == [1, 0, 1]
    assert [entry["source_file_entry_index"] for entry in batch] == [2, 0, 2]
    assert [entry["dummy_data"].tolist() for entry in batch] == [
        [[3.0, 4.0]],
        [[1.0, 2.0]],
        [[3.0, 4.0]],
    ]


def test_hdf5_shard_reader_rejects_disagreeing_stage_source_entries(tmp_path):
    """Referenced stages must describe one shared raw-source event axis."""
    path = tmp_path / "stage_batch.h5"
    source = {
        "index": np.asarray([0, 1]),
        "source_file_name": np.asarray(["source.root", "source.root"]),
        "source_file_size": np.asarray([10, 10]),
        "source_file_mtime_ns": np.asarray([20, 20]),
        "source_file_entry_index": np.asarray([0, 2]),
    }
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {**source, "data_adapt": [np.asarray([[1.0]]), np.asarray([[2.0]])]},
    )
    writer.finalize_stage("deghosting")
    writer.write_stage(
        "graph",
        {**source, "node_features": [np.asarray([[3.0]]), np.asarray([[4.0]])]},
    )
    writer.finalize_stage("graph")
    writer.close()

    # Simulate a corrupt sibling stage which claims a different raw entry.
    with h5py.File(path, "a") as out_file:
        product = out_file["stages"]["graph"]["products"]["source_file_entry_index"]
        product["values"][1] = 5

    reader = HDF5ShardReader(
        file_keys=str(path),
        stage_map={"data_adapt": "deghosting", "node_features": "graph"},
        keys=("data_adapt", "node_features"),
        build_classes=False,
    )
    with pytest.raises(ValueError, match="report different.*source_file_entry_index"):
        reader.get_many([0, 1])
    reader.close()


def test_hdf5_shard_reader_rejects_nonscalar_source_entries(tmp_path):
    """Source-entry provenance must contain one integer per cache event."""
    path = tmp_path / "stage_batch.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0, 1]),
            "source_file_name": np.asarray(["source.root", "source.root"]),
            "source_file_size": np.asarray([10, 10]),
            "source_file_mtime_ns": np.asarray([20, 20]),
            "source_file_entry_index": np.asarray([0, 2]),
            "data_adapt": [np.asarray([[1.0]]), np.asarray([[2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    with h5py.File(path, "a") as out_file:
        product = out_file["stages"]["deghosting"]["products"][
            "source_file_entry_index"
        ]
        product.attrs["scalar"] = False

    reader = HDF5ShardReader(
        "deghosting",
        str(path),
        keys=("data_adapt",),
        build_classes=False,
    )
    with pytest.raises(TypeError, match="must store.*as scalar integers"):
        reader.get_many([0, 1])
    reader.close()


def test_hdf5_shard_reader_batches_all_v2_product_kinds(tmp_path):
    """Contiguous stage reads should rebuild every supported V2 product kind."""
    path = tmp_path / "stage_products.h5"
    tensors = [
        spine.data.TensorData(
            features=np.full((index + 1, 2), index, dtype=np.float32),
            feats_only=True,
        )
        for index in range(2)
    ]
    selections = [
        spine.data.IndexData(np.asarray([index]), span=index + 2) for index in range(2)
    ]
    groups = [
        spine.data.IndexListData(
            [np.asarray([index]), np.asarray([index + 1, index + 2])],
            span=index + 3,
        )
        for index in range(2)
    ]
    edges = [
        spine.data.EdgeIndexData(
            np.asarray([[0], [index]], dtype=np.int64),
            span=index + 2,
            directed=False,
        )
        for index in range(2)
    ]
    particles = [
        spine.data.ObjectListData(
            [RecoParticle(id=index, index=np.asarray([index], dtype=np.int64))],
            RecoParticle(),
            index_shifts={"id": index + 4},
        )
        for index in range(2)
    ]
    jagged = [
        [
            np.full((index + 1, 2), index, dtype=np.float32),
            np.full((2 - index, 3), index + 1, dtype=np.float32),
        ]
        for index in range(2)
    ]

    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "graph",
        {
            "index": np.asarray([0, 1]),
            "source_file_name": np.asarray(["source.root", "source.root"]),
            "source_file_size": np.asarray([10, 10]),
            "source_file_mtime_ns": np.asarray([20, 20]),
            "tensor": tensors,
            "selection": selections,
            "groups": groups,
            "edges": edges,
            "particles": particles,
            "jagged": jagged,
            "label": ["first", "second"],
        },
    )
    writer.finalize_stage("graph")
    writer.close()

    reader = HDF5ShardReader("graph", str(path))
    batch = reader.get_many([0, 1])
    reader.close()

    for index, event in enumerate(batch):
        assert isinstance(event["tensor"], spine.data.TensorData)
        assert event["tensor"].shape == (index + 1, 2)
        assert isinstance(event["selection"], spine.data.IndexData)
        assert event["selection"].span == index + 2
        assert isinstance(event["groups"], spine.data.IndexListData)
        assert event["groups"].span == index + 3
        assert isinstance(event["edges"], spine.data.EdgeIndexData)
        assert event["edges"].directed is False
        assert isinstance(event["particles"], spine.data.ObjectListData)
        assert event["particles"].index_shifts == {"id": index + 4}
        assert event["particles"][0].id == index
        assert event["label"] == ("first", "second")[index]
        np.testing.assert_array_equal(event["jagged"][0], jagged[index][0])
        np.testing.assert_array_equal(event["jagged"][1], jagged[index][1])


def test_hdf5_shard_reader_rejects_incomplete_stages(tmp_path):
    """Incomplete stages should be rejected by default."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "dummy_data": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.close()

    with pytest.raises(RuntimeError, match="marked incomplete"):
        HDF5ShardReader("deghosting", str(path))


def test_hdf5_shard_reader_can_ignore_incomplete_stages(tmp_path):
    """Incomplete stages can be loaded explicitly when requested."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "dummy_data": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.close()

    reader = HDF5ShardReader(
        "deghosting", str(path), build_classes=False, ignore_incomplete=True
    )
    assert len(reader) == 1
    reader.close()


def test_hdf5_shard_reader_auto_discovers_unique_product_stage(tmp_path):
    """If no stage is specified, unique product matches should be found automatically."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "data_adapt": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.write_stage(
        "graph_spice",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "fragment_clusts": [np.asarray([[3.0, 4.0]])],
        },
    )
    writer.finalize_stage("graph_spice")
    writer.close()

    reader = HDF5ShardReader(
        file_keys=str(path), keys=("data_adapt", "fragment_clusts"), build_classes=False
    )
    entry = reader.get(0)
    np.testing.assert_array_equal(entry["data_adapt"], np.asarray([[1.0, 2.0]]))
    np.testing.assert_array_equal(entry["fragment_clusts"], np.asarray([[3.0, 4.0]]))
    reader.close()


def test_hdf5_shard_reader_rejects_ambiguous_product_stage(tmp_path):
    """Auto-discovery should fail if one product exists in multiple stages."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "meta": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.write_stage(
        "graph_spice",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "meta": [np.asarray([[3.0, 4.0]])],
        },
    )
    writer.finalize_stage("graph_spice")
    writer.close()

    with pytest.raises(ValueError, match="appears in multiple stages"):
        HDF5ShardReader(file_keys=str(path), keys=("meta",), build_classes=False)


def test_hdf5_shard_reader_reads_empty_source_info(tmp_path):
    """Missing top-level source provenance should degrade gracefully."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "dummy_data": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    with h5py.File(path, "a") as out_file:
        del out_file["source"]

    reader = HDF5ShardReader("deghosting", str(path), build_classes=False)
    entry = reader.get(0)
    assert "source_file_name" not in entry
    reader.close()


def test_hdf5_shard_reader_decodes_bytes_source_name(tmp_path):
    """Byte-encoded source file names should be decoded on read."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "file_entry_index": np.asarray([7]),
            "dummy_data": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    with h5py.File(path, "a") as out_file:
        out_file["source"].attrs.modify("file_name", np.bytes_("source.root"))

    reader = HDF5ShardReader("deghosting", str(path), build_classes=False)
    entry = reader.get(0)
    assert entry["source_file_name"] == "source.root"
    assert entry["source_file_entry_index"] == 7
    reader.close()


def test_hdf5_shard_reader_read_source_info_decodes_bytes(tmp_path):
    """Byte-valued source attrs should decode through the helper directly."""
    path = tmp_path / "stage_cache.h5"
    with h5py.File(path, "w") as out_file:
        source = out_file.create_group("source")
        source.attrs["file_name"] = np.bytes_("source.root")
        source.attrs["file_size"] = 10
        source.attrs["file_mtime_ns"] = 20

    with h5py.File(path, "r") as in_file:
        info = HDF5ShardReader.read_source_info(in_file)
    assert info["source_file_name"] == "source.root"


def test_hdf5_shard_reader_rejects_invalid_source_attributes(tmp_path):
    """Source provenance attributes must retain their scalar storage types."""
    path = tmp_path / "stage_cache.h5"
    with h5py.File(path, "w") as out_file:
        source = out_file.create_group("source")
        source.attrs["file_name"] = 3
        source.attrs["file_size"] = 10
        source.attrs["file_mtime_ns"] = 20

    with h5py.File(path, "r") as in_file:
        with pytest.raises(TypeError, match="file_name.*string"):
            HDF5ShardReader.read_source_info(in_file)

    with h5py.File(path, "a") as out_file:
        source = out_file["source"]
        del source.attrs["file_name"]
        del source.attrs["file_size"]
        source.attrs["file_name"] = "source.root"
        source.attrs["file_size"] = 1.5

    with h5py.File(path, "r") as in_file:
        with pytest.raises(TypeError, match="file_size.*scalar integer"):
            HDF5ShardReader.read_source_info(in_file)


def test_hdf5_shard_reader_rejects_non_string_stage_names():
    """The stage-name narrower should reject malformed HDF5 iteration keys."""

    class InvalidStages:
        def __iter__(self):
            return iter([None])

    with pytest.raises(TypeError, match="stage names must be strings"):
        HDF5ShardReader.list_stage_names(InvalidStages())


def test_hdf5_shard_reader_explicit_stage_map_missing_key(tmp_path):
    """Explicit stage maps should fail if the requested product is absent there."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "data_adapt": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    with pytest.raises(KeyError, match="does not exist in stage"):
        HDF5ShardReader(
            file_keys=str(path),
            stage_map={"fragment_clusts": "deghosting"},
            keys=("fragment_clusts",),
            build_classes=False,
        )


def test_hdf5_shard_reader_default_stage_missing_key(tmp_path):
    """Default-stage resolution should fail if the product is absent there."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "data_adapt": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    with pytest.raises(KeyError, match="does not exist in stage"):
        HDF5ShardReader(
            "deghosting",
            str(path),
            keys=("fragment_clusts",),
            build_classes=False,
        )


def test_hdf5_shard_reader_default_stage_resolves_requested_key(tmp_path):
    """Default-stage resolution should accept requested products present there."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "data_adapt": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    reader = HDF5ShardReader(
        "deghosting", str(path), keys=("data_adapt",), build_classes=False
    )
    np.testing.assert_array_equal(reader.get(0)["data_adapt"], np.asarray([[1.0, 2.0]]))
    reader.close()


def test_hdf5_shard_reader_explicit_stage_map_resolves_key(tmp_path):
    """Explicit stage maps should accept products that exist in that stage."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "data_adapt": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    reader = HDF5ShardReader(
        file_keys=str(path),
        stage_map={"data_adapt": "deghosting"},
        keys=("data_adapt",),
        build_classes=False,
    )
    np.testing.assert_array_equal(reader.get(0)["data_adapt"], np.asarray([[1.0, 2.0]]))
    reader.close()


def test_hdf5_shard_reader_rejects_missing_product(tmp_path):
    """Automatic discovery should fail when no stage contains the product."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "data_adapt": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    with pytest.raises(KeyError, match="Could not find requested product"):
        HDF5ShardReader(
            file_keys=str(path), keys=("fragment_clusts",), build_classes=False
        )


def test_hdf5_shard_reader_validate_stage_lengths_edges():
    """Stage-length validation should handle empty and mismatched inputs."""
    assert HDF5ShardReader.validate_stage_lengths("dummy.h5", {}) == 0
    with pytest.raises(ValueError, match="do not expose the same number of entries"):
        HDF5ShardReader.validate_stage_lengths(
            "dummy.h5", {"deghosting": 1, "graph_spice": 2}
        )


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (12, "attribute must be a string"),
        ("12", "decode to a mapping"),
        ("1: value", "keys must be strings"),
    ],
)
def test_hdf5_shard_reader_process_cfg_rejects_invalid_payload(tmp_path, cfg, message):
    """Malformed stage configuration payloads should fail explicitly."""
    path = tmp_path / "stage_cache.h5"
    _write_cache_shard(path, cfg={})
    with h5py.File(path, "a") as out_file:
        attrs = out_file["stages"]["deghosting"]["info"].attrs
        del attrs["cfg"]
        attrs["cfg"] = cfg

    with pytest.raises(TypeError, match=message):
        HDF5ShardReader("deghosting", str(path), build_classes=False)


def test_hdf5_shard_reader_process_cfg_parser_error_returns_none(monkeypatch, tmp_path):
    """Malformed stage cfg payloads should warn and produce None."""
    path = tmp_path / "stage_cache.h5"
    _write_cache_shard(path, cfg={})

    reader = HDF5ShardReader("deghosting", str(path), build_classes=False)
    assert reader.cfg == {}
    reader.close()

    monkeypatch.setattr(
        "spine.io.cache.backend.hdf5.reader.yaml.safe_load",
        lambda _: (_ for _ in ()).throw(ParserError(None, None, None, None)),
    )

    with pytest.warns(UserWarning, match="Parsing stage configuration failed"):
        reader = HDF5ShardReader("deghosting", str(path), build_classes=False)
    assert reader.cfg is None
    reader.close()


def test_hdf5_shard_reader_rejects_bad_index_and_incomplete_product(tmp_path):
    """Stage reader should reject out-of-range entries and malformed products."""
    path = tmp_path / "stage_cache.h5"
    _write_cache_shard(path)

    reader = HDF5ShardReader("deghosting", str(path), build_classes=False)
    with pytest.raises(IndexError, match="out of bounds"):
        reader.get(1)
    reader.close()

    with h5py.File(path, "a") as out_file:
        del out_file["stages"]["deghosting"]["products"]["dummy_data"]["event_offsets"]
    reader = HDF5ShardReader("deghosting", str(path), build_classes=False)
    with pytest.raises(KeyError, match="event_offsets"):
        reader.get(0)
    reader.close()


def test_hdf5_shard_reader_closes_ephemeral_handle(tmp_path):
    """Single-access staged reads should close temporary handles when requested."""
    path = tmp_path / "stage_cache.h5"
    writer = HDF5ShardWriter(str(path), overwrite=True)
    writer.write_stage(
        "deghosting",
        {
            "index": np.asarray([0]),
            "source_file_name": np.asarray(["source.root"]),
            "source_file_size": np.asarray([10]),
            "source_file_mtime_ns": np.asarray([20]),
            "dummy_data": [np.asarray([[1.0, 2.0]])],
        },
    )
    writer.finalize_stage("deghosting")
    writer.close()

    reader = HDF5ShardReader(
        "deghosting", str(path), build_classes=False, keep_open=False
    )
    entry = reader.get(0)
    np.testing.assert_array_equal(entry["dummy_data"], np.asarray([[1.0, 2.0]]))


def test_resolve_legacy_meta_class_2d():
    """Test legacy Meta class names map to explicit 2D metadata classes."""
    array = np.array(
        [
            (
                np.array([0.0, 0.0], dtype=np.float32),
                np.array([1.0, 1.0], dtype=np.float32),
                np.array([0.5, 0.5], dtype=np.float32),
                np.array([2, 2], dtype=np.int64),
            )
        ],
        dtype=[
            ("lower", np.float32, (2,)),
            ("upper", np.float32, (2,)),
            ("size", np.float32, (2,)),
            ("count", np.int64, (2,)),
        ],
    )

    assert HDF5Reader.resolve_object_class("Meta", array) is ImageMeta2D


def test_resolve_explicit_meta_class_2d():
    """Explicit ImageMeta2D class names should resolve without spine.data export."""
    assert spine.data.ImageMeta2D is ImageMeta2D
    array = np.empty(0, dtype=[("count", np.int64, (2,))])
    assert HDF5Reader.resolve_object_class("ImageMeta2D", array) is ImageMeta2D


def test_resolve_legacy_meta_class_3d():
    """Test legacy Meta class names map to explicit 3D metadata classes."""
    array = np.array(
        [
            (
                np.array([0.0, 0.0, 0.0], dtype=np.float32),
                np.array([1.0, 1.0, 1.0], dtype=np.float32),
                np.array([0.5, 0.5, 0.5], dtype=np.float32),
                np.array([2, 2, 2], dtype=np.int64),
            )
        ],
        dtype=[
            ("lower", np.float32, (3,)),
            ("upper", np.float32, (3,)),
            ("size", np.float32, (3,)),
            ("count", np.int64, (3,)),
        ],
    )

    assert HDF5Reader.resolve_object_class("Meta", array) is ImageMeta3D


def test_resolve_explicit_meta_class_3d():
    """Explicit ImageMeta3D class names should resolve without spine.data export."""
    assert spine.data.ImageMeta3D is ImageMeta3D
    array = np.empty(0, dtype=[("count", np.int64, (3,))])
    assert HDF5Reader.resolve_object_class("ImageMeta3D", array) is ImageMeta3D


def test_resolve_object_class_errors():
    """Legacy Meta resolution should reject malformed metadata."""
    bad = np.array([(1,)], dtype=[("x", np.int64)])
    with pytest.raises(TypeError, match="requires a structured dtype"):
        HDF5Reader.resolve_object_class("Meta", bad)

    bad_dim = np.array(
        [(np.array([1], dtype=np.int64),)],
        dtype=[("count", np.int64, (1,))],
    )
    with pytest.raises(ValueError, match="Unsupported legacy Meta dimensionality"):
        HDF5Reader.resolve_object_class("Meta", bad_dim)


def test_resolve_legacy_meta_class_empty_array_defaults_3d():
    """Empty legacy metadata arrays should fall back to 3D metadata."""
    array = np.empty(0, dtype=[("count", np.int64, (3,))])
    assert HDF5Reader.resolve_object_class("Meta", array) is ImageMeta3D


def test_process_cfg_parser_error_returns_none(monkeypatch, hdf5_data):
    """Malformed legacy configuration payloads should warn and return None."""
    monkeypatch.setattr(
        "spine.io.read.hdf5.reader.yaml.safe_load",
        lambda _: (_ for _ in ()).throw(ParserError(None, None, None, None)),
    )

    with pytest.warns(UserWarning, match="Parsing configuration failed"):
        reader = HDF5Reader(hdf5_data, build_classes=False)

    assert reader.cfg is None
    reader.close()


def test_get_rejects_events_without_named_fields(tmp_path):
    """Event entries must expose named fields for key loading."""
    path = tmp_path / "bad_events.h5"
    with h5py.File(path, "w") as out_file:
        info = out_file.create_group("info")
        info.attrs["version"] = "test"
        info.attrs["cfg"] = "{}"
        out_file.create_dataset("events", data=np.asarray([0], dtype=np.int64))

    reader = HDF5Reader(str(path), build_classes=False)

    with pytest.raises(ValueError, match="does not have named fields"):
        reader.get(0)

    reader.close()


def test_load_key_object_dataset_builds_and_filters_unknown_attrs(tmp_path):
    """Structured object datasets should support filtering unknown attrs and raw dict output."""
    path = tmp_path / "objects.h5"
    dtype = np.dtype(
        [
            ("run", np.int64),
            ("subrun", np.int64),
            ("event", np.int64),
            ("extra", np.int64),
        ]
    )

    with h5py.File(path, "w") as out_file:
        dataset = out_file.create_dataset(
            "run_info", data=np.asarray([(1, 2, 3, 9)], dtype=dtype)
        )
        dataset.attrs["class_name"] = "RunInfo"
        dataset.attrs["scalar"] = True

        reader = HDF5Reader.__new__(HDF5Reader)
        reader.skip_unknown_attrs = True
        reader.build_classes = True
        built = {}
        reader.load_region_product(
            out_file, {"run_info": np.s_[0:1]}, built, "run_info"
        )
        assert built["run_info"].run == 1

        reader.build_classes = False
        raw = {}
        reader.load_region_product(out_file, {"run_info": np.s_[0:1]}, raw, "run_info")
        assert raw["run_info"] == {"run": 1, "subrun": 2, "event": 3}


def test_load_key_rejects_non_string_object_class(tmp_path):
    """Legacy object datasets require a string reconstruction class name."""
    path = tmp_path / "bad_object_class.h5"
    dtype = np.dtype([("id", np.int64)])

    with h5py.File(path, "w") as out_file:
        dataset = out_file.create_dataset(
            "objects", data=np.asarray([(1,)], dtype=dtype)
        )
        dataset.attrs["class_name"] = 3
        dataset.attrs["scalar"] = False
        event = {"objects": dataset.regionref[0:1]}
        reader = HDF5Reader.__new__(HDF5Reader)

        with pytest.raises(TypeError, match="string 'class_name'"):
            reader.load_region_product(out_file, event, {}, "objects")


def test_load_key_group_paths(tmp_path):
    """Grouped datasets should support both shared-element and per-element storage."""
    path = tmp_path / "groups.h5"

    with h5py.File(path, "w") as out_file:
        shared = out_file.create_group("shared")
        elements = shared.create_dataset(
            "elements", data=np.asarray([[1, 2], [3, 4]], dtype=np.int64)
        )
        shared_index = shared.create_dataset("index", (1,), dtype=h5py.regionref_dtype)
        shared_index[0] = elements.regionref[0:2]

        split = out_file.create_group("split")
        element_0 = split.create_dataset(
            "element_0", data=np.asarray([[1, 2]], dtype=np.int64)
        )
        element_1 = split.create_dataset(
            "element_1", data=np.asarray([[3, 4, 5]], dtype=np.int64)
        )
        split_index = split.create_dataset("index", (1, 2), dtype=h5py.regionref_dtype)
        split_index[0, 0] = element_0.regionref[0:1]
        split_index[0, 1] = element_1.regionref[0:1]

        reader = HDF5Reader.__new__(HDF5Reader)
        data = {}
        reader.load_region_product(out_file, {"shared": np.s_[0:1]}, data, "shared")
        reader.load_region_product(out_file, {"split": np.s_[0:1]}, data, "split")

        assert len(data["shared"]) == 1
        assert data["shared"][0].shape == (2, 2)
        assert len(data["split"]) == 2
        assert data["split"][1].shape == (1, 3)


def test_load_key_rejects_unknown_storage_kind():
    """Loading should reject objects that are neither datasets nor groups."""

    class DummyFile(dict):
        pass

    reader = HDF5Reader.__new__(HDF5Reader)
    data = {}
    with pytest.raises(ValueError, match="neither an HDF5 group nor dataset"):
        reader.load_region_product(
            DummyFile(bad=object()), {"bad": slice(None)}, data, "bad"
        )


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("many", [False, True])
@pytest.mark.parametrize("empty_first", [False, True])
def test_empty_particle_table_round_trip_collates(tmp_path, cache, many, empty_first):
    """Real cached empty/nonempty events must share a typed particle schema."""
    from spine.data import ClusterLabelData, Meta, ParticleLabel
    from spine.io.collate import CollateAll

    particle = ParticleLabel(particle=0, group=0, pid=2, shape=1)
    fields = {name: np.asarray([value]) for name, value in particle.as_dict().items()}
    full = ClusterLabelData(
        np.asarray([[1, 2, 3, 5.0, 0, 0]], dtype=np.float32), fields, Meta()
    )
    empty = ClusterLabelData(
        np.empty((0, 6), dtype=np.float32),
        {name: value[:0] for name, value in fields.items()},
        Meta(),
    )
    labels = [empty, full] if empty_first else [full, empty]
    data = {"index": np.arange(2), "clust_label_adapt": labels}
    path = str(tmp_path / "particles.h5")
    if cache:
        data.update(
            source_file_name=np.asarray(["source.root"] * 2),
            source_file_entry_index=np.arange(2),
            source_file_size=np.asarray([10, 10]),
            source_file_mtime_ns=np.asarray([20, 20]),
        )
        writer = HDF5ShardWriter(path, overwrite=True)
        try:
            writer.write_stage("segmentation", data, cfg={})
            writer.finalize_stage("segmentation")
        finally:
            writer.close()
        reader = HDF5ShardReader(stage="segmentation", file_keys=path)
    else:
        with HDF5Writer(path, format_version=2) as writer:
            writer(data, cfg={})
        reader = HDF5Reader(path)
    try:
        entries = reader.get_many([0, 1]) if many else [reader.get(i) for i in range(2)]
        restored = [entry["clust_label_adapt"] for entry in entries]
        full_table = restored[1 if empty_first else 0].particles
        empty_table = restored[0 if empty_first else 1].particles
        assert tuple(empty_table) == tuple(full_table)
        for name, values in full_table.items():
            assert empty_table[name].shape == (0, *values.shape[1:])
            assert empty_table[name].dtype == values.dtype
        result = CollateAll(data_keys={"clust_label_adapt": "cluster_label"})(entries)
        assert result["clust_label_adapt"].particles["particle"].counts.tolist() == (
            [0, 1] if empty_first else [1, 0]
        )
    finally:
        reader.close()


def _read_spawned_reader(reader, queue):
    """Exercise a reader passed by spawn after its parent has read an event."""
    clean = not (
        reader._file_handles
        or reader._product_handles
        or reader._product_object_handles
        or reader._handle_pid
    )
    entry = reader.get(0)
    queue.put((clean, int(entry["index"]), bool(reader._file_handles)))
    reader.close()


@pytest.mark.parametrize("format_version", [1, 2, "cache"])
def test_open_hdf5_reader_can_be_spawned(tmp_path, format_version):
    """Warm readers serialize without handles and reopen in spawned workers."""
    if format_version == "cache":
        path = tmp_path / "spawn_cache.h5"
        _write_cache_shard(path)
        reader = HDF5ShardReader("deghosting", str(path), build_classes=False)
    else:
        path = tmp_path / "spawn_events.h5"
        with HDF5Writer(
            str(path), overwrite=True, format_version=format_version
        ) as writer:
            writer({"index": np.array([0]), "tensor": [np.ones((2, 3))]}, cfg={})
        reader = HDF5Reader(str(path), build_classes=False)
    expected = reader.get(0)
    handles = dict(reader._file_handles)
    assert handles
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_read_spawned_reader, args=(reader, queue))
    try:
        process.start()
        assert queue.get(timeout=30) == (True, int(expected["index"]), True)
        process.join(timeout=30)
        assert process.exitcode == 0
        assert reader._file_handles == handles
        assert all(handle.id.valid for handle in handles.values())
        assert reader.get(0)["index"] == expected["index"]
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        queue.close()
        queue.join_thread()
        reader.close()


def test_hdf5_pickle_drops_product_handles_without_closing_parent(tmp_path):
    """Typed product and object caches are rebuilt after a pickle round trip."""
    path = tmp_path / "typed_spawn.h5"
    with HDF5Writer(str(path), overwrite=True, format_version=2) as writer:
        writer(
            {
                "index": np.array([0]),
                "run_info": [RunInfo(1, 2, 3)],
                "tensor": [np.ones((2, 3), dtype=np.float32)],
            },
            cfg={},
        )
    reader = HDF5Reader(str(path))
    first = reader.get(0)
    assert reader._file_handles and reader._product_handles
    assert reader._product_object_handles
    restored = pickle.loads(pickle.dumps(reader))
    try:
        assert restored._file_handles == {}
        assert restored._product_handles == {}
        assert restored._product_object_handles == {}
        assert restored._handle_pid is None
        assert restored._product_object_schemas == reader._product_object_schemas
        assert all(handle.id.valid for handle in reader._file_handles.values())
        other = restored.get(0)
        assert other["run_info"].run == first["run_info"].run
        np.testing.assert_array_equal(other["tensor"], first["tensor"])
        restored.close()
        np.testing.assert_array_equal(reader.get(0)["tensor"], first["tensor"])
    finally:
        reader.close()
        restored.close()
