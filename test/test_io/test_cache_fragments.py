"""Exercise the V2 fragment merger against a single-writer reference."""

import h5py
import numpy as np
import pytest

from spine.data import Particle
from spine.io.cache.backend.hdf5.merge import merge_fragments
from spine.io.write import CacheWriter


def _fragment(path, entries):
    """Write a private shard with variable-size object pools and jagged data."""
    writer = CacheWriter(
        path=str(path), stage="test", keys=["particles", "arrays", "label"]
    )
    data = {
        "index": np.asarray(entries),
        "source_file_name": ["raw.root"] * len(entries),
        "source_file_size": [42] * len(entries),
        "source_file_mtime_ns": [33] * len(entries),
        "source_file_entry_index": np.asarray(entries),
        "particles": [
            [
                Particle(
                    id=i,
                    creation_process=f"test{i}",
                    children_id=np.arange(i, dtype=np.int64),
                )
            ]
            for i in entries
        ],
        "arrays": [[np.ones((i, 2)), np.zeros((2, 2))] for i in entries],
        "label": [str(i) for i in entries],
    }
    writer(data, {})
    writer._writer.finalize()
    writer._writer.close()
    return next(writer.transaction.pending_path.glob("*.h5"))


def test_merge_v2_fragments(tmp_path):
    """Every stored dataset should agree with one uninterrupted write."""
    reference = _fragment(tmp_path, [0, 1, 3, 7])
    parts = [_fragment(tmp_path, entries) for entries in ([0, 1], [3], [7])]
    result = tmp_path / "output.h5"
    merge_fragments(parts, result, "test")
    with h5py.File(result) as actual, h5py.File(reference) as expected:

        def compare(name, item):
            """Compare nested offsets, compound rows, event IDs and values."""
            if isinstance(item, h5py.Dataset):
                assert actual[name].dtype == item.dtype
                assert actual[name].shape == item.shape
                assert actual[name][:].tobytes() == item[:].tobytes()

        expected.visititems(compare)


@pytest.mark.parametrize("error", ["order", "schema", "dataset"])
def test_invalid_fragments(tmp_path, error):
    """Reject overlapping axes and incompatible physical layouts."""
    parts = [
        _fragment(tmp_path, [0, 1]),
        _fragment(tmp_path, [1 if error == "order" else 2]),
    ]
    with h5py.File(parts[1], "r+") as shard:
        group = shard["stages/test/products/label"]
        if error == "schema":
            group.attrs["kind"] = "array"
        elif error == "dataset":
            del group["values"]
            group.create_dataset("values", data=np.arange(1))
    with pytest.raises(ValueError, match=error):
        merge_fragments(parts, tmp_path / "output.h5", "test")
