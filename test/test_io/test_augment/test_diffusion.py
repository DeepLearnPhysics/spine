"""Charge and truth propagation on an expanded voxel domain."""

import numpy as np
import pytest

from spine.data import ClusterLabelData, TensorData
from spine.io.augment import AugmentManager

from .helpers import make_meta


def event():
    coords = np.array([[1, 2, 2], [3, 2, 2], [2, 1, 2]])
    return dict(
        meta=make_meta(upper=(5, 5, 5)),
        data=TensorData(np.array([3.0, 3.0, 5.0]), coords=coords),
        clust_label=ClusterLabelData(
            coords=coords[::-1],
            features=np.array([[5.0, 9, 1], [3.0, 8, 0], [3.0, 8, 0]]),
            particles={"pid": np.array([4, 2])},
        ),
        seg_label=TensorData(np.array([1, 1, 0]), coords=coords),
        energy_label=TensorData(np.array([[6.0], [6.0], [10.0]]), coords=coords),
        sources=TensorData(np.zeros((3, 2))),
    )


def test_dominant_particle():
    data = event()
    original = data["clust_label"]
    out = AugmentManager(diffusion=dict(sigma=0.5))(data)
    image = out["data"]
    assert len(image) > 3
    np.testing.assert_allclose(image.features.sum(), 11)
    np.testing.assert_allclose(out["energy_label"].features[:, 0], 2 * image.features)
    np.testing.assert_allclose(out["clust_label"].values, image.features)
    assert len(out["sources"]) == len(image)
    for key in ("clust_label", "seg_label", "energy_label"):
        np.testing.assert_array_equal(out[key].coords, image.coords)
    center = (image.coords == [2, 2, 2]).all(axis=1)
    assert out["clust_label"].particle_indexes[center].tolist() == [0]
    assert out["seg_label"].features[center].tolist() == [1]
    assert len(original) == 3


def test_sampling(monkeypatch):
    monkeypatch.setattr(np.random, "random", lambda: 0.5)
    out = AugmentManager(diffusion=dict(sigma=0, sigma_max=1))(event())
    ref = AugmentManager(diffusion=dict(sigma=0.5))(event())
    np.testing.assert_allclose(out["data"].features, ref["data"].features)
    assert len(AugmentManager(diffusion=dict(sigma=1, p=0))(event())["data"]) == 3
    with pytest.raises(ValueError, match="sigma_max"):
        AugmentManager(diffusion=dict(sigma=1, sigma_max=0.5))


def test_compact_ghost_labels_and_no_truth():
    """Ghost winners have no compact label and truth never changes charge."""
    from spine.constants import GHOST_SHP

    data = event()
    data["seg_label"].features[2] = GHOST_SHP
    data["clust_label"].data = data["clust_label"].data[1:]
    image = data["data"]
    augment = AugmentManager(diffusion=dict(sigma=0.5))
    result = augment(data)
    valid = result["seg_label"].features < GHOST_SHP
    assert 0 < valid.sum() < len(valid)
    np.testing.assert_array_equal(
        result["seg_label"].coords[valid], result["clust_label"].coords
    )
    plain = augment({"meta": data["meta"], "data": image})
    np.testing.assert_allclose(plain["data"].features, result["data"].features)


def test_augmentation_rejects_misalignment():
    data = event()
    data["seg_label"].coords = data["data"].coords + 1
    with pytest.raises(ValueError, match="Missing seg_label"):
        AugmentManager(diffusion=dict(sigma=0.1))(data)
    data = event()
    data["data"].features = np.ones((3, 8))
    with pytest.raises(ValueError, match="single charge"):
        AugmentManager(diffusion=dict(sigma=0.1))(data)


def test_feature_only_labels():
    """Column-only supervision follows the charge image row order."""
    data = event()
    del data["clust_label"]
    data["seg_label"] = TensorData(np.array([1, 1, 0]))
    data["charge_label"] = TensorData(data["data"].features.copy())
    out = AugmentManager(diffusion=dict(sigma=0.5))(data)
    assert len(out["seg_label"]) == len(out["data"])
    np.testing.assert_allclose(out["data"].features, out["charge_label"].features)


def test_invalid_products():
    with pytest.raises(ValueError, match="probability"):
        AugmentManager(diffusion=dict(sigma=0.1, p=2))
    augment = AugmentManager(diffusion=dict(sigma=0.5))
    data = event()
    data["seg_label"] = TensorData(np.array([1, 1]))
    with pytest.raises(ValueError, match="align"):
        augment(data)
    data = event()
    data["seg_label"].features[0] = 5
    with pytest.raises(ValueError, match="non-ghost"):
        augment(data)
    data = event()
    data["seg_label"].coords = np.ones((3, 3))
    with pytest.raises(ValueError, match="unique label"):
        augment(data)
    data = event()
    data["sources"] = TensorData(np.zeros((3, 2)), coords=data["data"].coords[::-1])
    with pytest.raises(ValueError, match="Detector sources"):
        augment(data)
    data = event()
    data["data"].features = np.ones(3, dtype=int)
    with pytest.raises(ValueError, match="floating-point"):
        augment(data)


def test_normalize_sampled_width(monkeypatch):
    monkeypatch.setattr(np.random, "random", lambda: 0.5)
    out = AugmentManager(
        diffusion=dict(sigma=0, sigma_max=1, threshold=0.5, normalize=True)
    )(event())
    q = out["data"].features
    assert q.sum() == pytest.approx(11.0)
    np.testing.assert_allclose(out["clust_label"].values, q)
    np.testing.assert_allclose(out["energy_label"].features[:, 0], 2 * q)


def test_truth_selection_with_reordered_labels():
    """Unassigned input retains its own charge even at a mixed destination."""
    data = event()
    data["clust_label"].data[0, -1] = -1
    data["data"].features[2] = 0.01
    out = AugmentManager(
        diffusion=dict(selection="truth", sigma=0.5, threshold=0.7, normalize=True)
    )(data)
    image = out["data"]
    assert len(image) == 3
    assert image.features[
        (image.coords == [2, 1, 2]).all(axis=1)
    ].item() == pytest.approx(0.01)
    assert image.features.sum() == pytest.approx(6.01)
    with pytest.raises(ValueError, match="particle information"):
        AugmentManager(diffusion=dict(selection="truth", sigma=0.5))(
            {"data": image, "meta": data["meta"]}
        )
    with pytest.raises(ValueError, match="VariationSelection"):
        AugmentManager(diffusion=dict(selection="unknown", sigma=0.5))
