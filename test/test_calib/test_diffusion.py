"""Tests for voxel-integrated Gaussian charge transport."""

import numpy as np
import pytest
from scipy.special import erf

from spine.calib.diffusion import GaussianDiffusion
from spine.data import Meta


@pytest.fixture
def grid():
    return Meta(
        lower=np.zeros(3), upper=np.ones(3) * 9, size=np.ones(3), count=np.full(3, 9)
    )


def test_impulse(grid):
    xyz, q, weights = GaussianDiffusion([1, 0, 0])([[4, 4, 4]], [10], grid)
    np.testing.assert_array_equal(xyz[:, 0], np.arange(1, 8))
    np.testing.assert_allclose(q, q[::-1])
    assert q[3] == pytest.approx(10 * erf(0.5 / np.sqrt(2)) / erf(3 / np.sqrt(2)))
    np.testing.assert_allclose(weights.sum(axis=0), 1)


def test_edges_sources_and_threshold(grid):
    x = [[0, 0, 0], [1, 0, 0]]
    q = [2, 3]
    for expand in (True, False):
        xyz, values, weights = GaussianDiffusion(0.5, expand=expand)(
            x, q, grid, [[0, 0], [0, 1]]
        )
        np.testing.assert_allclose(weights.sum(axis=0), 1)
        assert values[xyz[:, 0] == 0].sum() == pytest.approx(2)
        assert values.sum() == pytest.approx(5)
        if not expand:
            np.testing.assert_allclose(values, q)
    xyz, values, weights = GaussianDiffusion(0, threshold=3)(x, q, grid)
    np.testing.assert_array_equal(xyz, [x[1]])
    np.testing.assert_array_equal(weights.toarray(), [[0, 1]])
    xyz, values, weights = GaussianDiffusion(0.3)(np.empty((0, 3)), [], grid)
    assert weights.shape == (0, 0)


@pytest.mark.parametrize(
    "kwargs", [dict(sigma=-1), dict(sigma=1, truncate=0), dict(sigma=0, threshold=-1)]
)
def test_bad_settings(kwargs):
    with pytest.raises(ValueError):
        GaussianDiffusion(**kwargs)


def test_chamber_boundary(monkeypatch, grid):
    """Cut links across a chamber boundary and renormalize each column."""
    from types import SimpleNamespace

    from spine.geo import GeoManager

    geo = SimpleNamespace(
        translate=lambda points, source, target: points,
        get_closest_tpc=lambda points: points[:, 0] >= 5,
    )
    monkeypatch.setattr(GeoManager, "_instance", geo)
    fixed = GaussianDiffusion([1, 0, 0], expand=False)
    _, q, _ = fixed([[4, 4, 4], [5, 4, 4]], [2, 3], grid)
    np.testing.assert_allclose(q, [2, 3])
    xyz, values, matrix = GaussianDiffusion([1, 0, 0])([[4, 4, 4]], [5], grid)
    assert np.all(xyz[:, 0] < 5)
    assert values.sum() == pytest.approx(5.0)
    assert np.all(matrix.getnnz(axis=1) > 0)


def test_threshold_after_accumulation(grid):
    """Two individually subthreshold contributions survive at their midpoint."""
    coords = np.array([[3, 4, 4], [5, 4, 4]])
    xyz, values, weights = GaussianDiffusion([1, 0, 0], threshold=0.47)(
        coords, [1, 1], grid
    )
    np.testing.assert_array_equal(xyz, [[4, 4, 4]])
    assert values[0] > 0.47
    assert np.all(weights.data < 0.47)


def test_invalid_inputs(grid):
    kernel = GaussianDiffusion(0.5)
    for coords, charge in (
        ([[1.5, 2, 2]], [1]),
        ([[2, 2, 2]], [-1]),
        ([[2, 2, 2]] * 2, [1, 1]),
    ):
        with pytest.raises(ValueError):
            kernel(coords, charge, grid)
    with pytest.raises(ValueError, match="source"):
        kernel([[1, 2, 3]], [1], grid, [])

    grid.size[0] = 0
    with pytest.raises(ValueError, match="grid"):
        kernel([[1, 2, 3]], [1], grid)


def test_normalize_after_threshold(grid):
    """Only rescale surviving sites, including their transport weights."""
    coords = np.array([[3, 4, 4], [5, 4, 4]])
    q = np.array([3.0, 7.0])
    opts = dict(sigma=[1, 0, 0], threshold=1.0)
    dest, raw, _ = GaussianDiffusion(**opts)(coords, q, grid)
    xyz, values, matrix = GaussianDiffusion(**opts, normalize=True)(coords, q, grid)
    assert 0 < raw.sum() < q.sum()
    np.testing.assert_array_equal(xyz, dest)
    np.testing.assert_allclose(values, raw * q.sum() / raw.sum())
    np.testing.assert_allclose(matrix @ q, values)
    assert values.sum() == pytest.approx(q.sum())


def test_normalization_empty_and_identity(grid):
    kernel = GaussianDiffusion(0, threshold=2, normalize=True)
    coords = [[0, 0, 0]]
    with pytest.raises(ValueError, match="Lower the threshold"):
        kernel(coords, [1], grid)
    assert kernel(coords, [0], grid)[1].size == 0
    assert kernel(np.empty((0, 3)), [], grid)[1].size == 0
    np.testing.assert_array_equal(kernel(coords, [2], grid)[1], [2])


@pytest.mark.parametrize("expand", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
def test_selected_transport(grid, expand, normalize):
    """Background neither rescues subthreshold signal nor participates in scaling."""
    xyz = np.array([[4, 4, 4], [5, 4, 4], [2, 4, 4]])
    q = np.array([10.0, 100.0, 0.1])
    selected = np.array([True, False, False])
    kernel = GaussianDiffusion(
        [1, 0, 0], threshold=3.0, expand=expand, normalize=normalize
    )
    dest, values, matrix = kernel(xyz, q, grid, selected=selected)
    weights = matrix.toarray()
    for i in (1, 2):
        match = (dest == xyz[i]).all(axis=1)
        np.testing.assert_array_equal(weights[:, i], match)
    np.testing.assert_allclose(matrix @ q, values)
    if normalize:
        assert values.sum() == pytest.approx(q.sum())
    if expand:
        assert values[dest[:, 0] == 5].item() == 100.0
        assert len(values) == 3
    else:
        assert values[dest[:, 0] == 5].item() > 100.0
    with pytest.raises(ValueError, match="Lower the threshold"):
        GaussianDiffusion(0, threshold=11.0, normalize=True)(
            xyz, q, grid, selected=selected
        )


def test_empty_and_full_selections(grid):
    kernel = GaussianDiffusion(0.5, threshold=1.0)
    args = (np.array([[2, 2, 2]]), [0.5], grid)
    assert kernel(*args, selected=[True])[1].size == 0
    assert kernel(*args, selected=[False])[1].tolist() == [0.5]
    with pytest.raises(ValueError, match="boolean"):
        kernel(*args, selected=[1])
