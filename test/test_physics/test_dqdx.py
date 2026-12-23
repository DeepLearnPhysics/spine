"""Local charge density and finite voxel extent."""

import numpy as np
import pytest

from spine.physics.dqdx import get_local_dqdx


def test_uniform_track_includes_endpoints():
    """Each point on this axis-aligned track contributes a full voxel pitch."""
    points = np.zeros((6, 3))
    points[:, 1] = np.arange(6) * 0.3
    density, axes, matched = get_local_dqdx(points, np.full(6, 3.0))
    np.testing.assert_allclose(density, 10.0)
    np.testing.assert_allclose(abs(axes[:, 1]), 1.0)
    assert not matched.any()


def test_particle_neighborhood_fallback():
    """Unassigned points cannot form a group based on a shared invalid ID."""
    points = np.zeros((5, 3))
    points[:, 0] = [0, 0.3, 0.6, 0.9, 3.0]
    charge = np.array([1.0, 1.0, 10.0, 20.0, 2.0])
    density, axes, matched = get_local_dqdx(points, charge, [7, 7, -1, -1, 9])
    np.testing.assert_array_equal(matched, [True, True, False, False, False])
    np.testing.assert_allclose(density[:4], [2 / 0.6, 2 / 0.6, 31 / 0.9, 30 / 0.6])
    assert np.isnan(density[4]) and np.isnan(axes[4]).all()
    # A positive but isolated particle ID also falls back to all neighbors.
    other, _, _ = get_local_dqdx(points, charge, [7, 7, 8, 9, 10])
    np.testing.assert_allclose(other, density)


def test_diagonal_and_unresolved_neighborhoods():
    """The pitch correction depends on orientation. Symmetric axes are invalid."""
    points = np.array([[0.0, 0.0, 0.0], [0.3, 0.3, 0.3]])
    density, _, _ = get_local_dqdx(points, np.ones(2))
    np.testing.assert_allclose(density, 2 / (0.3 * np.sqrt(3) + 0.3 / np.sqrt(3)))
    square = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]) * 0.3
    assert np.isnan(get_local_dqdx(square, np.ones(4))[0]).all()
    assert get_local_dqdx(points[:0], np.empty(0))[0].size == 0


def test_density_input_contract():
    points = np.zeros((2, 3))
    with pytest.raises(ValueError, match="points"):
        get_local_dqdx(points, np.zeros(1))
    with pytest.raises(ValueError, match="positive"):
        get_local_dqdx(points, np.ones(2), radius=0)
    with pytest.raises(ValueError, match="particle"):
        get_local_dqdx(points, np.ones(2), [1])
