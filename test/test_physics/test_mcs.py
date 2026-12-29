import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import spine.physics.mcs as mcs_mod
from spine.physics.mcs import (
    angles_atan2,
    angles_cos,
    angles_kahan,
    highland,
    mcs_angles,
    mcs_angles_proj,
    mcs_fit,
    mcs_nll_lar,
    split_angles,
)


def test_mcs_fit_rejects_resolution_floor_solution():
    """Angles below resolution must not become the arbitrary upper bound."""
    theta = np.zeros(4, dtype=np.float64)

    assert np.isnan(mcs_fit(theta, 105.658, 5.0))
    assert mcs_fit(theta, 105.658, 5.0, return_invalid=True) > 99999.0


@pytest.mark.parametrize(
    "result",
    [
        (10.0, True),
        (100000.0, True),
        (100.0, False),
        (np.nan, True),
    ],
)
def test_mcs_fit_rejects_invalid_optimizer_results(monkeypatch, result):
    monkeypatch.setattr(mcs_mod, "_minimize_mcs", lambda *args, **kwargs: result)

    assert np.isnan(mcs_fit(np.array([0.1]), 105.658, 5.0))


def test_mcs_fit_can_return_invalid_optimizer_result(monkeypatch):
    result = (100000.0, True)
    monkeypatch.setattr(mcs_mod, "_minimize_mcs", lambda *args, **kwargs: result)

    assert mcs_fit(np.array([0.1]), 105.658, 5.0, return_invalid=True) == pytest.approx(
        100000.0
    )


@pytest.mark.parametrize("bounds", [(-1.0, 10.0), (10.0, 10.0), (10.0, np.inf)])
def test_mcs_fit_validates_bounds(bounds):
    with pytest.raises(ValueError, match="fit bounds"):
        mcs_fit(
            np.array([0.1]), 105.658, 5.0, lower_bound=bounds[0], upper_bound=bounds[1]
        )


@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mcs_fit_matches_scipy(mixture, dtype):
    """Preserve the bounded optimizer for finite and range-limited tracks."""
    rng = np.random.default_rng(42)
    for n, mass, bounds in (
        (1, 105.658, (10.0, 100000.0)),
        (8, 139.57, (0.0, 2000.0)),
        (15, 938.27, (10.0, 200.0)),
        (24, 105.658, (100.0, 3000.0)),
    ):
        angles = rng.exponential(0.12, n).astype(dtype)
        args = (angles, mass, 5.0, 1, 0.25, 1.25, mixture, 0.5, 2.25)
        with np.errstate(invalid="ignore", divide="ignore"):
            ref = minimize_scalar(mcs_nll_lar, bounds=bounds, args=args)
            value, success = mcs_mod._minimize_mcs(*bounds, args)

        assert success == ref.success
        assert value == pytest.approx(ref.x, rel=1e-12)


def test_mcs_search_reports_failure():
    """Keep the last estimate when the evaluation budget is exhausted."""
    args = (np.array([0.1]), 105.658, 5.0)
    value, success = mcs_mod._minimize_mcs(10.0, 1000.0, args, max_evals=2)
    assert 10.0 < value < 1000.0
    assert not success
    assert np.isnan(mcs_fit(np.array([np.nan]), 105.658, 5.0))


def test_mcs_likelihood_and_scattering_helpers():
    """MCS likelihoods should cover resolution models and exhausted tracks."""
    theta = np.array([0.05, 0.1], dtype=np.float64)
    assert np.isfinite(mcs_nll_lar(500.0, theta, 105.658, 5.0))
    assert np.isfinite(mcs_nll_lar(500.0, theta, 105.658, 5.0, res_mixture=True))
    assert np.isinf(mcs_nll_lar(0.01, theta, 105.658, 100.0))
    with pytest.raises(AssertionError, match="angles"):
        mcs_nll_lar(500.0, np.empty(0), 105.658, 5.0)

    assert np.all(np.asarray(highland(np.array([100.0, 200.0]), 105.658, 5.0)) > 0)


def test_mcs_angle_methods_and_projections():
    """All stable angle implementations should support signed projections."""
    dirs = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float64) / np.sqrt(2.0)
    for method in range(3):
        assert mcs_angles(dirs, method).shape == (2,)
        assert mcs_angles(dirs, method, axis=2).shape == (2,)
    with pytest.raises(ValueError, match="not recognized"):
        mcs_angles(dirs, 99)

    assert mcs_angles_proj(dirs, 0).shape == (2, 3)
    assert angles_cos(dirs).shape == (2,)
    assert angles_cos(dirs, 2).shape == (2,)
    assert angles_atan2(dirs).shape == (2,)
    assert angles_atan2(dirs, 2).shape == (2,)
    assert angles_kahan(dirs, None).shape == (2,)
    assert angles_kahan(dirs, 2).shape == (2,)
    left, right = split_angles(np.array([0.2, 2.0]))
    assert left.shape == right.shape == (2,)
