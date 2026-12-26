"""Local recombination variations at fixed ionization density."""

import numpy as np
import pytest

from spine.calib.recombination import RecombinationCalibrator
from spine.calib.variation import ChargeVariation
from spine.constants import LAR_WION, PROT_PID

DRIFT = np.array([1.0, 0.0, 0.0])
POINTS = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.6, 0.0, 0.0], [0.9, 0.0, 0.0]])


@pytest.mark.parametrize(
    "model,change",
    [
        ("birks", {"birks_k": 0.05}),
        ("mbox", {"mbox_alpha": 0.91}),
        ("mbox_ell", {"mbox_ell_r": 1.4}),
    ],
)
def test_local_variation_matches_forward_model(model, change):
    """Compute the simulated charge independently at a fixed 10 MeV/cm."""
    nominal = dict(model=model, efield=0.5)

    def forward(config):
        response = RecombinationCalibrator(drift_dir=DRIFT, **config)
        return 10 * 0.3 * response.recombination_factor(10.0, 1.0) / LAR_WION

    charge = np.full(4, forward(nominal))
    varied = ChargeVariation(nominal=nominal, default={"recombination": change})
    np.testing.assert_allclose(
        charge * varied.scales(POINTS, charge, DRIFT, 0.3),
        forward({**nominal, **change}),
    )
    identity = ChargeVariation(nominal=nominal, default={"recombination": {}})
    np.testing.assert_array_equal(
        identity.scales(POINTS, charge, DRIFT, 0.3), np.ones(4)
    )


def test_independent_response_functions():
    variation = ChargeVariation(
        default={"response_func": "1+x/100"}, proton={"scale": 0.8}
    )
    pids = np.array([PROT_PID, PROT_PID, 2, -1])
    q = np.full(4, 3.0)
    np.testing.assert_allclose(
        variation.scales(POINTS, q, DRIFT, 0.3, pids=pids), [0.8, 0.8, 1.1, 1.1]
    )
    with pytest.raises(ValueError, match="PID"):
        variation.scales(POINTS, q, DRIFT, 0.3)
    with pytest.raises(ValueError, match="positive"):
        ChargeVariation(default={"response_func": "-x"}).scales(POINTS, q, DRIFT, 0.3)


def test_invalid_density_keeps_charge():
    variation = ChargeVariation(
        nominal={"efield": 0.5}, default={"recombination": {"mbox_beta": 0.21}}
    )
    for q in (np.zeros(4), np.full(4, 1e15)):
        np.testing.assert_array_equal(
            variation.scales(POINTS, q, DRIFT, 0.3), np.ones(4)
        )
    np.testing.assert_array_equal(
        variation.scales(POINTS[:1], np.ones(1), DRIFT, 0.3), [1.0]
    )


@pytest.mark.parametrize(
    "cfg",
    [
        {},
        {"default": {"scale": 0}},
        {"default": {"response_func": "x", "scale": 1}},
        {"default": {"recombination": {}}},
        {"nominal": {"efield": 0}},
        {"nominal": {"efield": 0.5, "typo": 1}},
    ],
)
def test_invalid_config(cfg):
    with pytest.raises(ValueError):
        ChargeVariation(**cfg)
