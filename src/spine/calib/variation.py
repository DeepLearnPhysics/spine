"""Charge response variations conditioned on local ionization density."""

from __future__ import annotations

from typing import Any

import numpy as np

from spine.constants import PROT_PID
from spine.physics.dqdx import get_local_dqdx

from .function import CalibrationFunction
from .recombination import RecombinationCalibrator

__all__ = ["ChargeVariation"]


def _model(config: dict[str, Any]) -> RecombinationCalibrator:
    """Reject misspelled model parameters before they reach tracking kwargs."""
    allowed = {
        "model",
        "efield",
        "birks_a",
        "birks_k",
        "mbox_alpha",
        "mbox_beta",
        "mbox_ell_r",
    }
    if config.keys() - allowed or "efield" not in config:
        raise ValueError(f"Invalid recombination configuration: {config}")
    for key, value in config.items():
        if key != "model" and not 0 < value < np.inf:
            raise ValueError(f"Invalid recombination parameter: {key}")
    # Only the absolute drift cosine enters the model. The caller supplies
    # the actual chamber direction when evaluating each point cloud.
    return RecombinationCalibrator(drift_dir=np.array([1.0, 0.0, 0.0]), **config)


class ChargeVariation:
    """Compute multiplicative charge scales on a single TPC point cloud."""

    def __init__(
        self,
        nominal: dict[str, Any] | None = None,
        default: dict[str, Any] | None = None,
        proton: dict[str, Any] | None = None,
        radius: float = 0.52,
    ) -> None:
        """Configure the nominal model and independent response changes.

        Parameters
        ----------
        nominal : dict, optional
            Nominal recombination parameters including the field in kV/cm.
        default, proton : dict, optional
            Each specifies one of ``recombination`` (nominal parameter
            overrides), ``response_func`` (scale versus electrons/cm) or
            ``scale`` (constant). An omitted default leaves charge unchanged.
            An omitted proton block uses the default for all particles.
        radius : float, default 0.52
            Neighborhood radius in cm.
        """
        self.radius = radius
        self.nominal = None if nominal is None else _model(nominal)
        self.responses = {}
        for name, cfg in (("default", default), ("proton", proton)):
            if cfg is None:
                continue
            if len(cfg) != 1:
                raise ValueError("Provide one response per particle category.")
            if "recombination" in cfg and nominal is not None:
                response = _model({**nominal, **cfg["recombination"]})
            elif "response_func" in cfg:
                response = CalibrationFunction(cfg["response_func"])
            elif "scale" in cfg and 0 < cfg["scale"] < np.inf:
                response = float(cfg["scale"])
            else:
                raise ValueError(
                    "Expected a positive scale, response_func or recombination with a nominal model."
                )
            self.responses[name] = response
        if not self.responses:
            raise ValueError("Provide a default or proton response.")

    def scales(
        self,
        points: np.ndarray,
        electrons: np.ndarray,
        drift_dir: np.ndarray,
        voxel_size: float,
        particle_ids: np.ndarray | None = None,
        pids: np.ndarray | None = None,
        selected: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return one factor per input voxel, leaving unresolved rows unchanged.

        Parameters
        ----------
        points, electrons : np.ndarray
            Voxel centers in cm and corrected charges in electrons.
        drift_dir : np.ndarray
            Unit vector along the chamber drift field.
        voxel_size : float
            Voxel pitch in cm.
        particle_ids, pids : np.ndarray, optional
            Per-voxel particle indexes and SPINE particle types.
        selected : np.ndarray, optional
            Boolean mask of eligible response targets. The full point
            cloud remains available for the local density estimate.
        """
        if "proton" in self.responses and pids is None:
            raise ValueError("Proton variations require particle PID labels.")
        dqdx, axes, _ = get_local_dqdx(
            points, electrons, particle_ids, self.radius, voxel_size
        )
        valid = (electrons > 0) & (dqdx > 0) & np.isfinite(dqdx)
        if selected is not None:
            valid &= selected
        protons = (
            (pids == PROT_PID)
            if "proton" in self.responses
            else np.zeros(len(points), dtype=bool)
        )
        factors = np.ones(len(points))
        for name, response in self.responses.items():
            mask = valid & (protons if name == "proton" else ~protons)
            if not np.any(mask):
                continue
            charge = dqdx[mask]
            if isinstance(response, RecombinationCalibrator):
                assert self.nominal is not None
                cosine = np.clip(np.abs(axes[mask] @ drift_dir), 0.0, 1.0)
                # Invert and re-quench at fixed local energy loss. Very dense
                # overlaps can fall outside the domain of the nominal inverse.
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    dedx = charge * self.nominal.inv_recombination_factor(
                        charge, cosine
                    )
                    ratio = response.recombination_factor(
                        dedx, cosine
                    ) / self.nominal.recombination_factor(dedx, cosine)
                ok = (dedx > 0) & np.isfinite(dedx) & (ratio > 0) & np.isfinite(ratio)
                factors[mask] = np.where(ok, ratio, 1.0)
            elif isinstance(response, CalibrationFunction):
                factors[mask] = response(charge)
            else:
                factors[mask] = response
        if not np.all(np.isfinite(factors) & (factors > 0)):
            raise ValueError("Charge scales must be finite and positive.")
        return factors
