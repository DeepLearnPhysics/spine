"""Multiple-Coulomb-scattering energy and angular-resolution calculations."""

import numba as nb
import numpy as np

import spine.math as sm
from spine.constants import LAR_X0

from .energy_loss import step_energy_loss_lar

ANGLE_METHODS = {"cos": 0, "atan2": 1, "kahan": 2}


def mcs_fit(
    theta,
    M,
    dx,
    z=1,
    res_a=0.25,
    res_b=1.25,
    res_mixture=False,
    res_weight_ratio=0.5,
    res_scale_ratio=2.25,
    lower_bound=10.0,
    upper_bound=100000.0,
    return_invalid=False,
):
    """Finds the kinetic energy which best fits a set of scattering angles
    measured between successive segments along a particle track.

    Parameters
    ----------
    theta : np.ndarray
        (N) Vector of scattering angle at each step in radians
    M : float
        Particle mass in MeV/c^2
    dx : float
        Step length in cm
    z : int, default 1
        Impinging partile charge in multiples of electron charge
    res_a : float, default 0.25 rad*cm^res_b
        Parameter a in the a/dx^b which models the angular uncertainty
    res_b : float, default 1.25
        Parameter b in the a/dx^b which models the angular uncertainty
    res_mixture : bool, default False
        If `True`, a Rayleigh mixture is used to describe the angular resolution.
        Otherwise, a simple Rayleigh distribution is used
    res_weight_ratio : float, default 0.5
        When using a Rayleigh mixture, defines the weight ratio between components
    res_scale_ratio : float, default 2.25
        When using a Rayleigh mixture, defines the scale ratio between components
    lower_bound : float, default 10.
        Minimum allowed kinetic energy in MeV
    upper_bound : float, default 100000.
        Maximum allowed kinetic energy in MeV
    return_invalid : bool, default False
        If `True`, return the optimizer value even when the fit fails or
        saturates either fit bound. This reproduces the legacy behavior

    Returns
    -------
    float
        Best-fit kinetic energy in MeV, or ``NaN`` when the fit is invalid
        unless ``return_invalid`` is enabled
    """
    if (
        not np.isfinite(lower_bound)
        or not np.isfinite(upper_bound)
        or lower_bound < 0.0
        or lower_bound >= upper_bound
    ):
        raise ValueError("MCS fit bounds must be finite and satisfy 0 <= min < max.")

    # Optimize the initial kinetic energy given a set of angles
    args = (
        theta,
        M,
        dx,
        z,
        res_a,
        res_b,
        res_mixture,
        res_weight_ratio,
        res_scale_ratio,
    )
    value, success = _minimize_mcs(float(lower_bound), float(upper_bound), args)

    # A solution on either bound is not a finite MCS measurement. In
    # particular, an upper-bound solution occurs when the observed angles are
    # below the angular resolution floor and the likelihood never turns over.
    invalid = (
        not success
        or not np.isfinite(value)
        or abs(value - lower_bound) <= 1.0e-8 + 1.0e-5 * lower_bound
        or abs(value - upper_bound) <= 1.0e-8 + 1.0e-5 * upper_bound
    )
    if invalid and not return_invalid:
        return np.nan

    return float(value)


@nb.njit(cache=True)
def mcs_nll_lar(
    T0,
    theta,
    M,
    dx,
    z=1,
    res_a=0.25,
    res_b=1.25,
    res_mixture=False,
    res_weight_ratio=0.5,
    res_scale_ratio=2.25,
):
    """Computes the MCS negative log likelihood for a given list of segment
    angles and an initial momentum. This function checks the agreement between
    the scattering expection and the observed scattering at each step.

    Parameters
    ----------
    T0 : float
        Candidate particle kinetic energy in MeV
    theta : np.ndarray
        (N) Vector of scattering angle at each step in radians
    M : float
        Particle mass in MeV/c^2
    dx : float
        Step length in cm
    z : int, default 1
       Impinging partile charge in multiples of electron charge
    res_a : float, default 0.25 rad*cm^res_b
        Parameter a in the a/dx^b which models the angular uncertainty
    res_b : float, default 1.25
        Parameter b in the a/dx^b which models the angular uncertainty
    res_mixture : bool, default False
        If `True`, a Rayleigh mixture is used to describe the angular resolution.
        Otherwise, a simple Rayleigh distribution is used
    res_weight_ratio : float, default 0.5
        When using a Rayleigh mixture, defines the weight ratio between components
    res_scale_ratio : float, default 2.25
        When using a Rayleigh mixture, defines the scale ratio between components
    """
    # Compute the kinetic energy at each step
    assert len(theta), "Must provide angles to esimate the MCS loss"
    num_steps = len(theta)
    ke_array = step_energy_loss_lar(T0, M, dx, num_steps=num_steps)

    # If there are less steps than expected, T0 is too low
    if len(ke_array) < num_steps + 1:
        return np.inf

    # Convert the kinetic energy array to momenta
    mom_array = np.sqrt(ke_array**2 + 2 * M * ke_array)

    # Define each segment momentum as the geometric mean of its end points
    mom_steps = np.sqrt(mom_array[1:] * mom_array[:-1])

    # Get the expected scattering angle for each step
    theta0 = highland(mom_steps, M, dx, z)

    # Update the expected scattering angle to account for angular resolution
    res = res_a / dx**res_b

    # Compute the negative log likelihood
    if not res_mixture:
        # Add the resolution in quadrature
        theta0 = np.sqrt(theta0**2 + res**2)
        nll = np.sum(0.5 * (theta / theta0) ** 2 + 2 * np.log(theta0))

    else:
        # Add a mixture of resolutions
        res1, res2 = res, res * res_scale_ratio
        s1 = np.sqrt(theta0**2 + np.asarray(res1) ** 2)
        s2 = np.sqrt(theta0**2 + np.asarray(res2) ** 2)
        a = -2 * np.log(s1) - theta**2 / (2 * s1**2)
        b = -2 * np.log(s2) - theta**2 / (2 * s2**2)
        ll = np.logaddexp(a, np.log(res_weight_ratio) + b)
        nll = -np.sum(ll)

    return nll


@nb.njit(cache=True)
def _minimize_mcs(lower, upper, args, max_evals=500):
    """Minimize the MCS likelihood with a bounded Brent search.

    Keep the search and likelihood in compiled code. The step selection,
    stopping tolerance and evaluation limit follow SciPy's bounded scalar
    solver so that existing fit bounds and saturation cuts still apply.

    Parameters
    ----------
    lower, upper : float
        Kinetic energy bounds in MeV
    args : tuple
        Arguments to :func:`mcs_nll_lar` following the trial energy
    max_evals : int, default 500
        Maximum number of likelihood evaluations

    Returns
    -------
    float
        Best trial energy in MeV
    bool
        Whether the search converged without a NaN result
    """
    # Keep the best point x and two previous interpolation points w and v.
    golden = 0.5 * (3.0 - np.sqrt(5.0))
    x = w = v = lower + golden * (upper - lower)
    fx = fw = fv = mcs_nll_lar(x, *args)
    step = span = 0.0
    score = fx
    for _ in range(1, max_evals):
        mid = 0.5 * (lower + upper)
        tol = np.sqrt(2.2e-16) * abs(x) + 1.0e-5 / 3.0
        if abs(x - mid) <= 2 * tol - 0.5 * (upper - lower):
            return x, not (np.isnan(fx) or np.isnan(score))

        # Interpolate only when all three scores are finite. A track
        # that runs out of energy early has infinite negative log likelihood.
        interpolate = False
        if abs(span) > tol and np.isfinite(fx) and np.isfinite(fw) and np.isfinite(fv):
            a = (x - w) * (fx - fv)
            b = (x - v) * (fx - fw)
            p = (x - v) * b - (x - w) * a
            q = 2.0 * (b - a)
            if q > 0.0:
                p = -p
            q = abs(q)

            # Accept a short step inside the bracket, away from its edges.
            if abs(p) < abs(0.5 * q * span) and q * (lower - x) < p < q * (upper - x):
                interpolate = True
                span, step = step, p / q
                trial = x + step
                if trial - lower < 2 * tol or upper - trial < 2 * tol:
                    step = tol if mid >= x else -tol

        # Otherwise shrink the larger side by a golden-section step.
        if not interpolate:
            span = lower - x if x >= mid else upper - x
            step = golden * span

        # Avoid evaluating the same energy twice near convergence.
        trial = x + (max(step, tol) if step >= 0 else min(step, -tol))
        score = mcs_nll_lar(trial, *args)

        # Discard one side of the bracket and update the interpolation points.
        if score <= fx:
            if trial >= x:
                lower = x
            else:
                upper = x
            v, fv, w, fw, x, fx = w, fw, x, fx, trial, score
        else:
            if trial < x:
                lower = trial
            else:
                upper = trial
            if score <= fw or w == x:
                v, fv, w, fw = w, fw, trial, score
            elif score <= fv or v == x or v == w:
                v, fv = trial, score

    return x, False


@nb.njit(cache=True)
def highland(p, M, dx, z=1, X0=LAR_X0):
    """Highland scattering formula.

    Parameters
    ----------
    p : float
       Momentum in MeV/c
    M : float
       Impinging particle mass in MeV/c^2
    dx : float
        Step length in cm
    z : int, default 1
       Impinging partile charge in multiples of electron charge
    X0 : float, default LAR_X0
       Radiation length in the material of interest in cm

    Returns
    -------
    float
        Expected scattering angle in radians
    """
    # Highland formula
    beta = p / np.sqrt(p**2 + M**2)
    prefactor = 13.6 * z / beta / p

    return prefactor * (
        np.sqrt(dx / LAR_X0) * (1.0 + 0.038 * np.log(z**2 * dx / LAR_X0 / beta**2))
    )


@nb.njit(cache=True)
def mcs_angles(dirs, method=ANGLE_METHODS["atan2"], axis=None):
    """Compute successive angles based on a list of directions of segments.

    Parameters
    ----------
    dirs : np.ndarray
        (N, 3) Array of segments directions
    method : int, default 1
        Enumerated angle computation method
    axis : int, optional
        Axis with respect to which to orient a projected angle

    Returns
    -------
    np.ndarray
        (N - 1) Array of successive angles
    """
    if method == 0:
        return angles_cos(dirs, axis)
    elif method == 1:
        return angles_atan2(dirs, axis)
    elif method == 2:
        return angles_kahan(dirs, axis)
    else:
        raise ValueError("Angle measurement method not recognized")


@nb.njit(cache=True)
def mcs_angles_proj(dirs, method=ANGLE_METHODS["atan2"]):
    """Compute successive projected angles based on a list of directions of
    segments.

    Parameters
    ----------
    dirs : np.ndarray
        (N, 3) Array of segments directions
    method : int, default 1
        Enumerated angle computation method

    Returns
    -------
    np.ndarray
        (N - 1, 3) Array of successive angles (one per projection)
    """
    # Loop over axes to zero-out
    angles_proj = np.empty((len(dirs) - 1, 3), dtype=dirs.dtype)
    for axis in range(3):
        # Zero-out axis, normalize
        dirs_proj = np.copy(dirs)
        dirs_proj[:, axis] = 0.0
        dirs_proj /= sm.linalg.norm(dirs_proj, axis=1)[:, None]

        # Compute angles, provide a reference axis to return a signed angle
        angles_proj[:, axis] = mcs_angles(dirs_proj, method, axis=axis)

    return angles_proj


@nb.njit(cache=True)
def angles_cos(dirs, axis=None):
    """Compute successive angles based on a list of directions of segments using
    the simple cosine method (unstable near 0).

    Parameters
    ----------
    dirs : np.ndarray
        (N, 3) Array of segments directions
    axis : int, optional
        Axis with respect to which to orient a projected angle

    Returns
    -------
    np.ndarray
        (N - 1) Array of successive angles
    """
    cos = sm.sum(dirs[:-1] * dirs[1:], axis=1)
    angles = np.arccos(np.clip(cos, -1.0, 1.0))
    if axis is not None:
        signs = np.sign(np.cross(dirs[:-1], dirs[1:])[:, axis])
        angles *= signs

    return angles


@nb.njit(cache=True)
def angles_atan2(dirs, axis=None):
    """Compute successive angles based on a list of directions of segments using
    the atan2 method (with dot and cross products).

    Parameters
    ----------
    dirs : np.ndarray
        (N, 3) Array of segments directions
    axis : int, optional
        Axis with respect to which to orient a projected angle

    Returns
    -------
    np.ndarray
        (N - 1) Array of successive angles
    """
    cross = np.cross(dirs[:-1], dirs[1:])
    if axis is None:
        cross = sm.linalg.norm(cross, axis=1)
    else:
        cross = cross[:, axis]

    dot = sm.sum(dirs[:-1] * dirs[1:], axis=1)

    return np.arctan2(cross, dot)


@nb.njit(cache=True)
def angles_kahan(dirs, axis):
    """Compute successive angles based on a list of directions of segments using
    Kahan's half-angle trick.

    Parameters
    ----------
    dirs : np.ndarray
        (N, 3) Array of segments directions
    axis : int, optional
        Axis with respect to which to orient a projected angle

    Returns
    -------
    np.ndarray
        (N - 1) Array of successive angles
    """
    diff = sm.linalg.norm(dirs[1:] - dirs[:-1], axis=1)
    summ = sm.linalg.norm(dirs[1:] + dirs[:-1], axis=1)
    angles = 2 * np.arctan(diff / summ)
    if axis is not None:
        signs = np.sign(np.cross(dirs[:-1], dirs[1:])[:, axis])
        angles *= signs

    return angles


@nb.njit(cache=True)
def split_angles(theta):
    """Split 3D angles between vectors to two 2D projected angles.

    Parameters
    ----------
    theta : np.ndarray
        Array of 3D angles in [0, np.pi]

    Returns
    -------
    float
        Frist array of 2D angle in [-np.pi, np.pi]
    float
        Second array of 2D angle in [-np.pi, np.pi]
    """
    # Randomize the azimuthal angle
    phi = np.random.uniform(0, 2 * np.pi, len(theta))
    offset = (theta > np.pi / 2) * np.pi
    sign = (-1) ** (theta > np.pi / 2)

    # Project the 3D angle along the two planes
    radius = np.sin(theta)
    theta1 = offset + sign * np.arcsin(np.sin(phi) * radius)
    theta2 = offset + sign * np.arcsin(np.cos(phi) * radius)

    # If theta is over pi/2, must flip the angles
    return theta1, theta2
