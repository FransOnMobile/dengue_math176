"""Sum-of-Gaussians outbreak model, analytic/FD Jacobians, and verification."""

import numpy as np

# Default safety bounds on scaled model parameters to catch diverged steps cleanly
DEFAULT_SIGMA_MIN = 1e-3
DEFAULT_SIGMA_MAX = 50.0
DEFAULT_AMP_MAX = 1e3
DEFAULT_MU_BOUNDS = (-30.0, 90.0)


def predict_gaussians(t, x):
    """Evaluate constant baseline plus sum of k Gaussian peaks at times t.

    Parameter vector layout:
        x = [c, a_1, mu_1, sigma_1, ..., a_k, mu_k, sigma_k]
    """
    c = x[0]
    peaks = x[1:].reshape(-1, 3)
    y_hat = np.full_like(t, c, dtype=float)
    for a, mu, sigma in peaks:
        y_hat += a * np.exp(-0.5 * ((t - mu) / sigma) ** 2)
    return y_hat


def residual(t, y, x):
    """Residual vector r(x) = y_hat(t; x) - y(t)."""
    return predict_gaussians(t, x) - y


def analytic_jacobian(t, x):
    """Exact analytic Jacobian J(x) of r(x) with respect to c, a_j, mu_j, sigma_j."""
    peaks = x[1:].reshape(-1, 3)
    k = peaks.shape[0]
    n = len(t)

    J = np.zeros((n, 1 + 3 * k), dtype=float)
    J[:, 0] = 1.0

    for j, (a, mu, sigma) in enumerate(peaks):
        diff = t - mu
        g = np.exp(-0.5 * (diff / sigma) ** 2)
        J[:, 1 + 3 * j] = g
        J[:, 2 + 3 * j] = a * g * diff / (sigma ** 2)
        J[:, 3 + 3 * j] = a * g * (diff ** 2) / (sigma ** 3)

    return J


def residual_and_jacobian(t, y, x):
    """Compute both residual vector r(x) and exact analytic Jacobian J(x)."""
    c = x[0]
    peaks = x[1:].reshape(-1, 3)
    k = peaks.shape[0]
    n = len(t)

    y_hat = np.full(n, c, dtype=float)
    J = np.zeros((n, 1 + 3 * k), dtype=float)
    J[:, 0] = 1.0

    for j, (a, mu, sigma) in enumerate(peaks):
        diff = t - mu
        g = np.exp(-0.5 * (diff / sigma) ** 2)
        y_hat += a * g
        J[:, 1 + 3 * j] = g
        J[:, 2 + 3 * j] = a * g * diff / (sigma ** 2)
        J[:, 3 + 3 * j] = a * g * (diff ** 2) / (sigma ** 3)

    return y_hat - y, J


def finite_diff_jacobian(t, y, x, h=None, method="forward"):
    """Approximate the Jacobian using forward or central finite differences.

    Parameters
    ----------
    t, y : np.ndarray
        Time indices and scaled observations.
    x : np.ndarray
        Current parameter vector.
    h : float or None
        Step size. Defaults to sqrt(eps) for forward differences and eps**(1/3)
        for central differences.
    method : {"forward", "central"}
        Finite-difference scheme.
    """
    eps_mach = np.finfo(float).eps
    if h is None:
        h = np.sqrt(eps_mach) if method == "forward" else eps_mach ** (1.0 / 3.0)

    n = len(t)
    p = len(x)
    J_fd = np.zeros((n, p), dtype=float)

    if method == "forward":
        r0 = residual(t, y, x)
        for j in range(p):
            step = np.zeros(p, dtype=float)
            step[j] = h
            r_plus = residual(t, y, x + step)
            J_fd[:, j] = (r_plus - r0) / h
    elif method == "central":
        for j in range(p):
            step = np.zeros(p, dtype=float)
            step[j] = h
            r_plus = residual(t, y, x + step)
            r_minus = residual(t, y, x - step)
            J_fd[:, j] = (r_plus - r_minus) / (2.0 * h)
    else:
        raise ValueError(f"Unknown finite-difference method: '{method}'")

    return J_fd


def verify_jacobian(t, y, x, h=1e-6, tol=1e-6):
    """Compare analytic Jacobian against central finite differences (2-norm error)."""
    J_exact = analytic_jacobian(t, x)
    J_central = finite_diff_jacobian(t, y, x, h=h, method="central")
    rel_err_2 = float(
        np.linalg.norm(J_central - J_exact, ord=2)
        / np.linalg.norm(J_exact, ord=2)
    )
    max_abs_err = float(np.max(np.abs(J_central - J_exact)))
    passed = rel_err_2 < tol
    return {
        "passed": passed,
        "rel_error_2norm": rel_err_2,
        "max_abs_error": max_abs_err,
        "h": h,
        "tol": tol,
    }


def check_valid_params(
    x,
    sigma_min=DEFAULT_SIGMA_MIN,
    sigma_max=DEFAULT_SIGMA_MAX,
    amp_max=DEFAULT_AMP_MAX,
    mu_bounds=DEFAULT_MU_BOUNDS,
):
    """Return (is_valid, reason) so solvers stop cleanly on invalid steps."""
    if not np.all(np.isfinite(x)):
        return False, "non-finite parameters"
    if abs(x[0]) > amp_max:
        return False, "baseline overflow"
    peaks = x[1:].reshape(-1, 3)
    if np.any(peaks[:, 2] <= sigma_min):
        return False, "non-positive or near-zero width"
    if np.any(peaks[:, 2] > sigma_max):
        return False, "runaway peak width"
    if np.any(np.abs(peaks[:, 0]) > amp_max):
        return False, "amplitude overflow"
    if np.any(peaks[:, 1] < mu_bounds[0]) or np.any(peaks[:, 1] > mu_bounds[1]):
        return False, "peak center out of bounds"
    return True, ""


def compute_case_metrics(t, y_raw, scale, x):
    """Convert scaled predictions back to actual cases and compute RMSE and MAE."""
    y_pred = predict_gaussians(t, x) * scale
    err = y_pred - y_raw
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    return y_pred, err, rmse, mae
