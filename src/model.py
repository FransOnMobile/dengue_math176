"""8-parameter 3D multiplicative Gaussian weather model, Jacobians, and 3D linear QR baseline."""

import numpy as np

# Safety bounds on parameters to catch diverged steps cleanly for both standardized & raw inputs
DEFAULT_SIGMA_MIN = 1e-8
DEFAULT_SIGMA_MAX = 1e5
DEFAULT_AMP_MAX = 1e6
DEFAULT_CENTER_MAX = 1e5


def predict_weather_gaussian(X, x):
    """Evaluate 3D multiplicative Gaussian sweet-spot model on m x 3 matrix X = [T, H, R].

    Parameter vector layout (8 parameters):
        x = [c, A, T_opt, sigma_T, H_opt, sigma_H, R_opt, sigma_R]
    """
    c, A, T_opt, s_T, H_opt, s_H, R_opt, s_R = x
    z_T = (X[:, 0] - T_opt) / s_T
    z_H = (X[:, 1] - H_opt) / s_H
    z_R = (X[:, 2] - R_opt) / s_R
    exponent = np.maximum(-0.5 * (z_T ** 2 + z_H ** 2 + z_R ** 2), -700.0)
    return c + A * np.exp(exponent)


def residual(X, y, x):
    """Residual vector r(x) = y_hat(X; x) - y."""
    return predict_weather_gaussian(X, x) - y


def analytic_jacobian(X, x):
    """Exact m x 8 analytic Jacobian J(x) of r(x) with respect to all 8 parameters."""
    _, A, T_opt, s_T, H_opt, s_H, R_opt, s_R = x
    dT = X[:, 0] - T_opt
    dH = X[:, 1] - H_opt
    dR = X[:, 2] - R_opt

    exponent = np.maximum(
        -0.5 * ((dT / s_T) ** 2 + (dH / s_H) ** 2 + (dR / s_R) ** 2),
        -700.0,
    )
    g = np.exp(exponent)

    J = np.empty((X.shape[0], 8), dtype=float)
    J[:, 0] = 1.0
    J[:, 1] = g
    J[:, 2] = A * g * dT / (s_T ** 2)
    J[:, 3] = A * g * (dT ** 2) / (s_T ** 3)
    J[:, 4] = A * g * dH / (s_H ** 2)
    J[:, 5] = A * g * (dH ** 2) / (s_H ** 3)
    J[:, 6] = A * g * dR / (s_R ** 2)
    J[:, 7] = A * g * (dR ** 2) / (s_R ** 3)
    return J


def residual_and_jacobian(X, y, x):
    """Compute both residual vector r(x) and exact m x 8 analytic Jacobian J(x)."""
    c, A, T_opt, s_T, H_opt, s_H, R_opt, s_R = x
    dT = X[:, 0] - T_opt
    dH = X[:, 1] - H_opt
    dR = X[:, 2] - R_opt

    exponent = np.maximum(
        -0.5 * ((dT / s_T) ** 2 + (dH / s_H) ** 2 + (dR / s_R) ** 2),
        -700.0,
    )
    g = np.exp(exponent)
    r = (c + A * g) - y

    J = np.empty((X.shape[0], 8), dtype=float)
    J[:, 0] = 1.0
    J[:, 1] = g
    J[:, 2] = A * g * dT / (s_T ** 2)
    J[:, 3] = A * g * (dT ** 2) / (s_T ** 3)
    J[:, 4] = A * g * dH / (s_H ** 2)
    J[:, 5] = A * g * (dH ** 2) / (s_H ** 3)
    J[:, 6] = A * g * dR / (s_R ** 2)
    J[:, 7] = A * g * (dR ** 2) / (s_R ** 3)
    return r, J


def finite_diff_jacobian(X, y, x, h=None, method="forward"):
    """Approximate the m x 8 Jacobian using forward or central finite differences."""
    eps_mach = np.finfo(float).eps
    if h is None:
        h = np.sqrt(eps_mach) if method == "forward" else eps_mach ** (1.0 / 3.0)

    m = X.shape[0]
    p = len(x)
    J_fd = np.zeros((m, p), dtype=float)

    if method == "forward":
        r0 = residual(X, y, x)
        for j in range(p):
            step = np.zeros(p, dtype=float)
            step[j] = h
            r_plus = residual(X, y, x + step)
            J_fd[:, j] = (r_plus - r0) / h
    elif method == "central":
        for j in range(p):
            step = np.zeros(p, dtype=float)
            step[j] = h
            r_plus = residual(X, y, x + step)
            r_minus = residual(X, y, x - step)
            J_fd[:, j] = (r_plus - r_minus) / (2.0 * h)
    else:
        raise ValueError(f"Unknown finite-difference method: '{method}'")

    return J_fd


def verify_jacobian(X, y, x, h=1e-6, tol=1e-6):
    """Compare analytic Jacobian against central finite differences (2-norm relative error)."""
    J_exact = analytic_jacobian(X, x)
    J_central = finite_diff_jacobian(X, y, x, h=h, method="central")
    rel_err_2 = float(
        np.linalg.norm(J_central - J_exact, ord=2)
        / np.linalg.norm(J_exact, ord=2)
    )
    max_abs_err = float(np.max(np.abs(J_central - J_exact)))
    return {
        "passed": rel_err_2 < tol,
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
    center_max=DEFAULT_CENTER_MAX,
):
    """Return (is_valid, reason) so solvers stop cleanly on invalid steps."""
    if not np.all(np.isfinite(x)):
        return False, "non-finite parameters"
    if abs(x[0]) > amp_max or abs(x[1]) > amp_max:
        return False, "baseline/amplitude overflow"
    sigmas = np.array([x[3], x[5], x[7]], dtype=float)
    if np.any(np.abs(sigmas) < sigma_min):
        return False, "near-zero width"
    if np.any(np.abs(sigmas) > sigma_max):
        return False, "runaway width"
    centers = np.array([x[2], x[4], x[6]], dtype=float)
    if np.any(np.abs(centers) > center_max):
        return False, "peak center out of bounds"
    return True, ""


def fit_linear_baseline_qr(X_train, y_train):
    """Fit 3D linear plane y_hat = b0 + b1*T + b2*H + b3*R via thin QR + back substitution."""
    A = np.column_stack([np.ones(X_train.shape[0], dtype=float), X_train])
    Q, R = np.linalg.qr(A, mode="reduced")
    rhs = Q.T @ y_train
    n = R.shape[0]
    coef = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        coef[i] = (rhs[i] - np.dot(R[i, i + 1 :], coef[i + 1 :])) / R[i, i]
    return coef


def predict_linear_baseline(X, coef):
    """Evaluate 3D linear least-squares baseline at feature matrix X."""
    return coef[0] + X @ coef[1:]


def compute_metrics(y_true, y_pred):
    """Compute RMSE and MAE between true and predicted target arrays."""
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    return rmse, mae
