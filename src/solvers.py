"""From-scratch NLLS solvers following Driscoll & Braun (FNC Ch. 3, 4.6-4.7, 5.4, 7.3)."""

import time
import numpy as np
from scipy.optimize import least_squares

from src.model import (
    check_valid_params,
    finite_diff_jacobian,
    residual,
    residual_and_jacobian,
)

# Default solver hyperparameters
DEFAULT_MAX_ITER = 200
DEFAULT_TOL_GRAD = 1e-8
DEFAULT_TOL_STEP = 1e-8
DEFAULT_TOL_RES = 1e-6
DEFAULT_LAMBDA_INIT = 1e-2
DEFAULT_LAMBDA_UP = 4.0
DEFAULT_LAMBDA_DOWN = 0.1
DEFAULT_LAMBDA_MIN = 1e-12
DEFAULT_LAMBDA_MAX = 1e10
DEFAULT_FD_STEP = float(np.sqrt(np.finfo(float).eps))  # ~1.49e-8


def back_substitute(R, b):
    """Solve upper-triangular system R s = b via back substitution (FNC Ch. 2.3)."""
    n = len(b)
    s = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        diag = R[i, i]
        if not np.isfinite(diag) or abs(diag) < 1e-15:
            raise np.linalg.LinAlgError("Singular upper-triangular factor R.")
        rhs = b[i] - np.dot(R[i, i + 1 :], s[i + 1 :])
        s[i] = rhs / diag
    return s


def solve_ls_qr(A, b):
    """Solve min ||A s - b||_2 using thin QR factorization + back substitution (FNC Ch. 3.3)."""
    Q, R = np.linalg.qr(A, mode="reduced")
    return back_substitute(R, Q.T @ b)


def svd_conditioning(J):
    """Compute singular values, cond_2(J), and cond_2(J^T J) via SVD (FNC Ch. 7.3)."""
    if not np.all(np.isfinite(J)):
        return np.array([]), float("inf"), float("inf")

    s_vals = np.linalg.svd(J, compute_uv=False)
    if len(s_vals) == 0 or s_vals[-1] == 0.0:
        cond_j = float("inf")
    else:
        cond_j = float(s_vals[0] / s_vals[-1])

    # Explicitly form J^T J to measure its numerical condition number
    JTJ = J.T @ J
    if not np.all(np.isfinite(JTJ)):
        cond_jtj = float("inf")
    else:
        s_jtj = np.linalg.svd(JTJ, compute_uv=False)
        cond_jtj = float("inf") if s_jtj[-1] == 0.0 else float(s_jtj[0] / s_jtj[-1])

    return s_vals, cond_j, cond_jtj


def svd_identifiability(J):
    """Compute full thin SVD singular values and right singular vectors V^T (FNC Ch. 7.3).

    Returns
    -------
    tuple
        ``(s_vals, Vt, cond_j, cond_jtj)`` where rows of ``Vt`` are the right singular
        vectors corresponding to ``s_vals`` (largest to smallest).
    """
    if not np.all(np.isfinite(J)):
        return np.array([]), np.empty((0, J.shape[1])), float("inf"), float("inf")

    _, s_vals, Vt = np.linalg.svd(J, full_matrices=False)
    cond_j = float("inf") if (len(s_vals) == 0 or s_vals[-1] == 0.0) else float(s_vals[0] / s_vals[-1])

    JTJ = J.T @ J
    if not np.all(np.isfinite(JTJ)):
        cond_jtj = float("inf")
    else:
        s_jtj = np.linalg.svd(JTJ, compute_uv=False)
        cond_jtj = float("inf") if s_jtj[-1] == 0.0 else float(s_jtj[0] / s_jtj[-1])

    return s_vals, Vt, cond_j, cond_jtj


def _pack_result(
    x, status, reason, iters, runtime_ms, hist_res, hist_grad, hist_step,
    hist_cond_j, hist_cond_jtj, final_sv
):
    """Build a uniform result dictionary for all solvers."""
    return {
        "x": x,
        "status": status,
        "reason": reason,
        "iterations": iters,
        "runtime_ms": runtime_ms,
        "res_norm": hist_res[-1],
        "grad_norm": hist_grad[-1],
        "max_cond_J": float(np.nanmax(hist_cond_j)),
        "final_cond_J": hist_cond_j[-1],
        "max_cond_JTJ": float(np.nanmax(hist_cond_jtj)),
        "final_cond_JTJ": hist_cond_jtj[-1],
        "final_singular_values": final_sv,
        "history": {
            "res_norm": hist_res,
            "grad_norm": hist_grad,
            "step_norm": hist_step,
            "cond_J": hist_cond_j,
            "cond_JTJ": hist_cond_jtj,
        },
    }


def solve_gn_normal(
    X, y, x0,
    max_iter=DEFAULT_MAX_ITER,
    tol_grad=DEFAULT_TOL_GRAD,
    tol_step=DEFAULT_TOL_STEP,
    tol_res=DEFAULT_TOL_RES,
):
    """1. Gauss-Newton via Normal Equations: (J^T J) s_k = -J^T r_k (np.linalg.solve)."""
    t0 = time.perf_counter()
    x = np.asarray(x0, dtype=float).copy()
    hist_res, hist_grad, hist_step = [], [], []
    hist_cond_j, hist_cond_jtj = [], []
    status, reason = "max_iter", "reached max_iter"
    iters = 0
    final_sv = np.array([])

    for it in range(max_iter):
        r, J = residual_and_jacobian(X, y, x)
        g = J.T @ r
        res_norm = float(np.linalg.norm(r, ord=2))
        grad_norm = float(np.linalg.norm(g, ord=2))
        sv, cond_j, cond_jtj = svd_conditioning(J)
        final_sv = sv

        hist_res.append(res_norm)
        hist_grad.append(grad_norm)
        hist_cond_j.append(cond_j)
        hist_cond_jtj.append(cond_jtj)

        if not (np.isfinite(res_norm) and np.isfinite(grad_norm)):
            status, reason = "diverged", "non-finite residual/gradient"
            iters = it
            break

        if grad_norm < tol_grad:
            status, reason = "converged", ""
            iters = it
            break

        try:
            s = np.linalg.solve(J.T @ J, -g)
        except np.linalg.LinAlgError:
            status, reason = "diverged", "singular J^T J"
            iters = it
            break

        step_norm = float(np.linalg.norm(s, ord=2))
        hist_step.append(step_norm)

        cand = x + s
        ok, bad_reason = check_valid_params(cand)
        if not ok:
            status, reason = "diverged", bad_reason
            iters = it + 1
            break

        x = cand
        iters = it + 1
        r_next = residual(X, y, x)
        next_norm = float(np.linalg.norm(r_next, ord=2))
        rel_dr = abs(res_norm - next_norm) / max(res_norm, 1e-12)
        if step_norm < tol_step or (next_norm <= res_norm and rel_dr < tol_res):
            r_end, J_end = residual_and_jacobian(X, y, x)
            sv_end, cj_end, cjtj_end = svd_conditioning(J_end)
            hist_res.append(float(np.linalg.norm(r_end, ord=2)))
            hist_grad.append(float(np.linalg.norm(J_end.T @ r_end, ord=2)))
            hist_cond_j.append(cj_end)
            hist_cond_jtj.append(cjtj_end)
            final_sv = sv_end
            status, reason = "converged", ""
            break

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return _pack_result(
        x, status, reason, iters, runtime_ms,
        hist_res, hist_grad, hist_step, hist_cond_j, hist_cond_jtj, final_sv
    )


def solve_gn_qr(
    X, y, x0,
    max_iter=DEFAULT_MAX_ITER,
    tol_grad=DEFAULT_TOL_GRAD,
    tol_step=DEFAULT_TOL_STEP,
    tol_res=DEFAULT_TOL_RES,
):
    """2. Gauss-Newton via thin QR factorization: min ||J s_k + r_k||_2."""
    t0 = time.perf_counter()
    x = np.asarray(x0, dtype=float).copy()
    hist_res, hist_grad, hist_step = [], [], []
    hist_cond_j, hist_cond_jtj = [], []
    status, reason = "max_iter", "reached max_iter"
    iters = 0
    final_sv = np.array([])

    for it in range(max_iter):
        r, J = residual_and_jacobian(X, y, x)
        g = J.T @ r
        res_norm = float(np.linalg.norm(r, ord=2))
        grad_norm = float(np.linalg.norm(g, ord=2))
        sv, cond_j, cond_jtj = svd_conditioning(J)
        final_sv = sv

        hist_res.append(res_norm)
        hist_grad.append(grad_norm)
        hist_cond_j.append(cond_j)
        hist_cond_jtj.append(cond_jtj)

        if not (np.isfinite(res_norm) and np.isfinite(grad_norm)):
            status, reason = "diverged", "non-finite residual/gradient"
            iters = it
            break

        if grad_norm < tol_grad:
            status, reason = "converged", ""
            iters = it
            break

        try:
            s = solve_ls_qr(J, -r)
        except np.linalg.LinAlgError:
            status, reason = "diverged", "rank-deficient Jacobian (QR)"
            iters = it
            break

        step_norm = float(np.linalg.norm(s, ord=2))
        hist_step.append(step_norm)

        cand = x + s
        ok, bad_reason = check_valid_params(cand)
        if not ok:
            status, reason = "diverged", bad_reason
            iters = it + 1
            break

        x = cand
        iters = it + 1
        r_next = residual(X, y, x)
        next_norm = float(np.linalg.norm(r_next, ord=2))
        rel_dr = abs(res_norm - next_norm) / max(res_norm, 1e-12)
        if step_norm < tol_step or (next_norm <= res_norm and rel_dr < tol_res):
            r_end, J_end = residual_and_jacobian(X, y, x)
            sv_end, cj_end, cjtj_end = svd_conditioning(J_end)
            hist_res.append(float(np.linalg.norm(r_end, ord=2)))
            hist_grad.append(float(np.linalg.norm(J_end.T @ r_end, ord=2)))
            hist_cond_j.append(cj_end)
            hist_cond_jtj.append(cjtj_end)
            final_sv = sv_end
            status, reason = "converged", ""
            break

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return _pack_result(
        x, status, reason, iters, runtime_ms,
        hist_res, hist_grad, hist_step, hist_cond_j, hist_cond_jtj, final_sv
    )


def _solve_levenberg_core(
    X, y, x0,
    use_fd=False,
    fd_step=DEFAULT_FD_STEP,
    max_iter=DEFAULT_MAX_ITER,
    tol_grad=DEFAULT_TOL_GRAD,
    tol_step=DEFAULT_TOL_STEP,
    tol_res=DEFAULT_TOL_RES,
    lambda_init=DEFAULT_LAMBDA_INIT,
    lambda_up=DEFAULT_LAMBDA_UP,
    lambda_down=DEFAULT_LAMBDA_DOWN,
    lambda_min=DEFAULT_LAMBDA_MIN,
    lambda_max=DEFAULT_LAMBDA_MAX,
):
    """Levenberg's method (FNC 4.6-4.7) solving [J; sqrt(lam)*I] s ~ [-r; 0] via QR."""
    t0 = time.perf_counter()
    x = np.asarray(x0, dtype=float).copy()
    p = len(x)
    eye_p = np.eye(p, dtype=float)
    zeros_p = np.zeros(p, dtype=float)
    lam = float(lambda_init)

    hist_res, hist_grad, hist_step = [], [], []
    hist_cond_j, hist_cond_jtj = [], []
    status, reason = "max_iter", "reached max_iter"
    iters = 0
    final_sv = np.array([])

    for it in range(max_iter):
        if use_fd:
            r = residual(X, y, x)
            J = finite_diff_jacobian(X, y, x, h=fd_step, method="forward")
        else:
            r, J = residual_and_jacobian(X, y, x)

        g = J.T @ r
        res_norm = float(np.linalg.norm(r, ord=2))
        grad_norm = float(np.linalg.norm(g, ord=2))
        sv, cond_j, cond_jtj = svd_conditioning(J)
        final_sv = sv

        hist_res.append(res_norm)
        hist_grad.append(grad_norm)
        hist_cond_j.append(cond_j)
        hist_cond_jtj.append(cond_jtj)

        if not (np.isfinite(res_norm) and np.isfinite(grad_norm)):
            status, reason = "diverged", "non-finite residual/gradient"
            iters = it
            break

        if grad_norm < tol_grad:
            status, reason = "converged", ""
            iters = it
            break

        # Adjust lambda until the augmented QR step decreases ||r||_2
        accepted = False
        s = np.zeros(p, dtype=float)
        cand = x
        while lam <= lambda_max:
            A_aug = np.vstack([J, np.sqrt(lam) * eye_p])
            b_aug = np.concatenate([-r, zeros_p])
            try:
                s = solve_ls_qr(A_aug, b_aug)
            except np.linalg.LinAlgError:
                lam *= lambda_up
                continue

            cand = x + s
            ok, _ = check_valid_params(cand)
            if ok:
                r_cand = residual(X, y, cand)
                cand_norm = float(np.linalg.norm(r_cand, ord=2))
                if np.isfinite(cand_norm) and cand_norm < res_norm:
                    accepted = True
                    break
            lam *= lambda_up

        if not accepted:
            status, reason = "diverged", "lambda exceeded max"
            iters = it + 1
            break

        step_norm = float(np.linalg.norm(s, ord=2))
        hist_step.append(step_norm)
        rel_dr = abs(res_norm - cand_norm) / max(res_norm, 1e-12)
        x = cand
        lam = max(lam * lambda_down, lambda_min)
        iters = it + 1

        if step_norm < tol_step or rel_dr < tol_res:
            r_end = residual(X, y, x)
            J_end = (
                finite_diff_jacobian(X, y, x, h=fd_step, method="forward")
                if use_fd
                else residual_and_jacobian(X, y, x)[1]
            )
            sv_end, cj_end, cjtj_end = svd_conditioning(J_end)
            hist_res.append(float(np.linalg.norm(r_end, ord=2)))
            hist_grad.append(float(np.linalg.norm(J_end.T @ r_end, ord=2)))
            hist_cond_j.append(cj_end)
            hist_cond_jtj.append(cjtj_end)
            final_sv = sv_end
            status, reason = "converged", ""
            break

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return _pack_result(
        x, status, reason, iters, runtime_ms,
        hist_res, hist_grad, hist_step, hist_cond_j, hist_cond_jtj, final_sv
    )


def solve_levenberg_exact(X, y, x0, **kwargs):
    """3. Levenberg's method using the exact analytic Jacobian."""
    return _solve_levenberg_core(X, y, x0, use_fd=False, **kwargs)


def solve_levenberg_fd(X, y, x0, fd_step=DEFAULT_FD_STEP, **kwargs):
    """4. Levenberg's method using forward finite-difference Jacobian (h = sqrt(eps))."""
    return _solve_levenberg_core(X, y, x0, use_fd=True, fd_step=fd_step, **kwargs)


def scipy_lm_sanity_check(X, y, x0, ftol=DEFAULT_TOL_RES):
    """Reference sanity check using scipy.optimize.least_squares (method='lm')."""
    res = least_squares(
        lambda x: residual(X, y, x),
        np.asarray(x0, dtype=float),
        jac=lambda x: residual_and_jacobian(X, y, x)[1],
        method="lm",
        ftol=ftol,
    )
    return {
        "x": res.x,
        "success": bool(res.success),
        "res_norm": float(np.linalg.norm(res.fun, ord=2)),
        "nfev": int(res.nfev),
    }


SOLVERS = {
    "GN-Normal": solve_gn_normal,
    "GN-QR": solve_gn_qr,
    "Levenberg-Exact": solve_levenberg_exact,
    "Levenberg-FD": solve_levenberg_fd,
}
