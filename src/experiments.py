"""Experiment runners for MATH 176 NLLS evaluation and CSV/JSON export."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.model import (
    analytic_jacobian,
    compute_case_metrics,
    finite_diff_jacobian,
)
from src.solvers import (
    DEFAULT_FD_STEP,
    DEFAULT_LAMBDA_DOWN,
    DEFAULT_LAMBDA_INIT,
    DEFAULT_LAMBDA_MAX,
    DEFAULT_LAMBDA_MIN,
    DEFAULT_LAMBDA_UP,
    DEFAULT_MAX_ITER,
    DEFAULT_TOL_GRAD,
    DEFAULT_TOL_STEP,
    SOLVERS,
    scipy_lm_sanity_check,
    svd_conditioning,
)


def build_good_guess(y_scaled, peak_months, default_widths):
    """Build a data-driven initial guess near annual local maxima of smoothed data."""
    y_smooth = (
        pd.Series(y_scaled).rolling(3, center=True, min_periods=1).mean().to_numpy()
    )
    baseline = float(np.percentile(y_smooth, 10))
    params = [baseline]
    for mu, sigma in zip(peak_months, default_widths):
        amp = max(float(y_scaled[int(round(mu))] - baseline), 0.05)
        params.extend([amp, float(mu), float(sigma)])
    return np.array(params, dtype=float)


def build_poor_guess(x_good, mu_shifts, sigma_factors):
    """Shift peak centers and distort widths to create a poor starting guess."""
    x_poor = x_good.copy()
    x_poor[2::3] = x_poor[2::3] + np.asarray(mu_shifts, dtype=float)
    x_poor[3::3] = x_poor[3::3] * np.asarray(sigma_factors, dtype=float)
    return x_poor


def _solver_kwargs(config, solver_name):
    """Extract relevant hyperparameters for a given solver."""
    base = {
        "max_iter": config["max_iter"],
        "tol_grad": config["tol_grad"],
        "tol_step": config["tol_step"],
    }
    if solver_name.startswith("Levenberg"):
        base.update({
            "lambda_init": config["lambda_init"],
            "lambda_up": config["lambda_up"],
            "lambda_down": config["lambda_down"],
            "lambda_min": config["lambda_min"],
            "lambda_max": config["lambda_max"],
        })
    if solver_name == "Levenberg-FD":
        base["fd_step"] = config["fd_step"]
    return base


def _run_suite(exp_label, series_name, t, y_raw, y_scaled, scale, x0, config):
    """Run all 4 solvers on one (series, initial-guess) task."""
    rows = []
    results = {}
    for solver_name, solver_fn in SOLVERS.items():
        res = solver_fn(t, y_scaled, x0, **_solver_kwargs(config, solver_name))
        _, _, rmse, mae = compute_case_metrics(t, y_raw, scale, res["x"])
        results[solver_name] = res
        rows.append({
            "Experiment": exp_label,
            "Series": series_name,
            "Solver": solver_name,
            "Status": res["status"],
            "Reason": res["reason"],
            "RMSE (cases)": round(rmse, 2),
            "MAE (cases)": round(mae, 2),
            "Final ||r||_2 (scaled)": round(res["res_norm"], 5),
            "Iterations": int(res["iterations"]),
            "Runtime (ms)": round(res["runtime_ms"], 2),
            "Max cond_2(J)": float(f"{res['max_cond_J']:.3e}"),
            "Max cond_2(J^T J)": float(f"{res['max_cond_JTJ']:.3e}"),
        })
    return rows, results


def run_fd_stepsize_experiment(t, y_scaled, x_eval):
    """Experiment 4: Relative 2-norm Jacobian error across h = 10^-1 ... 10^-15."""
    J_exact = analytic_jacobian(t, x_eval)
    norm_exact = float(np.linalg.norm(J_exact, ord=2))
    exponents = np.arange(-1, -16, -1, dtype=float)
    h_values = 10.0 ** exponents

    rows = []
    for h in h_values:
        J_fwd = finite_diff_jacobian(t, y_scaled, x_eval, h=h, method="forward")
        J_ctr = finite_diff_jacobian(t, y_scaled, x_eval, h=h, method="central")
        err_fwd = float(np.linalg.norm(J_fwd - J_exact, ord=2) / norm_exact)
        err_ctr = float(np.linalg.norm(J_ctr - J_exact, ord=2) / norm_exact)
        rows.append({
            "h": float(h),
            "Forward Rel 2-Norm Error": err_fwd,
            "Central Rel 2-Norm Error": err_ctr,
        })
    return pd.DataFrame(rows)


MONTH_ABBR = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def _format_calendar_month(t_val, start_year=2016):
    """Convert a continuous month index t into a calendar label like 'Aug 2019'."""
    idx = int(round(float(t_val)))
    yr = start_year + idx // 12
    mo = idx % 12
    return f"{MONTH_ABBR[mo]} {yr}"


def extract_outbreak_profile(x, scale, series_name):
    """Translate fitted NLLS parameters into epidemiological outbreak quantities.

    Each Gaussian wave j provides:
      - Peak timing (mu_j) in calendar months
      - Peak intensity above baseline (a_j * scale)
      - Outbreak duration via Full Width at Half Maximum (FWHM = 2.3548 * sigma_j)
      - Early-warning onset estimate (mu_j - 1.5 * sigma_j)
    """
    baseline = float(x[0] * scale)
    peaks = x[1:].reshape(-1, 3)
    order = np.argsort(peaks[:, 1])  # sort chronologically by peak center mu_j
    rows = []
    for wave_num, idx in enumerate(order, start=1):
        a, mu, sigma = peaks[idx]
        fwhm = 2.35482 * sigma
        onset_t = mu - 1.5 * sigma
        rows.append({
            "Series": series_name,
            "Wave": wave_num,
            "Baseline (cases/mo)": round(baseline, 1),
            "Peak Month": _format_calendar_month(mu),
            "Peak Index (mu)": round(float(mu), 2),
            "Peak Above Baseline (cases)": round(float(a * scale), 1),
            "Width sigma (mo)": round(float(sigma), 2),
            "Duration FWHM (mo)": round(float(fwhm), 2),
            "Early-Warning Onset": _format_calendar_month(onset_t),
        })
    return pd.DataFrame(rows)


def compute_seasonal_profile(data):
    """Compute average monthly dengue cases (Jan-Dec) for Nationwide and Region XI."""
    nat_raw = data["nationwide"]["y_raw"]
    reg_raw = data["region"]["y_raw"]
    t_int = data["t"].astype(int)
    rows = []
    nat_total_avg = float(np.sum([np.mean(nat_raw[t_int % 12 == m]) for m in range(12)]))
    reg_total_avg = float(np.sum([np.mean(reg_raw[t_int % 12 == m]) for m in range(12)]))
    for m in range(12):
        mask = (t_int % 12) == m
        nat_mean = float(np.mean(nat_raw[mask]))
        reg_mean = float(np.mean(reg_raw[mask]))
        rows.append({
            "Month": MONTH_ABBR[m],
            "Nationwide Avg Cases": round(nat_mean, 1),
            "Nationwide Share (%)": round(100.0 * nat_mean / nat_total_avg, 1),
            f"{data['region_name']} Avg Cases": round(reg_mean, 1),
            f"{data['region_name']} Share (%)": round(100.0 * reg_mean / reg_total_avg, 1),
        })
    return pd.DataFrame(rows)


def _sanitize_for_json(obj):
    """Replace NaN/Inf floats with None for strict RFC-8259 JSON compliance."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def run_all_experiments(data, config=None, output_dir="outputs"):
    """Run all 5 NLLS experiments, save CSV/JSON summaries, and return full results."""
    cfg = {
        "seed": 42,
        "max_iter": DEFAULT_MAX_ITER,
        "tol_grad": DEFAULT_TOL_GRAD,
        "tol_step": DEFAULT_TOL_STEP,
        "lambda_init": DEFAULT_LAMBDA_INIT,
        "lambda_up": DEFAULT_LAMBDA_UP,
        "lambda_down": DEFAULT_LAMBDA_DOWN,
        "lambda_min": DEFAULT_LAMBDA_MIN,
        "lambda_max": DEFAULT_LAMBDA_MAX,
        "fd_step": DEFAULT_FD_STEP,
        "n_multistart": 50,
    }
    if config:
        cfg.update(config)

    rng = np.random.default_rng(cfg["seed"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nat = data["nationwide"]
    reg = data["region"]

    # Initial guesses (k = 5 annual waves for 2016-2020)
    x0_nat_good = build_good_guess(
        nat["y_scaled"], peak_months=[7, 19, 32, 44, 49], default_widths=[2.0, 2.0, 3.0, 1.8, 1.5]
    )
    x0_nat_poor = build_poor_guess(
        x0_nat_good, mu_shifts=[2.0, -2.0, 2.0, -2.0, 2.0], sigma_factors=[1.5, 0.7, 1.5, 0.7, 1.5]
    )
    x0_reg_good = build_good_guess(
        reg["y_scaled"], peak_months=[6, 12, 31, 36, 43], default_widths=[1.8, 1.5, 2.0, 2.0, 2.0]
    )
    x0_reg_poor = build_poor_guess(
        x0_reg_good, mu_shifts=[2.0, -2.0, 2.0, -2.0, 2.0], sigma_factors=[1.5, 0.7, 1.5, 0.7, 1.5]
    )

    # Experiment 1: Good initial guess
    rows_ng, res_nat_good = _run_suite(
        "1. Good Init", nat["name"], nat["t"], nat["y_raw"], nat["y_scaled"], nat["scale"], x0_nat_good, cfg
    )
    rows_rg, res_reg_good = _run_suite(
        "1. Good Init", reg["name"], reg["t"], reg["y_raw"], reg["y_scaled"], reg["scale"], x0_reg_good, cfg
    )

    # Experiment 2: Poor / shifted initial guess
    rows_np, res_nat_poor = _run_suite(
        "2. Poor Init", nat["name"], nat["t"], nat["y_raw"], nat["y_scaled"], nat["scale"], x0_nat_poor, cfg
    )
    rows_rp, res_reg_poor = _run_suite(
        "2. Poor Init", reg["name"], reg["t"], reg["y_raw"], reg["y_scaled"], reg["scale"], x0_reg_poor, cfg
    )

    df_exp12 = pd.DataFrame(rows_ng + rows_rg + rows_np + rows_rp)

    # SciPy sanity check against our custom Levenberg-Exact solution
    scipy_rows = []
    for series, x0, custom_res in [
        (nat, x0_nat_good, res_nat_good["Levenberg-Exact"]),
        (reg, x0_reg_good, res_reg_good["Levenberg-Exact"]),
    ]:
        sp = scipy_lm_sanity_check(series["t"], series["y_scaled"], x0)
        _, _, rmse_sp, _ = compute_case_metrics(series["t"], series["y_raw"], series["scale"], sp["x"])
        _, _, rmse_lv, _ = compute_case_metrics(series["t"], series["y_raw"], series["scale"], custom_res["x"])
        scipy_rows.append({
            "Series": series["name"],
            "Levenberg-Exact RMSE": round(rmse_lv, 2),
            "SciPy LM RMSE": round(rmse_sp, 2),
            "RMSE Diff": round(abs(rmse_lv - rmse_sp), 4),
            "||x_Lev - x_SciPy||_2": f"{float(np.linalg.norm(sp['x'] - custom_res['x'], ord=2)):.3e}",
            "SciPy Success": sp["success"],
        })
    df_scipy = pd.DataFrame(scipy_rows)

    # Experiment 3: 50-trial Multi-start sensitivity test (Nationwide)
    multistart_records = {name: [] for name in SOLVERS}
    for trial in range(cfg["n_multistart"]):
        x_rand = x0_nat_good.copy()
        x_rand[0] = np.clip(x_rand[0] + rng.normal(0.0, 0.03), 0.01, 0.30)
        x_rand[1::3] = np.clip(x_rand[1::3] * rng.uniform(0.7, 1.3, size=5), 0.05, 1.5)
        x_rand[2::3] = x_rand[2::3] + rng.uniform(-2.5, 2.5, size=5)
        x_rand[3::3] = np.clip(x_rand[3::3] * rng.uniform(0.6, 1.6, size=5), 0.5, 6.0)

        for solver_name, solver_fn in SOLVERS.items():
            res = solver_fn(nat["t"], nat["y_scaled"], x_rand, **_solver_kwargs(cfg, solver_name))
            _, _, rmse, _ = compute_case_metrics(nat["t"], nat["y_raw"], nat["scale"], res["x"])
            multistart_records[solver_name].append({
                "trial": trial,
                "status": res["status"],
                "converged": res["status"] == "converged",
                "iterations": int(res["iterations"]),
                "rmse": rmse,
                "runtime_ms": res["runtime_ms"],
            })

    ms_rows = []
    for solver_name, recs in multistart_records.items():
        df_s = pd.DataFrame(recs)
        conv_df = df_s[df_s["converged"]]
        success_rate = 100.0 * len(conv_df) / len(df_s)
        med_iters = float(conv_df["iterations"].median()) if len(conv_df) > 0 else np.nan
        med_rmse = float(conv_df["rmse"].median()) if len(conv_df) > 0 else np.nan
        ms_rows.append({
            "Solver": solver_name,
            "Trials": int(cfg["n_multistart"]),
            "Converged": int(len(conv_df)),
            "Success Rate (%)": round(success_rate, 1),
            "Median Iters (converged)": round(med_iters, 1) if np.isfinite(med_iters) else None,
            "Median RMSE (converged)": round(med_rmse, 2) if np.isfinite(med_rmse) else None,
            "Median RMSE (all trials)": round(float(df_s["rmse"].median()), 2),
        })
    df_multistart = pd.DataFrame(ms_rows)

    # Experiment 4: Finite-difference step-size test at the converged Nationwide solution
    x_eval_fd = res_nat_good["Levenberg-Exact"]["x"]
    df_fd_stepsize = run_fd_stepsize_experiment(nat["t"], nat["y_scaled"], x_eval_fd)

    # Experiment 5: SVD conditioning (Full 5-peak fits + 2-peak Well-Separated vs. Overlapping windows)
    t_sep = nat["t"][:26]
    y_sep_raw, y_sep_s = nat["y_raw"][:26], nat["y_scaled"][:26]
    x0_sep = build_good_guess(nat["y_scaled"], peak_months=[7, 19], default_widths=[2.0, 2.0])

    t_ovl = nat["t"][27:41]
    y_ovl_raw, y_ovl_s = nat["y_raw"][27:41], nat["y_scaled"][27:41]
    x0_ovl = np.array([float(np.min(y_ovl_s)), 0.35, 31.5, 2.0, 0.25, 36.0, 2.0], dtype=float)

    rows_sep, res_sep = _run_suite(
        "5. 2-Peak Window", "Well-separated (2016-2017)", t_sep, y_sep_raw, y_sep_s, nat["scale"], x0_sep, cfg
    )
    rows_ovl, res_ovl = _run_suite(
        "5. 2-Peak Window", "Overlapping (2018-2019Q1)", t_ovl, y_ovl_raw, y_ovl_s, nat["scale"], x0_ovl, cfg
    )
    df_windows = pd.DataFrame(rows_sep + rows_ovl)

    svd_rows = []
    svd_spectra = {}
    for label, t_sub, res_lev in [
        ("Nationwide (k=5)", nat["t"], res_nat_good["Levenberg-Exact"]),
        (f"{reg['name']} (k=5)", reg["t"], res_reg_good["Levenberg-Exact"]),
        ("Well-separated 2-peak (2016-2017)", t_sep, res_sep["Levenberg-Exact"]),
        ("Overlapping 2-peak (2018-2019Q1)", t_ovl, res_ovl["Levenberg-Exact"]),
    ]:
        J_final = analytic_jacobian(t_sub, res_lev["x"])
        sv, cj, cjtj = svd_conditioning(J_final)
        svd_spectra[label] = sv
        svd_rows.append({
            "Case": label,
            "Params (p)": int(len(sv)),
            "sigma_max": round(float(sv[0]), 4),
            "sigma_min": round(float(sv[-1]), 5),
            "cond_2(J)": float(f"{cj:.3e}"),
            "cond_2(J^T J)": float(f"{cjtj:.3e}"),
        })
    df_svd = pd.DataFrame(svd_rows)

    # Real-world outbreak characterization from converged Levenberg-Exact parameters
    df_outbreak_nat = extract_outbreak_profile(
        res_nat_good["Levenberg-Exact"]["x"], nat["scale"], nat["name"]
    )
    df_outbreak_reg = extract_outbreak_profile(
        res_reg_good["Levenberg-Exact"]["x"], reg["scale"], reg["name"]
    )
    df_outbreak_profile = pd.concat([df_outbreak_nat, df_outbreak_reg], ignore_index=True)
    df_seasonal_profile = compute_seasonal_profile(data)

    # Export summary CSV and JSON
    df_all_runs = pd.concat([df_exp12, df_windows], ignore_index=True)
    csv_path = output_dir / "results_summary.csv"
    outbreak_csv_path = output_dir / "outbreak_parameters.csv"
    json_path = output_dir / "results_summary.json"
    df_all_runs.to_csv(csv_path, index=False)
    df_outbreak_profile.to_csv(outbreak_csv_path, index=False)

    payload = {
        "config": cfg,
        "data_summary": data["summary_table"].to_dict(orient="records"),
        "experiments_good_poor_windows": df_all_runs.to_dict(orient="records"),
        "scipy_sanity_check": df_scipy.to_dict(orient="records"),
        "multistart_summary": df_multistart.to_dict(orient="records"),
        "fd_stepsize_test": df_fd_stepsize.to_dict(orient="records"),
        "svd_conditioning_summary": df_svd.to_dict(orient="records"),
        "outbreak_profile": df_outbreak_profile.to_dict(orient="records"),
        "seasonal_profile": df_seasonal_profile.to_dict(orient="records"),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(payload), f, indent=2)

    return {
        "config": cfg,
        "initial_guesses": {
            "nat_good": x0_nat_good,
            "nat_poor": x0_nat_poor,
            "reg_good": x0_reg_good,
            "reg_poor": x0_reg_poor,
        },
        "results": {
            "nat_good": res_nat_good,
            "nat_poor": res_nat_poor,
            "reg_good": res_reg_good,
            "reg_poor": res_reg_poor,
            "sep_2peak": res_sep,
            "ovl_2peak": res_ovl,
        },
        "multistart_records": multistart_records,
        "svd_spectra": svd_spectra,
        "tables": {
            "exp12": df_exp12,
            "scipy": df_scipy,
            "multistart": df_multistart,
            "fd_stepsize": df_fd_stepsize,
            "windows": df_windows,
            "svd": df_svd,
            "outbreak_profile": df_outbreak_profile,
            "seasonal_profile": df_seasonal_profile,
        },
        "saved_files": {
            "csv": str(csv_path),
            "outbreak_csv": str(outbreak_csv_path),
            "json": str(json_path),
        },
    }
