"""Experiment runners for the 3D weather NLLS sweet-spot study and CSV/JSON export."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_loader import params_to_physical
from src.model import (
    analytic_jacobian,
    compute_metrics,
    finite_diff_jacobian,
    fit_linear_baseline_qr,
    predict_linear_baseline,
    predict_weather_gaussian,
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
    DEFAULT_TOL_RES,
    DEFAULT_TOL_STEP,
    SOLVERS,
    scipy_lm_sanity_check,
    svd_conditioning,
)


def build_good_guess(X, y, standardized=True):
    """Build a data-driven initial guess for the 8-parameter 3D Gaussian model.

    Places c near the 25th percentile of y, A near (90th - 25th) percentile,
    (T_opt, H_opt, R_opt) at the mean weather of top-decile dengue weeks, and
    widths sigma = 1.0 (standardized) or training-set std (raw unscaled).
    """
    c0 = float(np.percentile(y, 25))
    A0 = max(float(np.percentile(y, 90) - c0), 0.1)
    top_mask = y >= np.percentile(y, 90)
    mu0 = np.mean(X[top_mask], axis=0)
    sig0 = np.ones(3, dtype=float) if standardized else np.std(X, axis=0)
    return np.array(
        [c0, A0, mu0[0], sig0[0], mu0[1], sig0[1], mu0[2], sig0[2]],
        dtype=float,
    )


def build_poor_guess(x_good, center_shifts=(-2.2, 2.2, -2.0), width_factors=(0.4, 2.5, 0.4)):
    """Shift peak centers and distort widths to create a poor starting guess."""
    x_poor = x_good.copy()
    x_poor[[2, 4, 6]] = x_poor[[2, 4, 6]] + np.asarray(center_shifts, dtype=float)
    x_poor[[3, 5, 7]] = x_poor[[3, 5, 7]] * np.asarray(width_factors, dtype=float)
    return x_poor


def _solver_kwargs(config, solver_name):
    """Extract relevant hyperparameters for a given solver."""
    base = {
        "max_iter": config["max_iter"],
        "tol_grad": config["tol_grad"],
        "tol_step": config["tol_step"],
        "tol_res": config["tol_res"],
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


def _run_suite(
    exp_label,
    ds,
    x0,
    config,
    use_raw=False,
    lin_tr_rmse=None,
    lin_te_rmse=None,
):
    """Run all 4 NLLS solvers on one dataset and initial guess."""
    X_tr = ds["X_train_raw"] if use_raw else ds["X_train_std"]
    X_te = ds["X_test_raw"] if use_raw else ds["X_test_std"]
    y_tr_opt = ds["y_train_opt"]
    y_tr_rep = ds["y_train_report"]
    y_te_rep = ds["y_test_report"]
    y_scale = ds["y_scale"]

    rows = []
    results = {}
    for solver_name, solver_fn in SOLVERS.items():
        res = solver_fn(X_tr, y_tr_opt, x0, **_solver_kwargs(config, solver_name))
        tr_pred = predict_weather_gaussian(X_tr, res["x"]) * y_scale
        te_pred = predict_weather_gaussian(X_te, res["x"]) * y_scale
        tr_rmse, tr_mae = compute_metrics(y_tr_rep, tr_pred)
        te_rmse, te_mae = compute_metrics(y_te_rep, te_pred)
        results[solver_name] = res
        row = {
            "Experiment": exp_label,
            "Dataset": ds["name"],
            "Scaling": "Raw" if use_raw else "Standardized",
            "Solver": solver_name,
            "Status": res["status"],
            "Reason": res["reason"],
            "Train RMSE": round(tr_rmse, 4),
            "Test RMSE": round(te_rmse, 4),
            "Train MAE": round(tr_mae, 4),
            "Test MAE": round(te_mae, 4),
            "Linear Train RMSE": round(lin_tr_rmse, 4) if lin_tr_rmse is not None else None,
            "Linear Test RMSE": round(lin_te_rmse, 4) if lin_te_rmse is not None else None,
            "Iterations": int(res["iterations"]),
            "Runtime (ms)": round(res["runtime_ms"], 2),
            "Max cond_2(J)": float(f"{res['max_cond_J']:.3e}"),
            "Max cond_2(J^T J)": float(f"{res['max_cond_JTJ']:.3e}"),
        }
        rows.append(row)
    return rows, results


def run_fd_stepsize_experiment(X, y, x_eval):
    """Experiment 5: Relative 2-norm Jacobian error across h = 10^-1 ... 10^-15."""
    J_exact = analytic_jacobian(X, x_eval)
    norm_exact = float(np.linalg.norm(J_exact, ord=2))
    h_values = 10.0 ** np.arange(-1, -16, -1, dtype=float)

    rows = []
    for h in h_values:
        J_fwd = finite_diff_jacobian(X, y, x_eval, h=h, method="forward")
        J_ctr = finite_diff_jacobian(X, y, x_eval, h=h, method="central")
        err_fwd = float(np.linalg.norm(J_fwd - J_exact, ord=2) / norm_exact)
        err_ctr = float(np.linalg.norm(J_ctr - J_exact, ord=2) / norm_exact)
        rows.append({
            "h": float(h),
            "Forward Rel 2-Norm Error": err_fwd,
            "Central Rel 2-Norm Error": err_ctr,
        })
    return pd.DataFrame(rows)


def compute_actionable_risk_profile(data, x_pool_std, x_reg_std, top_pct=85.0):
    """Identify observed-domain high-risk weather thresholds & monthly frequencies from NLLS fits."""
    df_all = data["df_clean"]
    reg_name = data["region_name"]
    threshold_rows = []
    monthly_tables = {}

    for key, reg_filter, x_fit in [
        ("region", reg_name, x_reg_std),
        ("pooled", None, x_pool_std),
    ]:
        ds = data[key]
        sub = df_all[df_all["REGION"] == reg_filter].copy() if reg_filter else df_all.copy()
        X_raw = sub[["T_lag", "H_lag", "R_lag"]].to_numpy(dtype=float)
        X_std = (X_raw - ds["mean_X"]) / ds["std_X"]
        sub["y_hat"] = predict_weather_gaussian(X_std, x_fit) * ds["y_scale"]

        cutoff = float(np.percentile(sub["y_hat"], top_pct))
        high = sub[sub["y_hat"] >= cutoff]
        peak_row = sub.loc[sub["y_hat"].idxmax()]

        threshold_rows.append({
            "Dataset": ds["name"],
            "Peak Week Weather (T / H / R)": (
                f"{peak_row['T_lag']:.2f} °C / {peak_row['H_lag']:.2f} g/kg / {peak_row['R_lag']:.1f} mm"
            ),
            "High-Risk T_lag Band (°C)": (
                f"{np.percentile(high['T_lag'], 10):.2f} – {np.percentile(high['T_lag'], 90):.2f} (med {high['T_lag'].median():.2f})"
            ),
            "High-Risk H_lag Band (g/kg)": (
                f"{np.percentile(high['H_lag'], 10):.2f} – {np.percentile(high['H_lag'], 90):.2f} (med {high['H_lag'].median():.2f})"
            ),
            "High-Risk R_lag Band (mm/wk)": (
                f"{np.percentile(high['R_lag'], 10):.1f} – {np.percentile(high['R_lag'], 90):.1f} (med {high['R_lag'].median():.1f})"
            ),
            "Lead Time": f"{data['lag_weeks']} weeks",
        })

        m_df = (
            sub.groupby("Month_Num", as_index=False)
            .agg(
                Month=("Month", "first"),
                High_Risk_Weeks_Pct=("y_hat", lambda s: round(100.0 * float(np.mean(s >= cutoff)), 1)),
                Mean_NLLS_Pred=("y_hat", lambda s: round(float(np.mean(s)), 2)),
                Mean_Actual_Cases=("DC_DOH", lambda s: round(float(np.mean(s)), 1)),
                Mean_T_lag=("T_lag", lambda s: round(float(np.mean(s)), 2)),
                Mean_H_lag=("H_lag", lambda s: round(float(np.mean(s)), 2)),
                Mean_R_lag=("R_lag", lambda s: round(float(np.mean(s)), 1)),
            )
            .drop(columns=["Month_Num"])
            .rename(columns={
                "High_Risk_Weeks_Pct": "High-Risk Weeks (%)",
                "Mean_NLLS_Pred": f"Mean NLLS Pred ({ds['y_unit']})",
                "Mean_Actual_Cases": "Mean Actual Cases/wk",
                "Mean_T_lag": "Mean T_lag (°C)",
                "Mean_H_lag": "Mean H_lag (g/kg)",
                "Mean_R_lag": "Mean R_lag (mm/wk)",
            })
        )
        monthly_tables[key] = m_df

    return pd.DataFrame(threshold_rows), monthly_tables["region"], monthly_tables["pooled"]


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
    """Run all 7 experiments on the 3D weather model, export CSV/JSON, and return results."""
    cfg = {
        "seed": 42,
        "max_iter": DEFAULT_MAX_ITER,
        "tol_grad": DEFAULT_TOL_GRAD,
        "tol_step": DEFAULT_TOL_STEP,
        "tol_res": DEFAULT_TOL_RES,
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

    pooled = data["pooled"]
    region = data["region"]

    # 3D Linear Least-Squares baselines (via thin QR, FNC Ch. 3)
    lin_baselines = {}
    for key, ds in [("pooled", pooled), ("region", region)]:
        coef = fit_linear_baseline_qr(ds["X_train_std"], ds["y_train_opt"])
        tr_pred = predict_linear_baseline(ds["X_train_std"], coef) * ds["y_scale"]
        te_pred = predict_linear_baseline(ds["X_test_std"], coef) * ds["y_scale"]
        tr_rmse, tr_mae = compute_metrics(ds["y_train_report"], tr_pred)
        te_rmse, te_mae = compute_metrics(ds["y_test_report"], te_pred)
        lin_baselines[key] = {
            "coef": coef,
            "train_rmse": tr_rmse,
            "test_rmse": te_rmse,
            "train_mae": tr_mae,
            "test_mae": te_mae,
        }

    # Initial guesses (standardized)
    x0_pool_good = build_good_guess(pooled["X_train_std"], pooled["y_train_opt"], standardized=True)
    x0_pool_poor = build_poor_guess(x0_pool_good)
    x0_reg_good = build_good_guess(region["X_train_std"], region["y_train_opt"], standardized=True)
    x0_reg_poor = build_poor_guess(x0_reg_good)

    # Experiment 1: Good initial guess (standardized)
    rows_pg, res_pool_good = _run_suite(
        "1. Good Init", pooled, x0_pool_good, cfg, use_raw=False,
        lin_tr_rmse=lin_baselines["pooled"]["train_rmse"],
        lin_te_rmse=lin_baselines["pooled"]["test_rmse"],
    )
    rows_rg, res_reg_good = _run_suite(
        "1. Good Init", region, x0_reg_good, cfg, use_raw=False,
        lin_tr_rmse=lin_baselines["region"]["train_rmse"],
        lin_te_rmse=lin_baselines["region"]["test_rmse"],
    )

    # Experiment 2: Poor / shifted initial guess (standardized)
    rows_pp, res_pool_poor = _run_suite(
        "2. Poor Init", pooled, x0_pool_poor, cfg, use_raw=False,
        lin_tr_rmse=lin_baselines["pooled"]["train_rmse"],
        lin_te_rmse=lin_baselines["pooled"]["test_rmse"],
    )
    rows_rp, res_reg_poor = _run_suite(
        "2. Poor Init", region, x0_reg_poor, cfg, use_raw=False,
        lin_tr_rmse=lin_baselines["region"]["train_rmse"],
        lin_te_rmse=lin_baselines["region"]["test_rmse"],
    )
    df_exp12 = pd.DataFrame(rows_pg + rows_rg + rows_pp + rows_rp)

    # Experiment 3: 50-trial Multi-start sensitivity test on BOTH Pooled All Regions and Region XI
    multistart_records = {"pooled": {s: [] for s in SOLVERS}, "region": {s: [] for s in SOLVERS}}
    ms_rows = []
    for key, ds, x0_base in [("pooled", pooled, x0_pool_good), ("region", region, x0_reg_good)]:
        X_tr, y_tr_opt = ds["X_train_std"], ds["y_train_opt"]
        y_tr_rep, y_scale = ds["y_train_report"], ds["y_scale"]

        for trial in range(cfg["n_multistart"]):
            x_rand = x0_base.copy()
            x_rand[0] = max(0.01, x_rand[0] * rng.uniform(0.6, 1.4))
            x_rand[1] = max(0.05, x_rand[1] * rng.uniform(0.6, 1.4))
            x_rand[[2, 4, 6]] = x_rand[[2, 4, 6]] + rng.uniform(-1.5, 1.5, size=3)
            x_rand[[3, 5, 7]] = np.clip(x_rand[[3, 5, 7]] * rng.uniform(0.6, 1.8, size=3), 0.3, 4.0)

            for solver_name, solver_fn in SOLVERS.items():
                res = solver_fn(X_tr, y_tr_opt, x_rand, **_solver_kwargs(cfg, solver_name))
                tr_pred = predict_weather_gaussian(X_tr, res["x"]) * y_scale
                tr_rmse, _ = compute_metrics(y_tr_rep, tr_pred)
                multistart_records[key][solver_name].append({
                    "trial": trial,
                    "status": res["status"],
                    "converged": res["status"] == "converged",
                    "iterations": int(res["iterations"]),
                    "train_rmse": tr_rmse,
                    "runtime_ms": res["runtime_ms"],
                })

        for solver_name in SOLVERS:
            df_s = pd.DataFrame(multistart_records[key][solver_name])
            conv_df = df_s[df_s["converged"]]
            success_rate = 100.0 * len(conv_df) / len(df_s)
            med_iters = float(conv_df["iterations"].median()) if len(conv_df) > 0 else np.nan
            med_rmse = float(conv_df["train_rmse"].median()) if len(conv_df) > 0 else np.nan
            ms_rows.append({
                "Dataset": ds["name"],
                "Solver": solver_name,
                "Trials": int(cfg["n_multistart"]),
                "Converged": int(len(conv_df)),
                "Success Rate (%)": round(success_rate, 1),
                "Median Iters (converged)": round(med_iters, 1) if np.isfinite(med_iters) else None,
                "Median Train RMSE (converged)": round(med_rmse, 4) if np.isfinite(med_rmse) else None,
                "Median Train RMSE (all trials)": round(float(df_s["train_rmse"].median()), 4),
            })
    df_multistart = pd.DataFrame(ms_rows)

    # Experiment 4: Raw (unscaled) vs. Standardized inputs on Pooled All Regions
    x0_pool_raw = build_good_guess(pooled["X_train_raw"], pooled["y_train_opt"], standardized=False)
    rows_raw, res_pool_raw = _run_suite(
        "4. Raw vs. Standardized", pooled, x0_pool_raw, cfg, use_raw=True,
        lin_tr_rmse=lin_baselines["pooled"]["train_rmse"],
        lin_te_rmse=lin_baselines["pooled"]["test_rmse"],
    )
    rows_std_comp = []
    for r in rows_pg:
        rc = r.copy()
        rc["Experiment"] = "4. Raw vs. Standardized"
        rows_std_comp.append(rc)
    df_scaling = pd.DataFrame(rows_std_comp + rows_raw)

    # Experiment 5: Finite-difference step-size test on the 8-parameter model
    x_eval_fd = res_pool_good["Levenberg-Exact"]["x"]
    df_fd_stepsize = run_fd_stepsize_experiment(pooled["X_train_std"], pooled["y_train_opt"], x_eval_fd)

    # Experiment 6: SVD conditioning at the final fit (Pooled Standardized, Pooled Raw, Region XI Standardized)
    svd_rows = []
    svd_spectra = {}
    for label, X_mat, res_lev in [
        ("Pooled All Regions (Standardized)", pooled["X_train_std"], res_pool_good["Levenberg-Exact"]),
        ("Pooled All Regions (Raw Unscaled)", pooled["X_train_raw"], res_pool_raw["Levenberg-Exact"]),
        (f"{region['name']} (Standardized)", region["X_train_std"], res_reg_good["Levenberg-Exact"]),
    ]:
        J_final = analytic_jacobian(X_mat, res_lev["x"])
        sv, cj, cjtj = svd_conditioning(J_final)
        svd_spectra[label] = sv
        svd_rows.append({
            "Case": label,
            "Params (p)": int(len(sv)),
            "sigma_max": round(float(sv[0]), 4),
            "sigma_min": float(f"{sv[-1]:.3e}"),
            "cond_2(J)": float(f"{cj:.3e}"),
            "cond_2(J^T J)": float(f"{cjtj:.3e}"),
        })
    df_svd = pd.DataFrame(svd_rows)

    # Experiment 7: SciPy LM sanity check
    scipy_rows = []
    for ds, x0, custom_res in [
        (pooled, x0_pool_good, res_pool_good["Levenberg-Exact"]),
        (region, x0_reg_good, res_reg_good["Levenberg-Exact"]),
    ]:
        sp = scipy_lm_sanity_check(ds["X_train_std"], ds["y_train_opt"], x0, ftol=cfg["tol_res"])
        sp_tr_rmse, _ = compute_metrics(
            ds["y_train_report"], predict_weather_gaussian(ds["X_train_std"], sp["x"]) * ds["y_scale"]
        )
        lv_tr_rmse, _ = compute_metrics(
            ds["y_train_report"], predict_weather_gaussian(ds["X_train_std"], custom_res["x"]) * ds["y_scale"]
        )
        scipy_rows.append({
            "Dataset": ds["name"],
            "Levenberg-Exact Train RMSE": round(lv_tr_rmse, 4),
            "SciPy LM Train RMSE": round(sp_tr_rmse, 4),
            "RMSE Diff": round(abs(lv_tr_rmse - sp_tr_rmse), 5),
            "SciPy Success": bool(sp["success"]),
        })
    df_scipy = pd.DataFrame(scipy_rows)

    # Physical-unit sweet-spot parameter table
    sweet_rows = []
    for ds, res_lev in [
        (pooled, res_pool_good["Levenberg-Exact"]),
        (region, res_reg_good["Levenberg-Exact"]),
    ]:
        phys = params_to_physical(res_lev["x"], ds["mean_X"], ds["std_X"], ds["y_scale"])
        sweet_rows.append({
            "Dataset": ds["name"],
            "Target Unit": ds["y_unit"],
            "c (baseline)": round(float(phys[0]), 4),
            "A (peak height)": round(float(phys[1]), 4),
            "T_opt (°C)": round(float(phys[2]), 2),
            "sigma_T (°C)": round(float(phys[3]), 2),
            "H_opt (g/kg)": round(float(phys[4]), 2),
            "sigma_H (g/kg)": round(float(phys[5]), 2),
            "R_opt (mm/wk)": round(float(phys[6]), 2),
            "sigma_R (mm/wk)": round(float(phys[7]), 2),
        })
    df_sweet_spot = pd.DataFrame(sweet_rows)

    # Actionable observed-domain weather thresholds & monthly risk calendars
    df_risk_thresholds, df_monthly_risk_reg, df_monthly_risk_pool = compute_actionable_risk_profile(
        data,
        res_pool_good["Levenberg-Exact"]["x"],
        res_reg_good["Levenberg-Exact"]["x"],
    )

    # Export CSV & JSON summaries
    df_all_runs = pd.concat([df_exp12, pd.DataFrame(rows_raw)], ignore_index=True)
    csv_path = output_dir / "results_summary.csv"
    sweet_csv_path = output_dir / "sweet_spot_parameters.csv"
    monthly_csv_path = output_dir / "region_xi_monthly_risk.csv"
    json_path = output_dir / "results_summary.json"

    df_all_runs.to_csv(csv_path, index=False)
    df_sweet_spot.to_csv(sweet_csv_path, index=False)
    df_monthly_risk_reg.to_csv(monthly_csv_path, index=False)

    payload = {
        "config": cfg,
        "flag_summary": data["flag_summary"].to_dict(orient="records"),
        "data_summary": data["summary_table"].to_dict(orient="records"),
        "linear_baselines": {
            k: {m: v for m, v in d.items() if m != "coef"} for k, d in lin_baselines.items()
        },
        "experiments_good_poor_raw": df_all_runs.to_dict(orient="records"),
        "scipy_sanity_check": df_scipy.to_dict(orient="records"),
        "multistart_summary": df_multistart.to_dict(orient="records"),
        "fd_stepsize_test": df_fd_stepsize.to_dict(orient="records"),
        "svd_conditioning_summary": df_svd.to_dict(orient="records"),
        "sweet_spot_parameters": df_sweet_spot.to_dict(orient="records"),
        "risk_thresholds": df_risk_thresholds.to_dict(orient="records"),
        "region_xi_monthly_risk": df_monthly_risk_reg.to_dict(orient="records"),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(payload), f, indent=2)

    return {
        "config": cfg,
        "linear_baselines": lin_baselines,
        "initial_guesses": {
            "pool_good": x0_pool_good,
            "pool_poor": x0_pool_poor,
            "pool_raw": x0_pool_raw,
            "reg_good": x0_reg_good,
            "reg_poor": x0_reg_poor,
        },
        "results": {
            "pool_good": res_pool_good,
            "pool_poor": res_pool_poor,
            "pool_raw": res_pool_raw,
            "reg_good": res_reg_good,
            "reg_poor": res_reg_poor,
        },
        "multistart_records": multistart_records,
        "svd_spectra": svd_spectra,
        "tables": {
            "exp12": df_exp12,
            "scipy": df_scipy,
            "multistart": df_multistart,
            "scaling": df_scaling,
            "fd_stepsize": df_fd_stepsize,
            "svd": df_svd,
            "sweet_spot": df_sweet_spot,
            "risk_thresholds": df_risk_thresholds,
            "monthly_risk_region": df_monthly_risk_reg,
            "monthly_risk_pooled": df_monthly_risk_pool,
        },
        "saved_files": {
            "csv": str(csv_path),
            "sweet_spot_csv": str(sweet_csv_path),
            "monthly_risk_csv": str(monthly_csv_path),
            "json": str(json_path),
        },
    }
