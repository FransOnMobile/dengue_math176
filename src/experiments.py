"""Region XI (Davao Region) NLLS experiment runners, early-warning analytics, and exports."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_loader import (
    MONTH_ABBR,
    build_lagged_region_dataset,
    params_to_physical,
)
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
    svd_identifiability,
)

PARAM_NAMES = ["c", "A", "T_opt", "sigma_T", "H_opt", "sigma_H", "R_opt", "sigma_R"]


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


def build_poor_guess(x_good, center_shifts=(-1.2, 1.2, -1.2), width_factors=(0.6, 1.8, 0.6)):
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
    """Run all 4 NLLS solvers on Region XI for one initial guess and scaling setup."""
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
        init_cond_j = res["history"]["cond_J"][0] if len(res["history"]["cond_J"]) > 0 else float("inf")
        rows.append({
            "Experiment": exp_label,
            "Scaling": "Raw" if use_raw else "Standardized",
            "Solver": solver_name,
            "Status": res["status"],
            "Reason": res["reason"],
            "Train RMSE": round(tr_rmse, 2),
            "Test RMSE": round(te_rmse, 2),
            "Train MAE": round(tr_mae, 2),
            "Test MAE": round(te_mae, 2),
            "Linear Train RMSE": round(lin_tr_rmse, 2) if lin_tr_rmse is not None else None,
            "Linear Test RMSE": round(lin_te_rmse, 2) if lin_te_rmse is not None else None,
            "Iterations": int(res["iterations"]),
            "Runtime (ms)": round(res["runtime_ms"], 2),
            "Init cond_2(J)": float(f"{init_cond_j:.3e}"),
            "Max cond_2(J)": float(f"{res['max_cond_J']:.3e}"),
            "Max cond_2(J^T J)": float(f"{res['max_cond_JTJ']:.3e}"),
        })
    return rows, results


def run_lag_sensitivity_experiment(data, config, lags=range(1, 9)):
    """Experiment 1: Evaluate Region XI NLLS vs. 3D Linear QR across 1–8 week lags."""
    df_raw_region = data["df_raw_region"]
    train_end_year = data["train_end_year"]
    rows = []

    for lag in lags:
        ds_l = build_lagged_region_dataset(
            df_raw_region, lag_weeks=int(lag), train_end_year=train_end_year
        )
        X_tr, X_te = ds_l["X_train_std"], ds_l["X_test_std"]
        y_tr_opt = ds_l["y_train_opt"]
        y_tr_rep, y_te_rep = ds_l["y_train_report"], ds_l["y_test_report"]
        y_scale = ds_l["y_scale"]

        lin_coef = fit_linear_baseline_qr(X_tr, y_tr_opt)
        lin_tr_pred = predict_linear_baseline(X_tr, lin_coef) * y_scale
        lin_te_pred = predict_linear_baseline(X_te, lin_coef) * y_scale
        lin_tr_rmse, _ = compute_metrics(y_tr_rep, lin_tr_pred)
        lin_te_rmse, _ = compute_metrics(y_te_rep, lin_te_pred)

        x0 = build_good_guess(X_tr, y_tr_opt, standardized=True)
        res = SOLVERS["Levenberg-Exact"](
            X_tr, y_tr_opt, x0, **_solver_kwargs(config, "Levenberg-Exact")
        )
        nl_tr_pred = predict_weather_gaussian(X_tr, res["x"]) * y_scale
        nl_te_pred = predict_weather_gaussian(X_te, res["x"]) * y_scale
        nl_tr_rmse, _ = compute_metrics(y_tr_rep, nl_tr_pred)
        nl_te_rmse, _ = compute_metrics(y_te_rep, nl_te_pred)

        r_tr = float(np.corrcoef(y_tr_rep, nl_tr_pred)[0, 1])
        r_te = float(np.corrcoef(y_te_rep, nl_te_pred)[0, 1])
        phys = params_to_physical(res["x"], ds_l["mean_X"], ds_l["std_X"], y_scale)

        rows.append({
            "Lag (weeks)": int(lag),
            "Train Rows": ds_l["n_train"],
            "NLLS Train RMSE": round(nl_tr_rmse, 2),
            "Linear Train RMSE": round(lin_tr_rmse, 2),
            "NLLS Test RMSE": round(nl_te_rmse, 2),
            "Linear Test RMSE": round(lin_te_rmse, 2),
            "Test Gain vs Linear (cases/wk)": round(lin_te_rmse - nl_te_rmse, 2),
            "Test Gain (%)": round(100.0 * (lin_te_rmse - nl_te_rmse) / lin_te_rmse, 2),
            "Train Corr (r)": round(r_tr, 3),
            "Test Corr (r)": round(r_te, 3),
            "Final cond_2(J)": float(f"{res['final_cond_J']:.3e}"),
            "H_opt (g/kg)": round(float(phys[4]), 2),
            "R_opt (mm/wk)": round(float(phys[6]), 1),
        })

    return pd.DataFrame(rows)


def run_fd_stepsize_experiment(X, y, x_eval):
    """Experiment 6: Relative 2-norm Jacobian error across h = 10^-1 ... 10^-15."""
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


def compute_region11_operational_analytics(data, x_fit_std, top_pct=85.0, mod_pct=50.0):
    """Build leak-free Region XI weather alert windows, 3-tier validation, and calendars.

    Alert tier cutoffs (Routine / Moderate Watch / High-Risk Alert) are calibrated
    strictly on the 2016–2023 training predictions so 2024–2025 performance is a
    genuine out-of-sample test of early-warning utility.
    """
    ds = data["region"]
    train_end = data["train_end_year"]
    lag = data["lag_weeks"]

    df = ds["df_clean"].copy()
    X_all_raw = df[["T_lag", "H_lag", "R_lag"]].to_numpy(dtype=float)
    X_all_std = (X_all_raw - ds["mean_X"]) / ds["std_X"]
    df["y_hat"] = predict_weather_gaussian(X_all_std, x_fit_std) * ds["y_scale"]

    # Leak-free cutoffs strictly from training period (<= 2023)
    tr_preds = df.loc[df["YR"] <= train_end, "y_hat"].to_numpy(dtype=float)
    cutoff_mod = float(np.percentile(tr_preds, mod_pct))
    cutoff_high = float(np.percentile(tr_preds, top_pct))

    df["Alert_Tier"] = np.where(
        df["y_hat"] >= cutoff_high,
        "High-Risk Alert",
        np.where(df["y_hat"] >= cutoff_mod, "Moderate Watch", "Routine / Low"),
    )
    df["Is_High_Risk"] = df["y_hat"] >= cutoff_high

    # 1. Observed-domain High-Risk Weather Window (10th–90th percentile of High-Risk weeks)
    hi = df[df["Is_High_Risk"]].copy()
    peak_row = df.loc[df["y_hat"].idxmax()]

    risk_band = {
        "T_p10": float(np.percentile(hi["T_lag"], 10)),
        "T_med": float(hi["T_lag"].median()),
        "T_p90": float(np.percentile(hi["T_lag"], 90)),
        "H_p10": float(np.percentile(hi["H_lag"], 10)),
        "H_med": float(hi["H_lag"].median()),
        "H_p90": float(np.percentile(hi["H_lag"], 90)),
        "R_p10": float(np.percentile(hi["R_lag"], 10)),
        "R_med": float(hi["R_lag"].median()),
        "R_p90": float(np.percentile(hi["R_lag"], 90)),
        "cutoff_mod": cutoff_mod,
        "cutoff_high": cutoff_high,
        "peak_T": float(peak_row["T_lag"]),
        "peak_H": float(peak_row["H_lag"]),
        "peak_R": float(peak_row["R_lag"]),
        "peak_pred": float(peak_row["y_hat"]),
        "peak_yr": int(peak_row["YR"]),
        "peak_wn": int(peak_row["WN"]),
        "peak_actual": int(peak_row["DC_DOH"]),
    }

    df_risk_thresholds = pd.DataFrame([
        {
            "Weather Driver": f"Temperature ({lag}-wk lag)",
            "Unit": "°C",
            "Observed Region XI Range": f"{df['T_lag'].min():.2f} – {df['T_lag'].max():.2f}",
            "High-Risk Window (10th–90th pct)": f"{risk_band['T_p10']:.2f} – {risk_band['T_p90']:.2f}",
            "High-Risk Median": round(risk_band["T_med"], 2),
            "Peak-Risk Week Value": round(risk_band["peak_T"], 2),
            "Operational Interpretation": "Moderate-warm equatorial band; avoids cooler (<24 °C) & hot dry spells (>26 °C)",
        },
        {
            "Weather Driver": f"Specific Humidity ({lag}-wk lag)",
            "Unit": "g/kg",
            "Observed Region XI Range": f"{df['H_lag'].min():.2f} – {df['H_lag'].max():.2f}",
            "High-Risk Window (10th–90th pct)": f"{risk_band['H_p10']:.2f} – {risk_band['H_p90']:.2f}",
            "High-Risk Median": round(risk_band["H_med"], 2),
            "Peak-Risk Week Value": round(risk_band["peak_H"], 2),
            "Operational Interpretation": "Primary nonlinear cliff: cases more than double once humidity crosses >= 17.7 g/kg",
        },
        {
            "Weather Driver": f"Weekly Rainfall ({lag}-wk lag)",
            "Unit": "mm/week",
            "Observed Region XI Range": f"{df['R_lag'].min():.1f} – {df['R_lag'].max():.1f}",
            "High-Risk Window (10th–90th pct)": f"{risk_band['R_p10']:.1f} – {risk_band['R_p90']:.1f}",
            "High-Risk Median": round(risk_band["R_med"], 1),
            "Peak-Risk Week Value": round(risk_band["peak_R"], 1),
            "Operational Interpretation": "Moderate sustained rain creates standing water without heavy downpour (>100 mm) flushing",
        },
    ])

    # 2. 3-Tier Alert Validation Table (Train, Unseen Test 2024–2025, All Years)
    tier_order = ["Routine / Low", "Moderate Watch", "High-Risk Alert"]
    val_rows = []
    for split_label, sub in [
        ("Train (2016–2023)", df[df["YR"] <= train_end]),
        ("Unseen Test (2024–2025)", df[df["YR"] > train_end]),
        ("All Clean Years (2016–2025)", df),
    ]:
        non_hi_mean = float(sub.loc[~sub["Is_High_Risk"], "DC_DOH"].mean())
        for tier in tier_order:
            t_sub = sub[sub["Alert_Tier"] == tier]
            mean_c = float(t_sub["DC_DOH"].mean()) if len(t_sub) > 0 else np.nan
            med_c = float(t_sub["DC_DOH"].median()) if len(t_sub) > 0 else np.nan
            p90_c = float(np.percentile(t_sub["DC_DOH"], 90)) if len(t_sub) > 0 else np.nan
            max_c = int(t_sub["DC_DOH"].max()) if len(t_sub) > 0 else 0
            pct_300 = 100.0 * float(np.mean(t_sub["DC_DOH"] >= 300)) if len(t_sub) > 0 else np.nan
            val_rows.append({
                "Split": split_label,
                "Alert Tier": tier,
                "Weeks (n)": int(len(t_sub)),
                "Mean Actual Cases/wk": round(mean_c, 1),
                "Median Cases/wk": round(med_c, 1),
                "90th Pct Cases/wk": round(p90_c, 1),
                "Peak Cases/wk": max_c,
                "Weeks >= 300 Cases (%)": round(pct_300, 1),
                "High-Risk vs Non-High-Risk Ratio": (
                    round(mean_c / non_hi_mean, 2) if tier == "High-Risk Alert" else None
                ),
            })
    df_alert_validation = pd.DataFrame(val_rows)

    # 3. Dual-Timeline Monthly Surveillance Calendar (Weather Trigger Month vs. Case Month)
    m_case = (
        df.groupby("Month_Num", as_index=False)
        .agg(
            Month=("Month", "first"),
            Case_Month_Alert_Pct=("Is_High_Risk", lambda s: round(100.0 * float(np.mean(s)), 1)),
            Mean_NLLS_Pred=("y_hat", lambda s: round(float(np.mean(s)), 1)),
            Mean_Actual_Cases=("DC_DOH", lambda s: round(float(np.mean(s)), 1)),
            Peak_Actual_Cases=("DC_DOH", "max"),
        )
    )
    m_trig = (
        df.groupby("Trig_Month_Num", as_index=False)
        .agg(
            Weather_Trigger_Pct=("Is_High_Risk", lambda s: round(100.0 * float(np.mean(s)), 1)),
            Mean_T_C=("T_lag", lambda s: round(float(np.mean(s)), 2)),
            Mean_H_gkg=("H_lag", lambda s: round(float(np.mean(s)), 2)),
            Mean_R_mmwk=("R_lag", lambda s: round(float(np.mean(s)), 1)),
        )
        .rename(columns={"Trig_Month_Num": "Month_Num"})
    )
    df_monthly = (
        m_case.merge(m_trig, on="Month_Num", how="left")
        .sort_values("Month_Num")
        .drop(columns=["Month_Num"])
        .rename(columns={
            "Weather_Trigger_Pct": "Weather Trigger Weeks (%)",
            "Case_Month_Alert_Pct": f"Case-Month Alerts (from {lag}w prior, %)",
            "Mean_NLLS_Pred": "Mean NLLS Pred (cases/wk)",
            "Mean_Actual_Cases": "Mean Actual Cases/wk",
            "Peak_Actual_Cases": "Peak Actual Cases/wk",
            "Mean_T_C": "Mean Weather Temp (°C)",
            "Mean_H_gkg": "Mean Weather Humidity (g/kg)",
            "Mean_R_mmwk": "Mean Weather Rainfall (mm/wk)",
        })
    )
    df_monthly = df_monthly[[
        "Month",
        "Weather Trigger Weeks (%)",
        f"Case-Month Alerts (from {lag}w prior, %)",
        "Mean NLLS Pred (cases/wk)",
        "Mean Actual Cases/wk",
        "Peak Actual Cases/wk",
        "Mean Weather Temp (°C)",
        "Mean Weather Humidity (g/kg)",
        "Mean Weather Rainfall (mm/wk)",
    ]].reset_index(drop=True)

    # 4. Year-by-Year Region XI Outbreak vs. High-Risk Weather Summary (2016–2025)
    yr_rows = []
    for yr_val, grp in df.groupby("YR"):
        hi_sub = grp[grp["Is_High_Risk"]]
        lo_sub = grp[~grp["Is_High_Risk"]]
        yr_rows.append({
            "Year": int(yr_val),
            "Split": "Train" if yr_val <= train_end else "Test (Unseen)",
            "Clean Weeks": int(len(grp)),
            "Total Dengue Cases": int(grp["DC_DOH"].sum()),
            "Mean Cases/wk": round(float(grp["DC_DOH"].mean()), 1),
            "Peak Cases/wk": int(grp["DC_DOH"].max()),
            "High-Risk Weather Weeks": int(len(hi_sub)),
            "Weeks Humidity >= 17.7 g/kg (%)": round(100.0 * float(np.mean(grp["H_lag"] >= 17.7)), 1),
            "Mean Cases (High-Risk Wks)": round(float(hi_sub["DC_DOH"].mean()), 1) if len(hi_sub) > 0 else None,
            "Mean Cases (Other Wks)": round(float(lo_sub["DC_DOH"].mean()), 1) if len(lo_sub) > 0 else None,
        })
    df_annual = pd.DataFrame(yr_rows)

    annual_stats = {
        "pearson_hi_weeks_vs_total_cases": round(
            float(df_annual["High-Risk Weather Weeks"].corr(df_annual["Total Dengue Cases"])), 3
        ),
        "spearman_hi_weeks_vs_total_cases": round(
            float(df_annual["High-Risk Weather Weeks"].corr(df_annual["Total Dengue Cases"], method="spearman")), 3
        ),
        "pearson_hi_weeks_vs_peak_cases": round(
            float(df_annual["High-Risk Weather Weeks"].corr(df_annual["Peak Cases/wk"])), 3
        ),
    }

    # 5. 1D Binned Weather-Response Profiles (revealing sharp nonlinear thresholds)
    binned_profiles = {}
    bin_specs = [
        ("T_lag", [22.5, 24.0, 24.5, 25.0, 25.5, 27.0], ["<=24.0", "24.0–24.5", "24.5–25.0", "25.0–25.5", ">25.5"]),
        ("H_lag", [14.0, 16.5, 17.0, 17.5, 17.7, 18.0, 18.5], ["<=16.5", "16.5–17.0", "17.0–17.5", "17.5–17.7", "17.7–18.0", ">18.0"]),
        ("R_lag", [0.0, 25.0, 50.0, 75.0, 100.0, 185.0], ["0–25", "25–50", "50–75", "75–100", ">100"]),
    ]
    for col, edges, labels in bin_specs:
        b = pd.cut(df[col], bins=edges, labels=labels, include_lowest=True)
        g = (
            df.groupby(b, observed=False)
            .agg(
                Weeks=("DC_DOH", "count"),
                Mean_Actual=("DC_DOH", lambda s: round(float(s.mean()), 1)),
                Median_Actual=("DC_DOH", lambda s: round(float(s.median()), 1)),
                Mean_NLLS_Pred=("y_hat", lambda s: round(float(s.mean()), 1)),
            )
            .reset_index()
            .rename(columns={col: "Bin"})
        )
        binned_profiles[col] = g

    return {
        "df_scored": df,
        "risk_band": risk_band,
        "annual_stats": annual_stats,
        "df_risk_thresholds": df_risk_thresholds,
        "df_alert_validation": df_alert_validation,
        "df_monthly": df_monthly,
        "df_annual": df_annual,
        "binned_profiles": binned_profiles,
    }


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
    """Run all Region XI numerical & operational experiments and export CSV/JSON summaries."""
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

    region = data["region"]

    # Experiment 1: Lag Sensitivity Analysis (1–8 weeks)
    df_lag_sweep = run_lag_sensitivity_experiment(data, cfg, lags=range(1, 9))

    # 3D Linear Least-Squares baseline via thin QR (FNC Ch. 3.3)
    lin_coef = fit_linear_baseline_qr(region["X_train_std"], region["y_train_opt"])
    lin_tr_pred = predict_linear_baseline(region["X_train_std"], lin_coef) * region["y_scale"]
    lin_te_pred = predict_linear_baseline(region["X_test_std"], lin_coef) * region["y_scale"]
    lin_tr_rmse, lin_tr_mae = compute_metrics(region["y_train_report"], lin_tr_pred)
    lin_te_rmse, lin_te_mae = compute_metrics(region["y_test_report"], lin_te_pred)
    lin_baseline = {
        "coef": lin_coef,
        "train_rmse": lin_tr_rmse,
        "test_rmse": lin_te_rmse,
        "train_mae": lin_tr_mae,
        "test_mae": lin_te_mae,
    }

    # Initial guesses on Region XI
    x0_good = build_good_guess(region["X_train_std"], region["y_train_opt"], standardized=True)
    x0_poor = build_poor_guess(x0_good, center_shifts=(-1.2, 1.2, -1.2), width_factors=(0.6, 1.8, 0.6))
    x0_extreme = build_poor_guess(x0_good, center_shifts=(-2.2, 2.2, -2.0), width_factors=(0.4, 2.5, 0.4))
    x0_raw = build_good_guess(region["X_train_raw"], region["y_train_opt"], standardized=False)

    # Experiment 2: Good vs. Poor Initial Guesses (Standardized)
    rows_good, res_good = _run_suite(
        "2a. Good Init", region, x0_good, cfg, use_raw=False,
        lin_tr_rmse=lin_tr_rmse, lin_te_rmse=lin_te_rmse,
    )
    rows_poor, res_poor = _run_suite(
        "2b. Poor Init", region, x0_poor, cfg, use_raw=False,
        lin_tr_rmse=lin_tr_rmse, lin_te_rmse=lin_te_rmse,
    )
    rows_extreme, res_extreme = _run_suite(
        "2c. Extreme Shift (Diagnostic)", region, x0_extreme, cfg, use_raw=False,
        lin_tr_rmse=lin_tr_rmse, lin_te_rmse=lin_te_rmse,
    )
    df_exp_init = pd.DataFrame(rows_good + rows_poor)

    # Experiment 3: SciPy LM Sanity Check
    sp = scipy_lm_sanity_check(
        region["X_train_std"], region["y_train_opt"], x0_good, ftol=cfg["tol_res"]
    )
    sp_tr_rmse, _ = compute_metrics(
        region["y_train_report"],
        predict_weather_gaussian(region["X_train_std"], sp["x"]) * region["y_scale"],
    )
    lv_tr_rmse, _ = compute_metrics(
        region["y_train_report"],
        predict_weather_gaussian(region["X_train_std"], res_good["Levenberg-Exact"]["x"]) * region["y_scale"],
    )
    df_scipy = pd.DataFrame([{
        "Dataset": region["name"],
        "Lag (weeks)": data["lag_weeks"],
        "Levenberg-Exact Train RMSE": round(lv_tr_rmse, 4),
        "SciPy LM Train RMSE": round(sp_tr_rmse, 4),
        "RMSE Diff (cases/wk)": round(abs(lv_tr_rmse - sp_tr_rmse), 5),
        "SciPy Success": bool(sp["success"]),
    }])

    # Experiment 4: 50-Trial Multi-Start Sensitivity Test (seed = 42)
    multistart_records = {s: [] for s in SOLVERS}
    X_tr, y_tr_opt = region["X_train_std"], region["y_train_opt"]
    y_tr_rep, y_scale = region["y_train_report"], region["y_scale"]

    for trial in range(cfg["n_multistart"]):
        x_rand = x0_good.copy()
        x_rand[0] = max(0.01, x_rand[0] * rng.uniform(0.6, 1.4))
        x_rand[1] = max(0.05, x_rand[1] * rng.uniform(0.6, 1.4))
        x_rand[[2, 4, 6]] = x_rand[[2, 4, 6]] + rng.uniform(-1.5, 1.5, size=3)
        x_rand[[3, 5, 7]] = np.clip(x_rand[[3, 5, 7]] * rng.uniform(0.6, 1.8, size=3), 0.3, 4.0)

        for solver_name, solver_fn in SOLVERS.items():
            res = solver_fn(X_tr, y_tr_opt, x_rand, **_solver_kwargs(cfg, solver_name))
            tr_pred = predict_weather_gaussian(X_tr, res["x"]) * y_scale
            tr_rmse, _ = compute_metrics(y_tr_rep, tr_pred)
            multistart_records[solver_name].append({
                "trial": trial,
                "status": res["status"],
                "converged": res["status"] == "converged",
                "iterations": int(res["iterations"]),
                "train_rmse": tr_rmse,
                "runtime_ms": res["runtime_ms"],
            })

    ms_rows = []
    for solver_name in SOLVERS:
        df_s = pd.DataFrame(multistart_records[solver_name])
        conv_df = df_s[df_s["converged"]]
        success_rate = 100.0 * len(conv_df) / len(df_s)
        med_iters = float(conv_df["iterations"].median()) if len(conv_df) > 0 else np.nan
        med_rmse = float(conv_df["train_rmse"].median()) if len(conv_df) > 0 else np.nan
        ms_rows.append({
            "Solver": solver_name,
            "Trials": int(cfg["n_multistart"]),
            "Converged": int(len(conv_df)),
            "Success Rate (%)": round(success_rate, 1),
            "Median Iters (converged)": round(med_iters, 1) if np.isfinite(med_iters) else None,
            "Median Train RMSE (converged)": round(med_rmse, 2) if np.isfinite(med_rmse) else None,
            "Median Train RMSE (all trials)": round(float(df_s["train_rmse"].median()), 2),
        })
    df_multistart = pd.DataFrame(ms_rows)

    # Experiment 5: Raw Unscaled vs. Standardized Inputs on Region XI
    rows_raw, res_raw = _run_suite(
        "5. Raw vs. Standardized", region, x0_raw, cfg, use_raw=True,
        lin_tr_rmse=lin_tr_rmse, lin_te_rmse=lin_te_rmse,
    )
    rows_std_comp = []
    for r in rows_good:
        rc = r.copy()
        rc["Experiment"] = "5. Raw vs. Standardized"
        rows_std_comp.append(rc)
    df_scaling = pd.DataFrame(rows_std_comp + rows_raw)

    # Experiment 6: Finite-Difference Step-Size Sweep on Region XI
    x_eval_fd = res_good["Levenberg-Exact"]["x"]
    df_fd_stepsize = run_fd_stepsize_experiment(X_tr, y_tr_opt, x_eval_fd)

    # Experiment 7: SVD Conditioning & Right Singular Vector Parameter Identifiability (FNC Ch. 7.3)
    svd_rows = []
    svd_spectra = {}
    svd_vt_std = None
    for label, X_mat, res_lev in [
        ("Region XI (Standardized)", region["X_train_std"], res_good["Levenberg-Exact"]),
        ("Region XI (Raw Unscaled)", region["X_train_raw"], res_raw["Levenberg-Exact"]),
    ]:
        J_final = analytic_jacobian(X_mat, res_lev["x"])
        sv, Vt, cj, cjtj = svd_identifiability(J_final)
        svd_spectra[label] = sv
        if "Standardized" in label:
            svd_vt_std = Vt
        svd_rows.append({
            "Case": label,
            "Params (p)": int(len(sv)),
            "sigma_max (s1)": round(float(sv[0]), 4),
            "sigma_min (s8)": float(f"{sv[-1]:.3e}"),
            "cond_2(J)": float(f"{cj:.3e}"),
            "cond_2(J^T J)": float(f"{cjtj:.3e}"),
        })
    df_svd = pd.DataFrame(svd_rows)

    # Dynamically format actual singular value headers so they are always exact
    s7_val = svd_spectra["Region XI (Standardized)"][-2]
    s8_val = svd_spectra["Region XI (Standardized)"][-1]
    df_svd_loadings = pd.DataFrame({
        "Parameter": PARAM_NAMES,
        f"v_7 (sigma_7 = {s7_val:.2e})": np.round(svd_vt_std[-2], 4),
        f"v_8 (sigma_8 = {s8_val:.2e}, weakest)": np.round(svd_vt_std[-1], 4),
        "|v_8| Weight": np.round(np.abs(svd_vt_std[-1]), 4),
    })

    # Fitted physical-unit sweet-spot parameters table
    phys = params_to_physical(
        res_good["Levenberg-Exact"]["x"], region["mean_X"], region["std_X"], region["y_scale"]
    )
    df_sweet_spot = pd.DataFrame([{
        "Region": region["name"],
        "Lag (weeks)": data["lag_weeks"],
        "c (baseline cases/wk)": round(float(phys[0]), 2),
        "A (unconstrained peak)": round(float(phys[1]), 1),
        "T_opt (°C, unconstrained)": round(float(phys[2]), 2),
        "sigma_T (°C)": round(float(phys[3]), 2),
        "H_opt (g/kg)": round(float(phys[4]), 2),
        "sigma_H (g/kg)": round(float(phys[5]), 2),
        "R_opt (mm/wk)": round(float(phys[6]), 2),
        "sigma_R (mm/wk)": round(float(phys[7]), 2),
    }])

    # Experiment 8: Region XI Operational Risk Windows, 3-Tier Validation, Calendars & Annual Stats
    ops = compute_region11_operational_analytics(
        data, res_good["Levenberg-Exact"]["x"], top_pct=85.0, mod_pct=50.0
    )

    # Export clean Region XI CSV & JSON summaries
    df_all_runs = pd.concat(
        [df_exp_init, pd.DataFrame(rows_extreme), pd.DataFrame(rows_raw)],
        ignore_index=True,
    )
    csv_path = output_dir / "results_summary.csv"
    lag_csv_path = output_dir / "lag_sensitivity.csv"
    sweet_csv_path = output_dir / "sweet_spot_parameters.csv"
    monthly_csv_path = output_dir / "region11_monthly_calendar.csv"
    annual_csv_path = output_dir / "region11_annual_summary.csv"
    alert_csv_path = output_dir / "region11_alert_validation.csv"
    json_path = output_dir / "results_summary.json"

    df_all_runs.to_csv(csv_path, index=False)
    df_lag_sweep.to_csv(lag_csv_path, index=False)
    df_sweet_spot.to_csv(sweet_csv_path, index=False)
    ops["df_monthly"].to_csv(monthly_csv_path, index=False)
    ops["df_annual"].to_csv(annual_csv_path, index=False)
    ops["df_alert_validation"].to_csv(alert_csv_path, index=False)

    payload = {
        "project_title": "Identifying High-Risk Weather Windows for Dengue Outbreaks in Region 11 via Nonlinear Least Squares",
        "region": region["name"],
        "lag_weeks": data["lag_weeks"],
        "config": cfg,
        "flag_summary": data["flag_summary"].to_dict(orient="records"),
        "data_summary": data["summary_table"].to_dict(orient="records"),
        "lag_sensitivity": df_lag_sweep.to_dict(orient="records"),
        "linear_baseline": {k: v for k, v in lin_baseline.items() if k != "coef"},
        "solver_experiments": df_all_runs.to_dict(orient="records"),
        "scipy_sanity_check": df_scipy.to_dict(orient="records"),
        "multistart_summary": df_multistart.to_dict(orient="records"),
        "fd_stepsize_test": df_fd_stepsize.to_dict(orient="records"),
        "svd_conditioning_summary": df_svd.to_dict(orient="records"),
        "svd_identifiability_loadings": df_svd_loadings.to_dict(orient="records"),
        "sweet_spot_parameters": df_sweet_spot.to_dict(orient="records"),
        "risk_band_metrics": ops["risk_band"],
        "risk_thresholds": ops["df_risk_thresholds"].to_dict(orient="records"),
        "alert_tier_validation": ops["df_alert_validation"].to_dict(orient="records"),
        "monthly_calendar": ops["df_monthly"].to_dict(orient="records"),
        "annual_summary": ops["df_annual"].to_dict(orient="records"),
        "annual_correlations": ops["annual_stats"],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(payload), f, indent=2)

    return {
        "config": cfg,
        "linear_baseline": lin_baseline,
        "initial_guesses": {
            "good": x0_good,
            "poor": x0_poor,
            "extreme": x0_extreme,
            "raw": x0_raw,
        },
        "results": {
            "good": res_good,
            "poor": res_poor,
            "extreme": res_extreme,
            "raw": res_raw,
        },
        "multistart_records": multistart_records,
        "svd_spectra": svd_spectra,
        "svd_vt_std": svd_vt_std,
        "operational": ops,
        "tables": {
            "lag_sweep": df_lag_sweep,
            "exp_init": df_exp_init,
            "exp_extreme": pd.DataFrame(rows_extreme),
            "scipy": df_scipy,
            "multistart": df_multistart,
            "scaling": df_scaling,
            "fd_stepsize": df_fd_stepsize,
            "svd": df_svd,
            "svd_loadings": df_svd_loadings,
            "sweet_spot": df_sweet_spot,
            "risk_thresholds": ops["df_risk_thresholds"],
            "alert_validation": ops["df_alert_validation"],
            "monthly_calendar": ops["df_monthly"],
            "annual_summary": ops["df_annual"],
            "binned_profiles": ops["binned_profiles"],
        },
        "saved_files": {
            "results_csv": str(csv_path),
            "lag_csv": str(lag_csv_path),
            "sweet_spot_csv": str(sweet_csv_path),
            "monthly_csv": str(monthly_csv_path),
            "annual_csv": str(annual_csv_path),
            "alert_csv": str(alert_csv_path),
            "json": str(json_path),
        },
    }
