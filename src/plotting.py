"""Publication-ready standalone 300 DPI plotting suite for Region XI dengue NLLS analysis."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from src.data_loader import params_to_physical
from src.model import predict_weather_gaussian

# Colorblind-friendly Okabe-Ito palette
COLORS = {
    "GN-Normal": "#D55E00",        # Vermilion
    "GN-QR": "#E69F00",            # Orange
    "Levenberg-Exact": "#0072B2",  # Blue
    "Levenberg-FD": "#009E73",     # Bluish green
    "Forward": "#D55E00",
    "Central": "#0072B2",
    "Standardized": "#0072B2",
    "Raw": "#D55E00",
    "Linear": "#7F7F7F",
    "Low": "#56B4E9",
    "Moderate": "#E69F00",
    "High": "#D55E00",
    "Actual": "#1A1A1A",
}

LINE_STYLES = {
    "GN-Normal": "--",
    "GN-QR": "-.",
    "Levenberg-Exact": "-",
    "Levenberg-FD": ":",
}


def apply_plot_style():
    """Apply clean, readable matplotlib styling suited for reports and presentations."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.8,
        "legend.fontsize": 8.4,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_region11_timeseries(data, exp_out, fig_dir="outputs/figures"):
    """Fig 1: Region XI 2016–2025 weekly dengue timeline vs. lagged NLLS risk & alerts."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = exp_out["operational"]["df_scored"].copy()
    rb = exp_out["operational"]["risk_band"]
    lag = data["lag_weeks"]

    # Continuous fractional year axis for clean time plotting with explicit 2020-2021 gap
    df["t_yr"] = df["YR"] + (df["WN"] - 0.5) / 52.0
    pre_gap = df[df["YR"] <= 2019]
    post_gap = df[df["YR"] >= 2022]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))

    # Shade 2020–2021 data gap
    ax.axvspan(2020.0, 2022.0, color="#EAEAEA", alpha=0.95, zorder=0)
    ax.text(
        2021.0, 740, "2020–2021\nAbsent in DOH\nRegional Sheet",
        ha="center", va="center", fontsize=8.5, color="#555555", fontweight="bold",
    )

    # Shade individual High-Risk Weather Alert weeks
    for _, row in df[df["Is_High_Risk"]].iterrows():
        ax.axvspan(row["t_yr"] - 0.01, row["t_yr"] + 0.01, color="#D55E00", alpha=0.18, zorder=1)

    # Plot pre-gap and post-gap segments separately so no misleading bridge crosses 2020–2021
    for i, seg in enumerate([pre_gap, post_gap]):
        ax.plot(
            seg["t_yr"], seg["DC_DOH"], color=COLORS["Actual"], lw=1.45, zorder=3,
            label="Actual weekly dengue cases (DOH)" if i == 0 else None,
        )
        ax.plot(
            seg["t_yr"], seg["y_hat"], color=COLORS["Levenberg-Exact"], lw=1.85, zorder=4,
            label=f"NLLS predicted risk ({lag}-wk weather lag)" if i == 0 else None,
        )

    # High-risk cutoff line and Train/Test split line
    ax.axhline(
        rb["cutoff_high"], color="#D55E00", ls="--", lw=1.2, zorder=2,
        label=f"High-Risk Alert threshold ({rb['cutoff_high']:.1f} cases/wk, train 85th pct)",
    )
    ax.axvline(2024.0, color="#009E73", ls=":", lw=1.8, zorder=5)
    ax.text(
        2024.06, 1345, "Unseen Test (2024–2025)",
        color="#007A59", fontsize=8.4, fontweight="bold", va="top",
    )
    ax.text(
        2023.92, 1345, "Training (2016–2023)",
        color="#333333", fontsize=8.4, fontweight="bold", va="top", ha="right",
    )

    # Annotate historic August 2024 outbreak peak
    peak_idx = df["DC_DOH"].idxmax()
    pk = df.loc[peak_idx]
    ax.annotate(
        f"Record peak: {int(pk['DC_DOH']):,} cases/wk\n({int(pk['YR'])} W{int(pk['WN'])}; flagged {lag} wks prior)",
        xy=(pk["t_yr"], pk["DC_DOH"]),
        xytext=(2022.08, 1020),
        fontsize=8.1,
        fontweight="bold",
        color="#9B2C00",
        arrowprops=dict(arrowstyle="->", color="#9B2C00", lw=1.2, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F0", edgecolor="#D55E00", alpha=0.95),
    )

    # Custom legend entry for high-risk shading
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#D55E00", alpha=0.25, label="High-Risk Weather Alert week"))
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.94, fontsize=8.0)

    ax.set_xlim(2016.0, 2026.05)
    ax.set_ylim(0, 1410)
    ax.set_xticks(range(2016, 2026))
    ax.set_xlabel("Calendar Year (Weekly Surveillance)")
    ax.set_ylabel("Weekly Dengue Cases (Region XI)")
    ax.set_title(
        f"Region XI (Davao Region): Weekly Dengue Surveillance vs. {lag}-Week Lagged NLLS Weather Risk (2016–2025)",
        fontweight="bold",
    )

    fig.savefig(fig_dir / "fig1_region11_timeseries.png", bbox_inches="tight")
    return fig


def plot_lag_sensitivity(exp_out, fig_dir="outputs/figures"):
    """Fig 2: Lag Selection Study (1–8 weeks) comparing RMSE and Jacobian conditioning."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_lag = exp_out["tables"]["lag_sweep"]
    lags = df_lag["Lag (weeks)"].to_numpy()
    best_lag = int(df_lag.loc[df_lag["NLLS Test RMSE"].idxmin(), "Lag (weeks)"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # Panel A: Train & Test RMSE vs Lag
    ax1.plot(lags, df_lag["NLLS Train RMSE"], "o-", color=COLORS["Standardized"], lw=2.1, ms=5.5, label="3D Gaussian NLLS (Train 2016–2023)")
    ax1.plot(lags, df_lag["Linear Train RMSE"], "o--", color=COLORS["Linear"], lw=1.6, ms=4.5, alpha=0.85, label="3D Linear QR (Train 2016–2023)")
    ax1.plot(lags, df_lag["NLLS Test RMSE"], "s-", color=COLORS["High"], lw=2.1, ms=5.5, label="3D Gaussian NLLS (Test 2024–2025)")
    ax1.plot(lags, df_lag["Linear Test RMSE"], "s--", color="#B0B0B0", lw=1.6, ms=4.5, label="3D Linear QR (Test 2024–2025)")
    ax1.axvline(best_lag, color="#009E73", ls=":", lw=1.8, label=f"Selected lead time ({best_lag} weeks)")

    ax1.set_xticks(lags)
    ax1.set_xlabel("Weather-to-Case Lead Time / Lag (weeks)")
    ax1.set_ylabel("RMSE (Weekly Dengue Cases)")
    ax1.set_title("A. Prediction Error Across Weather Lags (Region XI)", fontweight="bold")
    ax1.legend(loc="center right", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel B: Final Jacobian Conditioning vs Lag
    conds = df_lag["Final cond_2(J)"].to_numpy()
    bar_cols = ["#009E73" if int(l) == best_lag else "#56B4E9" for l in lags]
    ax2.bar(lags, conds, color=bar_cols, edgecolor="#222222", lw=0.8, width=0.62, alpha=0.9)
    ax2.set_yscale("log")
    for l, c in zip(lags, conds):
        ax2.text(l, c * 1.18, f"{c:.1e}", ha="center", va="bottom", fontsize=7.2, rotation=22)

    ax2.set_xticks(lags)
    ax2.set_ylim(min(conds) * 0.4, max(conds) * 4.2)
    ax2.set_xlabel("Weather-to-Case Lead Time / Lag (weeks)")
    ax2.set_ylabel(r"Final $\mathrm{cond}_2(J)$ (log scale, lower is steadier)")
    ax2.set_title("B. Numerical Conditioning Across Lags (Region XI)", fontweight="bold")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(fig_dir / "fig2_lag_sensitivity.png", bbox_inches="tight")
    return fig


def plot_convergence(exp_out, fig_dir="outputs/figures"):
    """Fig 3a & 3b: Standalone residual norm and step norm convergence plots (Poor Init, Region XI)."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    res_poor = exp_out["results"]["poor"]
    tol_step = exp_out["config"]["tol_step"]

    fig_res, ax1 = plt.subplots(figsize=(6.8, 4.3))
    for solver_name in ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]:
        res = res_poor[solver_name]
        r_vals = np.maximum(res["history"]["res_norm"], 1e-16)
        it_r = np.arange(len(r_vals))
        ax1.semilogy(
            it_r, r_vals, color=COLORS[solver_name], ls=LINE_STYLES[solver_name],
            lw=2.0, marker="o", ms=3.5, markevery=max(1, len(it_r) // 12),
            label=f"{solver_name} ({res['status']}, {res['iterations']} iters)",
        )
    ax1.set_title("Region XI: Residual 2-Norm vs. Iteration from Poor Start", fontweight="bold")
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel(r"Scaled Residual 2-Norm $\|r_k\|_2$")
    ax1.legend(loc="best", frameon=True, framealpha=0.92)
    fig_res.savefig(fig_dir / "fig3a_convergence_residual.png", bbox_inches="tight")

    fig_step, ax2 = plt.subplots(figsize=(6.8, 4.3))
    for solver_name in ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]:
        res = res_poor[solver_name]
        s_vals = res["history"]["step_norm"]
        if len(s_vals) > 0:
            s_arr = np.maximum(s_vals, 1e-16)
            it_s = np.arange(1, len(s_arr) + 1)
            ax2.semilogy(
                it_s, s_arr, color=COLORS[solver_name], ls=LINE_STYLES[solver_name],
                lw=2.0, marker="o", ms=3.5, markevery=max(1, len(it_s) // 12),
                label=f"{solver_name} ({res['status']})",
            )
    ax2.axhline(tol_step, color="#555555", ls="--", lw=1.0, label=f"Step tolerance ({tol_step:.0e})")
    ax2.set_title("Region XI: Step 2-Norm vs. Iteration from Poor Start", fontweight="bold")
    ax2.set_xlabel("Iteration k")
    ax2.set_ylabel(r"Step 2-Norm $\|s_k\|_2$")
    ax2.legend(loc="best", frameon=True, framealpha=0.92)
    fig_step.savefig(fig_dir / "fig3b_convergence_step.png", bbox_inches="tight")

    return fig_res, fig_step


def plot_multistart(exp_out, fig_dir="outputs/figures"):
    """Fig 4a & 4b: Standalone 50-trial multi-start success rate and iteration distribution (Region XI)."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_ms = exp_out["tables"]["multistart"]
    records = exp_out["multistart_records"]
    n_trials = exp_out["config"]["n_multistart"]
    solvers = ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]

    rates = [float(df_ms[df_ms["Solver"] == s]["Success Rate (%)"].iloc[0]) for s in solvers]
    x_pos = np.arange(len(solvers))

    fig_rate, ax1 = plt.subplots(figsize=(6.8, 4.2))
    bars = ax1.bar(
        x_pos, rates, width=0.52,
        color=[COLORS[s] for s in solvers], edgecolor="#222222", lw=0.85, alpha=0.9,
    )
    for bar, s in zip(bars, solvers):
        h = bar.get_height()
        conv_n = int(df_ms[df_ms["Solver"] == s]["Converged"].iloc[0])
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0, h + 2.2,
            f"{h:.0f}% ({conv_n}/{n_trials})",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(solvers)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Convergence Success Rate (%)")
    ax1.set_title(
        f"Region XI: Multi-Start Reliability ({n_trials} Random Starts, seed = {exp_out['config']['seed']})",
        fontweight="bold",
    )
    fig_rate.savefig(fig_dir / "fig4a_multistart_success.png", bbox_inches="tight")

    # Fig 4b: Iteration distribution across converged runs
    iter_data, iter_labels, box_colors = [], [], []
    for s in solvers:
        conv_iters = [r["iterations"] for r in records[s] if r["converged"]]
        if len(conv_iters) > 0:
            iter_data.append(conv_iters)
            iter_labels.append(f"{s}\n(n={len(conv_iters)}, med={np.median(conv_iters):.0f})")
        else:
            iter_data.append([np.nan])
            iter_labels.append(f"{s}\n(n=0, failed)")
        box_colors.append(COLORS[s])

    fig_iter, ax2 = plt.subplots(figsize=(6.8, 4.2))
    bp = ax2.boxplot(
        iter_data, tick_labels=iter_labels, patch_artist=True, widths=0.48,
        medianprops=dict(color="#111111", linewidth=1.8),
    )
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.set_ylabel("Iterations to Converge")
    ax2.set_title("Region XI: Iteration Distribution Across Converged Multi-Start Runs", fontweight="bold")
    ax2.tick_params(axis="x", labelsize=8.5)
    fig_iter.savefig(fig_dir / "fig4b_multistart_iters.png", bbox_inches="tight")

    return fig_rate, fig_iter


def plot_conditioning_iter(exp_out, fig_dir="outputs/figures"):
    """Fig 5a: Conditioning per iteration comparing Standardized vs. Raw inputs on Region XI."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    std_hist = exp_out["results"]["good"]["Levenberg-Exact"]["history"]
    raw_hist = exp_out["results"]["raw"]["Levenberg-Exact"]["history"]

    fig_cond, ax = plt.subplots(figsize=(6.9, 4.3))
    ax.semilogy(np.arange(len(std_hist["cond_J"])), std_hist["cond_J"], color=COLORS["Standardized"], ls="-", lw=2.1, label=r"Standardized: $\mathrm{cond}_2(J)$")
    ax.semilogy(np.arange(len(std_hist["cond_JTJ"])), std_hist["cond_JTJ"], color=COLORS["Standardized"], ls="--", lw=1.8, alpha=0.85, label=r"Standardized: $\mathrm{cond}_2(J^T J)$")
    ax.semilogy(np.arange(len(raw_hist["cond_J"])), raw_hist["cond_J"], color=COLORS["Raw"], ls="-", lw=2.1, label=r"Raw unscaled: $\mathrm{cond}_2(J)$")
    ax.semilogy(np.arange(len(raw_hist["cond_JTJ"])), raw_hist["cond_JTJ"], color=COLORS["Raw"], ls="--", lw=1.8, alpha=0.85, label=r"Raw unscaled: $\mathrm{cond}_2(J^T J)$")
    ax.set_title("Region XI: Conditioning per Iteration — Standardized vs. Raw Units", fontweight="bold")
    ax.set_xlabel("Iteration k (Levenberg-Exact)")
    ax.set_ylabel("2-Norm Condition Number (log scale)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.3)
    fig_cond.savefig(fig_dir / "fig5a_conditioning_iter.png", bbox_inches="tight")
    return fig_cond


def plot_svd_analysis(exp_out, fig_dir="outputs/figures"):
    """Fig 5b & 5c: 8-parameter SVD spectrum (Std vs. Raw) and parameter identifiability loadings."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    spectra = exp_out["svd_spectra"]
    Vt_std = exp_out["svd_vt_std"]

    # Fig 5b: SVD spectrum
    fig_svd, ax1 = plt.subplots(figsize=(6.8, 4.3))
    plot_specs = [
        ("Region XI (Standardized)", COLORS["Standardized"], "o", "-"),
        ("Region XI (Raw Unscaled)", COLORS["Raw"], "^", "--"),
    ]
    for label, color, marker, ls in plot_specs:
        sv = spectra[label]
        ax1.semilogy(np.arange(1, len(sv) + 1), sv, color=color, ls=ls, marker=marker, ms=5.8, lw=2.0, label=label)
    ax1.set_title("Region XI: 8-Parameter SVD Spectrum of Final Jacobian J (FNC Ch. 7.3)", fontweight="bold")
    ax1.set_xlabel("Singular Value Index i")
    ax1.set_ylabel(r"Singular Value $\sigma_i(J)$")
    ax1.set_xticks(np.arange(1, 9))
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94)
    fig_svd.savefig(fig_dir / "fig5b_svd_spectrum.png", bbox_inches="tight")

    # Fig 5c: Parameter identifiability via weakest right singular vectors |v_7| and |v_8|
    param_labels = [r"$c$", r"$A$", r"$T_{\mathrm{opt}}$", r"$\sigma_T$", r"$H_{\mathrm{opt}}$", r"$\sigma_H$", r"$R_{\mathrm{opt}}$", r"$\sigma_R$"]
    x_pos = np.arange(len(param_labels))
    w = 0.36
    v7_abs = np.abs(Vt_std[-2])
    v8_abs = np.abs(Vt_std[-1])
    s7 = spectra["Region XI (Standardized)"][-2]
    s8 = spectra["Region XI (Standardized)"][-1]

    fig_load, ax2 = plt.subplots(figsize=(7.2, 4.3))
    ax2.bar(x_pos - w / 2, v8_abs, width=w, color=COLORS["High"], edgecolor="#222222", lw=0.8, label=rf"Weakest direction $|v_8|$ ($\sigma_8 = {s8:.2e}$)")
    ax2.bar(x_pos + w / 2, v7_abs, width=w, color=COLORS["Moderate"], edgecolor="#222222", lw=0.8, label=rf"2nd weakest $|v_7|$ ($\sigma_7 = {s7:.2e}$)")

    ax2.annotate(
        "Narrow 4.1 °C climate\nconcentrates ill-conditioning\nONLY in (A, T_opt, sigma_T)",
        xy=(1.55, 0.72), xytext=(3.75, 0.62),
        fontsize=8.1, fontweight="bold", color="#7A2000",
        arrowprops=dict(arrowstyle="->", color="#7A2000", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F0", edgecolor="#D55E00", alpha=0.95),
    )
    ax2.annotate(
        "Humidity & Rainfall\nparameters cleanly\nidentified (~0 loading)",
        xy=(5.0, 0.03), xytext=(4.35, 0.28),
        fontsize=8.1, fontweight="bold", color="#005A43",
        arrowprops=dict(arrowstyle="->", color="#005A43", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FAF6", edgecolor="#009E73", alpha=0.95),
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(param_labels, fontsize=10)
    ax2.set_ylim(0, 1.04)
    ax2.set_ylabel("Absolute Right Singular Vector Loading")
    ax2.set_title("Region XI: SVD Parameter Identifiability — Which Parameters Cause Ill-Conditioning?", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.0)
    fig_load.savefig(fig_dir / "fig5c_svd_loadings.png", bbox_inches="tight")

    return fig_svd, fig_load


def plot_fd_stepsize(exp_out, fig_dir="outputs/figures"):
    """Fig 6: Log-log V-curve of 8-parameter FD Jacobian error vs. step size h (Region XI)."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_fd = exp_out["tables"]["fd_stepsize"]
    h = df_fd["h"].to_numpy()
    err_fwd = df_fd["Forward Rel 2-Norm Error"].to_numpy()
    err_ctr = df_fd["Central Rel 2-Norm Error"].to_numpy()

    eps_mach = np.finfo(float).eps
    h_opt_fwd = np.sqrt(eps_mach)
    h_opt_ctr = eps_mach ** (1.0 / 3.0)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(h, err_fwd, "o-", color=COLORS["Forward"], lw=2.0, ms=5.0, label=r"Forward difference ($O(h)$ truncation)")
    ax.loglog(h, err_ctr, "s-", color=COLORS["Central"], lw=2.0, ms=5.0, label=r"Central difference ($O(h^2)$ truncation)")
    ax.axvline(h_opt_fwd, color=COLORS["Forward"], ls=":", lw=1.4, alpha=0.85, label=rf"$\sqrt{{\varepsilon_{{\mathrm{{mach}}}}}} \approx {h_opt_fwd:.1e}$")
    ax.axvline(h_opt_ctr, color=COLORS["Central"], ls=":", lw=1.4, alpha=0.85, label=rf"$\varepsilon_{{\mathrm{{mach}}}}^{{1/3}} \approx {h_opt_ctr:.1e}$")

    ax.set_xlabel("Finite-Difference Step Size h")
    ax.set_ylabel(r"Relative 2-Norm Error $\|J_{\mathrm{fd}}(h) - J_{\mathrm{exact}}\|_2 / \|J_{\mathrm{exact}}\|_2$")
    ax.set_title("Region XI: Finite-Difference Jacobian Accuracy vs. Step Size h (FNC Ch. 1.1 & 5.4)", fontweight="bold")
    ax.invert_xaxis()
    ax.legend(loc="upper center", frameon=True, framealpha=0.94)

    fig.savefig(fig_dir / "fig6_fd_stepsize.png", bbox_inches="tight")
    return fig


def _plot_2d_contour_slice(
    ds,
    x_std,
    risk_band,
    idx_x,
    idx_y,
    idx_fixed,
    var_labels,
    out_path,
    legend_loc="lower left",
):
    """Plot a Region XI 2D contour risk slice with observed data & High-Risk Window box.

    If the unconstrained optimum of the fixed 3rd variable falls outside Region XI's
    observed climate domain (e.g. T_opt), fix it at the observed Region XI median so
    the slice stays strictly inside meteorologically realistic Region XI conditions.
    """
    apply_plot_style()
    X_raw = ds["X_train_raw"]
    y_rep = ds["y_train_report"]
    mean_X, std_X, y_scale = ds["mean_X"], ds["std_X"], ds["y_scale"]

    phys = params_to_physical(x_std, mean_X, std_X, y_scale)
    opts_phys = [phys[2], phys[4], phys[6]]  # [T_opt, H_opt, R_opt]
    band_lows = [risk_band["T_p10"], risk_band["H_p10"], risk_band["R_p10"]]
    band_highs = [risk_band["T_p90"], risk_band["H_p90"], risk_band["R_p90"]]

    x_min, x_max = np.percentile(X_raw[:, idx_x], [1, 99])
    y_min, y_max = np.percentile(X_raw[:, idx_y], [1, 99])
    f_min, f_max = float(np.min(X_raw[:, idx_fixed])), float(np.max(X_raw[:, idx_fixed]))

    if f_min <= opts_phys[idx_fixed] <= f_max:
        fixed_val = float(opts_phys[idx_fixed])
        fixed_tag = "fitted opt"
    else:
        fixed_val = float(np.median(X_raw[:, idx_fixed]))
        fixed_tag = "observed median"

    gx = np.linspace(x_min, x_max, 90)
    gy = np.linspace(y_min, y_max, 90)
    GX, GY = np.meshgrid(gx, gy)

    grid_raw = np.zeros((GX.size, 3), dtype=float)
    grid_raw[:, idx_x] = GX.ravel()
    grid_raw[:, idx_y] = GY.ravel()
    grid_raw[:, idx_fixed] = fixed_val
    grid_std = (grid_raw - mean_X) / std_X

    Z = (predict_weather_gaussian(grid_std, x_std) * y_scale).reshape(GX.shape)
    # Clip contour color scale to realistic observed/operational ceiling so nuances stay crisp
    vmax_plot = min(float(np.max(Z)), 650.0)
    vmin_plot = float(np.min(Z))

    fig, ax = plt.subplots(figsize=(7.0, 4.7))
    cf = ax.contourf(
        GX, GY, np.clip(Z, vmin_plot, vmax_plot),
        levels=np.linspace(vmin_plot, vmax_plot, 17), cmap="viridis", alpha=0.88, extend="max",
    )
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("Predicted Dengue Risk (weekly cases)")

    # Show where Region XI actual weather observations exist (prevents misreading unpopulated corners)
    ax.scatter(
        X_raw[:, idx_x], X_raw[:, idx_y],
        s=14, color="#FFFFFF", alpha=0.30, edgecolors="none", zorder=2,
    )

    # Overlay binned average observed cases (n >= 5)
    x_edges = np.linspace(x_min, x_max, 9)
    y_edges = np.linspace(y_min, y_max, 9)
    bx_list, by_list, bz_list = [], [], []
    for ix in range(len(x_edges) - 1):
        for iy in range(len(y_edges) - 1):
            mask = (
                (X_raw[:, idx_x] >= x_edges[ix]) & (X_raw[:, idx_x] < x_edges[ix + 1])
                & (X_raw[:, idx_y] >= y_edges[iy]) & (X_raw[:, idx_y] < y_edges[iy + 1])
            )
            if np.sum(mask) >= 5:
                bx_list.append(float(np.mean(X_raw[mask, idx_x])))
                by_list.append(float(np.mean(X_raw[mask, idx_y])))
                bz_list.append(float(np.mean(y_rep[mask])))

    if len(bx_list) > 0:
        ax.scatter(
            bx_list, by_list, c=bz_list, cmap="viridis",
            vmin=vmin_plot, vmax=vmax_plot,
            edgecolors="#FFFFFF", linewidths=1.0, s=62, zorder=4,
            label="Binned observed mean cases (n >= 5)",
        )

    # Overlay dashed High-Risk Weather Window box (10th–90th percentile of High-Risk weeks)
    rect = Rectangle(
        (band_lows[idx_x], band_lows[idx_y]),
        band_highs[idx_x] - band_lows[idx_x],
        band_highs[idx_y] - band_lows[idx_y],
        linewidth=2.0, edgecolor="#FF4500", facecolor="none", linestyle="--", zorder=5,
        label="High-Risk Weather Window (10th–90th pct)",
    )
    ax.add_patch(rect)

    # Mark observed peak-risk week star
    peak_coords = [risk_band["peak_T"], risk_band["peak_H"], risk_band["peak_R"]]
    ax.scatter(
        [peak_coords[idx_x]], [peak_coords[idx_y]],
        marker="*", s=210, color="#FF4500", edgecolors="#111111", linewidths=0.9, zorder=6,
        label=f"Peak observed risk ({peak_coords[idx_x]:.1f}, {peak_coords[idx_y]:.1f})",
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title(
        f"Region XI Risk Map: {var_labels[idx_x]} vs. {var_labels[idx_y]}\n"
        f"(Fixed at {var_labels[idx_fixed]} = {fixed_val:.1f}, {fixed_tag})",
        fontweight="bold",
    )
    ax.set_xlabel(var_labels[idx_x])
    ax.set_ylabel(var_labels[idx_y])
    obs_dot = Line2D(
        [0], [0], marker="o", color="w", markerfacecolor="#9A9A9A",
        markeredgecolor="#666666", markersize=5.0, linestyle="None",
        label="Observed weekly weather (2016–2023)",
    )
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=[obs_dot] + handles, loc=legend_loc, frameon=True, framealpha=0.93, fontsize=7.6)

    fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_region11_slices(data, exp_out, fig_dir="outputs/figures"):
    """Fig 7a–7c: Standalone Region XI 2D weather risk contour maps (T,H), (T,R), (H,R)."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ds = data["region"]
    x_std = exp_out["results"]["good"]["Levenberg-Exact"]["x"]
    rb = exp_out["operational"]["risk_band"]
    labels = ["Temp (°C)", "Specific Humidity (g/kg)", "Rainfall (mm/wk)"]

    f_th = _plot_2d_contour_slice(ds, x_std, rb, 0, 1, 2, labels, fig_dir / "fig7a_slice_TH_region11.png", legend_loc="lower left")
    f_tr = _plot_2d_contour_slice(ds, x_std, rb, 0, 2, 1, labels, fig_dir / "fig7b_slice_TR_region11.png", legend_loc="upper right")
    f_hr = _plot_2d_contour_slice(ds, x_std, rb, 1, 2, 0, labels, fig_dir / "fig7c_slice_HR_region11.png", legend_loc="upper left")
    return f_th, f_tr, f_hr


def plot_weather_thresholds(data, exp_out, fig_dir="outputs/figures"):
    """Fig 8: 3-panel binned actual cases vs. NLLS predictions across T, H, and R (Region XI)."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    profiles = exp_out["tables"]["binned_profiles"]
    lag = data["lag_weeks"]
    specs = [
        ("T_lag", f"Temperature ({lag}-wk lag, °C)", [2, 3]),
        ("H_lag", f"Specific Humidity ({lag}-wk lag, g/kg)", [4]),
        ("R_lag", f"Weekly Rainfall ({lag}-wk lag, mm/wk)", [1, 2, 3]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharey=True)
    for ax, (col, xlabel, hi_bins) in zip(axes, specs):
        g = profiles[col]
        x_pos = np.arange(len(g))
        bar_cols = [COLORS["High"] if i in hi_bins else "#56B4E9" for i in range(len(g))]
        bars = ax.bar(
            x_pos, g["Mean_Actual"], width=0.62, color=bar_cols,
            edgecolor="#222222", lw=0.8, alpha=0.88, label="Mean actual cases/wk",
        )
        ax.plot(
            x_pos, g["Mean_NLLS_Pred"], "o-", color=COLORS["Actual"], lw=2.0, ms=5.2,
            label="Mean NLLS prediction",
        )
        for bar, n_wks in zip(bars, g["Weeks"]):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, h + 10,
                f"{h:.0f}\n(n={int(n_wks)})",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold",
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(g["Bin"].tolist(), rotation=22, ha="right", fontsize=8.3)
        ax.set_xlabel(xlabel)

    axes[0].set_ylabel("Weekly Dengue Cases (2016–2025)")
    axes[0].set_ylim(0, 595)
    axes[0].set_title("A. Temperature Response", fontweight="bold")
    axes[1].set_title("B. Humidity Cliff (>= 17.7 g/kg)", fontweight="bold")
    axes[2].set_title("C. Rainfall Sweet Spot & Flushing", fontweight="bold")

    axes[1].annotate(
        "Cases >2x at\n17.7–18.0 g/kg!",
        xy=(4, 493), xytext=(0.45, 480),
        fontsize=8.2, fontweight="bold", color="#9B2C00",
        arrowprops=dict(arrowstyle="->", color="#9B2C00", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F0", edgecolor="#D55E00", alpha=0.95),
    )

    handles = [
        Patch(facecolor=COLORS["High"], edgecolor="#222222", label="High-risk weather bin"),
        Patch(facecolor="#56B4E9", edgecolor="#222222", label="Lower-risk weather bin"),
        Line2D([0], [0], color=COLORS["Actual"], marker="o", lw=2.0, ms=5.0, label="Mean NLLS prediction"),
    ]
    axes[0].legend(handles=handles, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)
    fig.suptitle(
        f"Region XI: Nonlinear Dengue Response to {lag}-Week Lagged Weather Variables (All 404 Clean Weeks)",
        fontweight="bold", fontsize=11.5, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig8_weather_thresholds.png", bbox_inches="tight")
    return fig


def plot_monthly_calendar(data, exp_out, fig_dir="outputs/figures"):
    """Fig 9: Dual-timeline Region XI Operational Calendar (Weather Trigger vs. Case Surge Months)."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_m = exp_out["tables"]["monthly_calendar"]
    lag = data["lag_weeks"]
    months = df_m["Month"].tolist()
    x_pos = np.arange(12)

    trig_pct = df_m["Weather Trigger Weeks (%)"].to_numpy()
    case_pct = df_m[f"Case-Month Alerts (from {lag}w prior, %)"].to_numpy()
    actual = df_m["Mean Actual Cases/wk"].to_numpy()
    mean_h = df_m["Mean Weather Humidity (g/kg)"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 7.2), sharex=True)

    # Top panel: Weather Trigger Months (Action / Early-Warning Timing)
    c1 = [COLORS["High"] if p >= 25.0 else (COLORS["Moderate"] if p >= 12.0 else COLORS["Low"]) for p in trig_pct]
    ax1.bar(x_pos, trig_pct, color=c1, edgecolor="#222222", lw=0.75, width=0.62, alpha=0.9)
    for i, v in enumerate(trig_pct):
        if v > 0:
            v_lbl = int(np.floor(v + 0.5))
            ax1.text(i, v + 1.5, f"{v_lbl}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.axvspan(-0.45, 2.45, color="#E8F5E9", alpha=0.55, zorder=0)
    ax1.text(1.0, 58.0, "Pre-Season Prep\n(0% weather triggers)", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#1B5E20")
    ax1.set_ylim(0, 64)
    ax1.set_ylabel("Weather Trigger Weeks (%)")
    ax1.set_title(
        f"A. WHEN TO ACT — Monthly Weather Trigger Frequency (Gives {lag}-Week Early Warning)",
        fontweight="bold",
    )

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x_pos, mean_h, "s--", color="#0072B2", lw=1.8, ms=4.6, label="Mean specific humidity (g/kg)")
    ax1_r.axhline(17.7, color="#0072B2", ls=":", lw=1.1, alpha=0.7)
    ax1_r.set_ylabel("Mean Specific Humidity (g/kg)", color="#0072B2")
    ax1_r.set_ylim(16.0, 18.65)
    ax1_r.grid(False)

    h1 = [
        Patch(facecolor=COLORS["High"], edgecolor="#222222", label="Peak trigger (>= 25%)"),
        Patch(facecolor=COLORS["Moderate"], edgecolor="#222222", label="Elevated trigger (12–24%)"),
        Patch(facecolor=COLORS["Low"], edgecolor="#222222", label="Low / Prep (< 12%)"),
        Line2D([0], [0], color="#0072B2", ls="--", marker="s", lw=1.8, ms=4.5, label="Mean humidity (dotted = 17.7 g/kg)"),
    ]
    ax1.legend(handles=h1, loc="upper right", frameon=True, framealpha=0.94, fontsize=7.8)

    # Bottom panel: Dengue Case Months (6 Weeks Later)
    c2 = [COLORS["High"] if p >= 25.0 else (COLORS["Moderate"] if p >= 12.0 else COLORS["Low"]) for p in case_pct]
    ax2.bar(x_pos, case_pct, color=c2, edgecolor="#222222", lw=0.75, width=0.62, alpha=0.9)
    for i, v in enumerate(case_pct):
        if v > 0:
            v_lbl = int(np.floor(v + 0.5))
            ax2.text(i, v + 1.4, f"{v_lbl}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0, 62)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(months)
    ax2.set_xlabel("Calendar Month (Region XI, 2016–2025)")
    ax2.set_ylabel("Case Weeks Preceded by Alert (%)")
    ax2.set_title(
        f"B. WHEN SURGES ARRIVE — Case-Month Alerts ({lag} Weeks Later) vs. Mean Actual Weekly Cases",
        fontweight="bold",
    )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x_pos, actual, "o-", color=COLORS["Actual"], lw=2.2, ms=5.0, label="Mean actual weekly cases")
    ax2_r.set_ylabel("Mean Actual Dengue Cases / Week", color=COLORS["Actual"])
    ax2_r.set_ylim(0, 470)
    ax2_r.grid(False)

    h2 = [
        Patch(facecolor=COLORS["High"], edgecolor="#222222", label="Peak case-alert month (>= 25%)"),
        Patch(facecolor=COLORS["Moderate"], edgecolor="#222222", label="Elevated alert month (12–24%)"),
        Patch(facecolor=COLORS["Low"], edgecolor="#222222", label="Low alert month (< 12%)"),
        Line2D([0], [0], color=COLORS["Actual"], marker="o", lw=2.2, ms=5.0, label="Mean actual weekly cases (DOH)"),
    ]
    ax2.legend(handles=h2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    fig.tight_layout(h_pad=1.8)
    fig.savefig(fig_dir / "fig9_monthly_calendar.png", bbox_inches="tight")
    return fig


def plot_alert_validation_and_annual(exp_out, fig_dir="outputs/figures"):
    """Fig 10a & 10b: 3-Tier Alert Out-of-Sample Validation & Annual High-Risk Weeks vs. Cases."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_val = exp_out["tables"]["alert_validation"]
    df_ann = exp_out["tables"]["annual_summary"]
    ann_stats = exp_out["operational"]["annual_stats"]

    # Fig 10a: 3-Tier Alert Validation (Train vs Unseen 2024–2025)
    tiers = ["Routine / Low", "Moderate Watch", "High-Risk Alert"]
    tr_sub = df_val[df_val["Split"] == "Train (2016–2023)"].set_index("Alert Tier").loc[tiers]
    te_sub = df_val[df_val["Split"] == "Unseen Test (2024–2025)"].set_index("Alert Tier").loc[tiers]

    x_pos = np.arange(len(tiers))
    w = 0.35
    fig_val, ax1 = plt.subplots(figsize=(7.2, 4.4))
    b1 = ax1.bar(x_pos - w / 2, tr_sub["Mean Actual Cases/wk"], width=w, color=COLORS["Standardized"], edgecolor="#222222", lw=0.8, label="Training Years (2016–2023)")
    b2 = ax1.bar(x_pos + w / 2, te_sub["Mean Actual Cases/wk"], width=w, color=COLORS["High"], edgecolor="#222222", lw=0.8, label="Unseen Test Years (2024–2025)")

    for bars, sub_df in [(b1, tr_sub), (b2, te_sub)]:
        for bar, (_, row) in zip(bars, sub_df.iterrows()):
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0, h + 12,
                f"{h:.0f}\n(n={int(row['Weeks (n)'])})",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            )

    tr_ratio = float(tr_sub.loc["High-Risk Alert", "High-Risk vs Non-High-Risk Ratio"])
    te_ratio = float(te_sub.loc["High-Risk Alert", "High-Risk vs Non-High-Risk Ratio"])
    ax1.text(
        0.03, 0.94,
        f"High-Risk vs. Other Weeks Uplift:\n• Train (2016–2023): {tr_ratio:.2f}x\n• Unseen Test (2024–2025): {te_ratio:.2f}x",
        transform=ax1.transAxes, va="top", fontsize=8.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF8F0", edgecolor="#D55E00", alpha=0.95),
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(tiers, fontweight="bold")
    ax1.set_ylim(0, 740)
    ax1.set_ylabel("Mean Actual Weekly Dengue Cases")
    ax1.set_title("Region XI: Out-of-Sample Validation of 3-Tier Weather Alert Levels", fontweight="bold")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.02, 0.74), frameon=True, framealpha=0.94)
    fig_val.savefig(fig_dir / "fig10a_alert_tier_validation.png", bbox_inches="tight")

    # Fig 10b: Annual High-Risk Weather Weeks vs Annual Total Dengue Cases (2016–2025)
    fig_ann, ax2 = plt.subplots(figsize=(7.4, 4.5))
    years = df_ann["Year"].to_numpy()
    hi_wks = df_ann["High-Risk Weather Weeks"].to_numpy()
    tot_cases = df_ann["Total Dengue Cases"].to_numpy() / 1000.0  # in thousands
    is_test = (df_ann["Split"] == "Test (Unseen)").to_numpy()

    # Scatter with linear trendline + clean year labels
    slope, intercept = np.polyfit(hi_wks, tot_cases, 1)
    x_line = np.linspace(0, max(hi_wks) + 2, 50)
    ax2.plot(x_line, slope * x_line + intercept, "--", color="#666666", lw=1.4, alpha=0.85, label="Linear trend")

    ax2.scatter(
        hi_wks[~is_test], tot_cases[~is_test], s=95, color=COLORS["Standardized"],
        edgecolors="#111111", lw=0.9, zorder=4, label="Training years (2016–2023)",
    )
    ax2.scatter(
        hi_wks[is_test], tot_cases[is_test], s=115, marker="D", color=COLORS["High"],
        edgecolors="#111111", lw=0.9, zorder=5, label="Unseen test years (2024–2025)",
    )

    # Non-overlapping label offsets and alignments tailored per year
    offsets = {
        2016: (9, 4, "left"),
        2017: (9, -4, "left"),
        2018: (9, 2, "left"),
        2019: (9, -3, "left"),
        2022: (0, 10, "center"),
        2023: (-10, -2, "right"),
        2024: (-11, 2, "right"),
        2025: (10, -4, "left"),
    }
    for yr, xw, yc in zip(years, hi_wks, tot_cases):
        dx, dy, ha = offsets.get(int(yr), (8, 4, "left"))
        ax2.annotate(
            f"{int(yr)} ({yc:.1f}k)",
            xy=(xw, yc), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=8.3, fontweight="bold",
            color="#9B2C00" if int(yr) >= 2024 else "#1A1A1A",
        )

    ax2.text(
        0.03, 0.94,
        f"Pearson r = {ann_stats['pearson_hi_weeks_vs_total_cases']:.3f}\n"
        f"Spearman ρ = {ann_stats['spearman_hi_weeks_vs_total_cases']:.3f}",
        transform=ax2.transAxes, va="top", fontsize=9.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F0F7FC", edgecolor="#0072B2", alpha=0.95),
    )

    ax2.set_xlim(-1, 24.5)
    ax2.set_ylim(0, 32.5)
    ax2.set_xlabel("Annual Count of NLLS High-Risk Weather Weeks")
    ax2.set_ylabel("Annual Total Region XI Dengue Cases (Thousands)")
    ax2.set_title("Region XI: Annual High-Risk Weather Weeks vs. Annual Dengue Burden (2016–2025)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94)
    fig_ann.savefig(fig_dir / "fig10b_annual_risk_vs_cases.png", bbox_inches="tight")

    return fig_val, fig_ann
