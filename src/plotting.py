"""Publication-ready standalone 300 DPI plotting helpers for the 3D weather NLLS study."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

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
    "Pooled": "#0072B2",
    "PooledRaw": "#D55E00",
    "Region": "#CC79A7",
}

LINE_STYLES = {
    "GN-Normal": "--",
    "GN-QR": "-.",
    "Levenberg-Exact": "-",
    "Levenberg-FD": ":",
}


def apply_plot_style():
    """Apply clean, readable matplotlib styling suited for LaTeX figures."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _plot_2d_contour_slice(
    ds,
    x_std,
    idx_x,
    idx_y,
    idx_fixed,
    var_labels,
    title_prefix,
    out_path,
):
    """Plot a 2D contour slice of the fitted 3D Gaussian with binned observed means overlaid.

    The third variable is fixed at its fitted optimum (clamped to the observed data range
    if the unconstrained optimum lies beyond the observed climate domain).
    """
    apply_plot_style()
    X_raw = ds["X_train_raw"]
    y_rep = ds["y_train_report"]
    mean_X, std_X, y_scale = ds["mean_X"], ds["std_X"], ds["y_scale"]

    phys = params_to_physical(x_std, mean_X, std_X, y_scale)
    opts_phys = [phys[2], phys[4], phys[6]]  # [T_opt, H_opt, R_opt]

    # Axis ranges over observed training data (1st to 99th percentile for clean readability)
    x_min, x_max = np.percentile(X_raw[:, idx_x], [1, 99])
    y_min, y_max = np.percentile(X_raw[:, idx_y], [1, 99])
    f_min, f_max = float(np.min(X_raw[:, idx_fixed])), float(np.max(X_raw[:, idx_fixed]))
    fixed_val = float(np.clip(opts_phys[idx_fixed], f_min, f_max))
    was_clamped = abs(fixed_val - opts_phys[idx_fixed]) > 1e-6

    gx = np.linspace(x_min, x_max, 80)
    gy = np.linspace(y_min, y_max, 80)
    GX, GY = np.meshgrid(gx, gy)

    grid_raw = np.zeros((GX.size, 3), dtype=float)
    grid_raw[:, idx_x] = GX.ravel()
    grid_raw[:, idx_y] = GY.ravel()
    grid_raw[:, idx_fixed] = fixed_val
    grid_std = (grid_raw - mean_X) / std_X

    Z = (predict_weather_gaussian(grid_std, x_std) * y_scale).reshape(GX.shape)

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    cf = ax.contourf(GX, GY, Z, levels=16, cmap="viridis", alpha=0.88)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(f"Predicted Dengue ({ds['y_unit']})")

    # Overlay binned average observations where data exists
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
            vmin=float(cf.get_clim()[0]), vmax=float(cf.get_clim()[1]),
            edgecolors="#FFFFFF", linewidths=0.9, s=55, zorder=4,
            label="Binned observed mean (n >= 5)",
        )

    # Mark fitted peak on this slice (clamped to domain boundary if outside observed range)
    px = float(np.clip(opts_phys[idx_x], x_min, x_max))
    py = float(np.clip(opts_phys[idx_y], y_min, y_max))
    inside = (x_min <= opts_phys[idx_x] <= x_max) and (y_min <= opts_phys[idx_y] <= y_max)
    peak_label = (
        f"Fitted peak ({opts_phys[idx_x]:.1f}, {opts_phys[idx_y]:.1f})"
        if inside
        else f"Peak direction (clamped edge; opt={opts_phys[idx_x]:.1f}, {opts_phys[idx_y]:.1f})"
    )
    ax.scatter(
        [px], [py], marker="*", s=220, color="#FF4500",
        edgecolors="#111111", linewidths=1.0, zorder=5, label=peak_label,
    )

    fixed_note = f"{var_labels[idx_fixed]} = {fixed_val:.1f}" + (" (domain edge)" if was_clamped else " (fitted opt)")
    ax.set_title(f"{title_prefix}: {var_labels[idx_x]} vs. {var_labels[idx_y]}\n(Fixed at {fixed_note})", fontweight="bold")
    ax.set_xlabel(var_labels[idx_x])
    ax.set_ylabel(var_labels[idx_y])
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_pooled_slices(data, exp_out, fig_dir="outputs/figures"):
    """Fig 1a-1c: Standalone 2D contour slices (T,H), (T,R), (H,R) for Pooled All Regions."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ds = data["pooled"]
    x_std = exp_out["results"]["pool_good"]["Levenberg-Exact"]["x"]
    labels = ["Temp (°C)", "Specific Humidity (g/kg)", "Rainfall (mm/wk)"]

    f_th = _plot_2d_contour_slice(ds, x_std, 0, 1, 2, labels, "Pooled All Regions", fig_dir / "fig1a_slice_TH_pooled.png")
    f_tr = _plot_2d_contour_slice(ds, x_std, 0, 2, 1, labels, "Pooled All Regions", fig_dir / "fig1b_slice_TR_pooled.png")
    f_hr = _plot_2d_contour_slice(ds, x_std, 1, 2, 0, labels, "Pooled All Regions", fig_dir / "fig1c_slice_HR_pooled.png")
    return f_th, f_tr, f_hr


def plot_region_slices(data, exp_out, fig_dir="outputs/figures"):
    """Fig 6a-6c: Standalone 2D contour slices (T,H), (T,R), (H,R) for Region XI."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ds = data["region"]
    x_std = exp_out["results"]["reg_good"]["Levenberg-Exact"]["x"]
    labels = ["Temp (°C)", "Specific Humidity (g/kg)", "Rainfall (mm/wk)"]

    f_th = _plot_2d_contour_slice(ds, x_std, 0, 1, 2, labels, ds["name"], fig_dir / "fig6a_slice_TH_region_xi.png")
    f_tr = _plot_2d_contour_slice(ds, x_std, 0, 2, 1, labels, ds["name"], fig_dir / "fig6b_slice_TR_region_xi.png")
    f_hr = _plot_2d_contour_slice(ds, x_std, 1, 2, 0, labels, ds["name"], fig_dir / "fig6c_slice_HR_region_xi.png")
    return f_th, f_tr, f_hr


def plot_convergence(exp_out, fig_dir="outputs/figures"):
    """Fig 2a & 2b: Standalone residual norm and step norm convergence plots (poor init, Pooled)."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    res_poor = exp_out["results"]["pool_poor"]
    tol_step = exp_out["config"]["tol_step"]

    fig_res, ax1 = plt.subplots(figsize=(6.8, 4.3))
    for solver_name in ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]:
        res = res_poor[solver_name]
        r_vals = np.maximum(res["history"]["res_norm"], 1e-16)
        it_r = np.arange(len(r_vals))
        ax1.semilogy(
            it_r, r_vals, color=COLORS[solver_name], ls=LINE_STYLES[solver_name],
            lw=2.0, marker="o", ms=3.2, markevery=max(1, len(it_r) // 12),
            label=f"{solver_name} ({res['status']})",
        )
    ax1.set_title("Residual 2-Norm vs. Iteration from Poor Start (Pooled All Regions)", fontweight="bold")
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel(r"$\|r_k\|_2$")
    ax1.legend(loc="best", frameon=True, framealpha=0.92)
    fig_res.savefig(fig_dir / "fig2a_convergence_residual.png", bbox_inches="tight")

    fig_step, ax2 = plt.subplots(figsize=(6.8, 4.3))
    for solver_name in ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]:
        res = res_poor[solver_name]
        s_vals = res["history"]["step_norm"]
        if len(s_vals) > 0:
            s_arr = np.maximum(s_vals, 1e-16)
            it_s = np.arange(1, len(s_arr) + 1)
            ax2.semilogy(
                it_s, s_arr, color=COLORS[solver_name], ls=LINE_STYLES[solver_name],
                lw=2.0, marker="o", ms=3.2, markevery=max(1, len(it_s) // 12),
                label=f"{solver_name} ({res['status']})",
            )
    ax2.axhline(tol_step, color="#555555", ls="--", lw=1.0, label=f"Step tolerance ({tol_step:.0e})")
    ax2.set_title("Step 2-Norm vs. Iteration from Poor Start (Pooled All Regions)", fontweight="bold")
    ax2.set_xlabel("Iteration k")
    ax2.set_ylabel(r"$\|s_k\|_2$")
    ax2.legend(loc="best", frameon=True, framealpha=0.92)
    fig_step.savefig(fig_dir / "fig2b_convergence_step.png", bbox_inches="tight")

    return fig_res, fig_step


def plot_conditioning_iter(exp_out, fig_dir="outputs/figures"):
    """Fig 3a: Standalone conditioning-per-iteration plot (Standardized vs. Raw, Pooled)."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    std_hist = exp_out["results"]["pool_good"]["Levenberg-Exact"]["history"]
    raw_hist = exp_out["results"]["pool_raw"]["Levenberg-Exact"]["history"]

    fig_cond, ax1 = plt.subplots(figsize=(6.8, 4.3))
    ax1.semilogy(np.arange(len(std_hist["cond_J"])), std_hist["cond_J"], color=COLORS["Pooled"], ls="-", lw=2.0, label=r"Standardized: $\mathrm{cond}_2(J)$")
    ax1.semilogy(np.arange(len(std_hist["cond_JTJ"])), std_hist["cond_JTJ"], color=COLORS["Pooled"], ls="--", lw=1.8, alpha=0.85, label=r"Standardized: $\mathrm{cond}_2(J^T J)$")
    ax1.semilogy(np.arange(len(raw_hist["cond_J"])), raw_hist["cond_J"], color=COLORS["PooledRaw"], ls="-", lw=2.0, label=r"Raw unscaled: $\mathrm{cond}_2(J)$")
    ax1.semilogy(np.arange(len(raw_hist["cond_JTJ"])), raw_hist["cond_JTJ"], color=COLORS["PooledRaw"], ls="--", lw=1.8, alpha=0.85, label=r"Raw unscaled: $\mathrm{cond}_2(J^T J)$")
    ax1.set_title("Conditioning per Iteration: Standardized vs. Raw Inputs (Pooled)", fontweight="bold")
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel("2-Norm Condition Number")
    ax1.legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.3)
    fig_cond.savefig(fig_dir / "fig3a_conditioning_iter.png", bbox_inches="tight")
    return fig_cond


def plot_svd_spectrum(data, exp_out, fig_dir="outputs/figures"):
    """Fig 3b: Standalone 8-parameter SVD spectrum of the final Jacobian J."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    spectra = exp_out["svd_spectra"]
    plot_specs = [
        ("Pooled All Regions (Standardized)", COLORS["Pooled"], "o", "-"),
        ("Pooled All Regions (Raw Unscaled)", COLORS["PooledRaw"], "^", "--"),
        (f"{data['region_name']} (Standardized)", COLORS["Region"], "s", "-"),
    ]
    fig_svd, ax2 = plt.subplots(figsize=(6.8, 4.3))
    for label, color, marker, ls in plot_specs:
        sv = spectra[label]
        ax2.semilogy(np.arange(1, len(sv) + 1), sv, color=color, ls=ls, marker=marker, ms=5.2, lw=1.9, label=label)
    ax2.set_title("8-Parameter SVD Spectrum of Final Jacobian J (FNC Ch. 7.3)", fontweight="bold")
    ax2.set_xlabel("Singular Value Index i")
    ax2.set_ylabel(r"Singular Value $\sigma_i(J)$")
    ax2.set_xticks(np.arange(1, 9))
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.4)
    fig_svd.savefig(fig_dir / "fig3b_svd_spectrum.png", bbox_inches="tight")
    return fig_svd


def plot_conditioning_svd(data, exp_out, fig_dir="outputs/figures"):
    """Fig 3a & 3b: Standalone conditioning-per-iteration (Std vs Raw) and 8-value SVD spectrum."""
    fig_cond = plot_conditioning_iter(exp_out, fig_dir=fig_dir)
    fig_svd = plot_svd_spectrum(data, exp_out, fig_dir=fig_dir)
    return fig_cond, fig_svd


def plot_multistart(data, exp_out, fig_dir="outputs/figures"):
    """Fig 4a & 4b: Standalone multi-start success rate (Pooled & Region XI) and iteration boxplot."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_ms = exp_out["tables"]["multistart"]
    records = exp_out["multistart_records"]
    n_trials = exp_out["config"]["n_multistart"]
    solvers = ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]

    pool_rates = [float(df_ms[(df_ms["Dataset"] == "Pooled All Regions") & (df_ms["Solver"] == s)]["Success Rate (%)"].iloc[0]) for s in solvers]
    reg_rates = [float(df_ms[(df_ms["Dataset"] == data["region_name"]) & (df_ms["Solver"] == s)]["Success Rate (%)"].iloc[0]) for s in solvers]

    x_pos = np.arange(len(solvers))
    w = 0.36
    fig_rate, ax1 = plt.subplots(figsize=(7.0, 4.3))
    b1 = ax1.bar(x_pos - w / 2, pool_rates, width=w, color=COLORS["Pooled"], edgecolor="#222222", lw=0.8, label="Pooled All Regions")
    b2 = ax1.bar(x_pos + w / 2, reg_rates, width=w, color=COLORS["Region"], edgecolor="#222222", lw=0.8, label=data["region_name"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(solvers)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Convergence Success Rate (%)")
    ax1.set_title(f"Multi-Start Convergence Success Rate ({n_trials} Random Starts, seed = {exp_out['config']['seed']})", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig_rate.savefig(fig_dir / "fig4a_multistart_success.png", bbox_inches="tight")

    # Fig 4b: Iteration distribution on Pooled All Regions (converged runs)
    iter_data, iter_labels, box_colors = [], [], []
    for s in solvers:
        conv_iters = [r["iterations"] for r in records["pooled"][s] if r["converged"]]
        if len(conv_iters) > 0:
            iter_data.append(conv_iters)
            iter_labels.append(f"{s}\n(n={len(conv_iters)}, med={np.median(conv_iters):.0f})")
        else:
            iter_data.append([np.nan])
            iter_labels.append(f"{s}\n(n=0)")
        box_colors.append(COLORS[s])

    fig_iter, ax2 = plt.subplots(figsize=(6.8, 4.2))
    bp = ax2.boxplot(
        iter_data, tick_labels=iter_labels, patch_artist=True, widths=0.5,
        medianprops=dict(color="#111111", linewidth=1.8),
    )
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.set_ylabel("Iterations to Converge")
    ax2.set_title("Iteration Distribution Across Converged Runs (Pooled All Regions)", fontweight="bold")
    ax2.tick_params(axis="x", labelsize=8.4)
    fig_iter.savefig(fig_dir / "fig4b_multistart_iters.png", bbox_inches="tight")

    return fig_rate, fig_iter


def plot_fd_stepsize(exp_out, fig_dir="outputs/figures"):
    """Fig 5: Standalone log-log plot of 8-parameter FD Jacobian error vs. step size h."""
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

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.loglog(h, err_fwd, "o-", color=COLORS["Forward"], lw=2.0, ms=5.0, label=r"Forward difference ($O(h)$ truncation)")
    ax.loglog(h, err_ctr, "s-", color=COLORS["Central"], lw=2.0, ms=5.0, label=r"Central difference ($O(h^2)$ truncation)")
    ax.axvline(h_opt_fwd, color=COLORS["Forward"], ls=":", lw=1.3, alpha=0.85, label=rf"$\sqrt{{\varepsilon_{{\mathrm{{mach}}}}}} \approx {h_opt_fwd:.1e}$")
    ax.axvline(h_opt_ctr, color=COLORS["Central"], ls=":", lw=1.3, alpha=0.85, label=rf"$\varepsilon_{{\mathrm{{mach}}}}^{{1/3}} \approx {h_opt_ctr:.1e}$")

    ax.set_xlabel("Step Size h")
    ax.set_ylabel(r"Relative 2-Norm Error $\|J_{\mathrm{fd}}(h) - J_{\mathrm{exact}}\|_2 / \|J_{\mathrm{exact}}\|_2$")
    ax.set_title("8-Parameter Finite-Difference Jacobian Accuracy vs. Step Size h (FNC Ch. 1.1 & 5.4)", fontweight="bold")
    ax.invert_xaxis()
    ax.legend(loc="upper center", frameon=True, framealpha=0.92)

    fig.savefig(fig_dir / "fig5_fd_stepsize.png", bbox_inches="tight")
    return fig


def _plot_single_monthly_risk(df_monthly, title, out_path):
    """Plot monthly frequency of NLLS high-risk weather weeks (%) and mean actual weekly cases."""
    apply_plot_style()
    months = df_monthly["Month"].tolist()
    x_pos = np.arange(12)
    pct = df_monthly["High-Risk Weeks (%)"].to_numpy()
    actual = df_monthly["Mean Actual Cases/wk"].to_numpy()

    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    bar_colors = ["#D55E00" if p >= 25.0 else ("#E69F00" if p >= 15.0 else "#56B4E9") for p in pct]
    ax1.bar(x_pos, pct, color=bar_colors, edgecolor="#222222", lw=0.7, width=0.64, alpha=0.88)
    for i, val in enumerate(pct):
        if val > 0:
            ax1.text(i, val + 0.9, f"{int(np.floor(val + 0.5))}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.set_ylabel("High-Risk Weeks (3-Wk Lagged Weather, %)", color="#222222")
    ax1.set_ylim(0, max(float(np.max(pct)) * 1.25, 38.0))
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(months)
    ax1.set_xlabel("Dengue Case Month (Predicted from Weather 3 Weeks Prior)")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x_pos, actual, "o-", color="#111111", lw=2.0, ms=4.5, label="Mean actual weekly cases")
    ax2.set_ylabel("Mean Actual Dengue Cases / Week", color="#111111")
    ax2.grid(False)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [
        Patch(facecolor="#D55E00", edgecolor="#222222", label="Peak risk (>= 25% of weeks)"),
        Patch(facecolor="#E69F00", edgecolor="#222222", label="Elevated risk (15–24%)"),
        Patch(facecolor="#56B4E9", edgecolor="#222222", label="Lower risk (< 15%)"),
        Line2D([0], [0], color="#111111", marker="o", lw=2.0, ms=4.5, label="Mean actual cases/wk"),
    ]
    ax1.set_title(title, fontweight="bold")
    ax1.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_monthly_high_risk(data, exp_out, fig_dir="outputs/figures"):
    """Fig 7a & 7b: Standalone monthly frequency of NLLS high-risk weather weeks (Region XI & Pooled)."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    f_reg = _plot_single_monthly_risk(
        exp_out["tables"]["monthly_risk_region"],
        title=f"{data['region_name']}: Monthly Frequency of NLLS High-Risk Weather & Weekly Cases",
        out_path=fig_dir / "fig7a_monthly_risk_region_xi.png",
    )
    f_pool = _plot_single_monthly_risk(
        exp_out["tables"]["monthly_risk_pooled"],
        title="Pooled All Regions: Monthly Frequency of NLLS High-Risk Weather & Weekly Cases",
        out_path=fig_dir / "fig7b_monthly_risk_pooled.png",
    )
    return f_reg, f_pool
