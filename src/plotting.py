"""Publication-ready standalone plotting helpers (300 DPI PNGs + inline notebook display)."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.model import predict_gaussians

# Colorblind-friendly Okabe-Ito palette
COLORS = {
    "Data": "#333333",
    "GN-Normal": "#D55E00",        # Vermilion
    "GN-QR": "#E69F00",            # Orange
    "Levenberg-Exact": "#0072B2",  # Blue
    "Levenberg-FD": "#009E73",     # Bluish green
    "Forward": "#D55E00",
    "Central": "#0072B2",
    "Nationwide": "#0072B2",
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
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _plot_single_fit(t_all, series, res_dict, title, legend_loc, out_path):
    """Helper to plot one time series fit with its compact residual panel underneath."""
    apply_plot_style()
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(7.0, 5.2),
        gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.12},
        sharex=True,
    )

    t_dense = np.linspace(0, t_all[-1], 400)
    year_ticks = [0, 12, 24, 36, 48, 59]
    year_labels = ["2016", "2017", "2018", "2019", "2020", "Dec 20"]
    y_raw, scale = series["y_raw"], series["scale"]

    ax_top.plot(t_all, y_raw, "o-", color=COLORS["Data"], ms=3.5, lw=1.0, alpha=0.75, label="Actual cases")
    ax_bot.axhline(0.0, color="#666666", lw=0.8)

    for solver_name in ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]:
        res = res_dict[solver_name]
        y_dense = predict_gaussians(t_dense, res["x"]) * scale
        y_fit = predict_gaussians(t_all, res["x"]) * scale
        resid = y_fit - y_raw
        suffix = "" if res["status"] == "converged" else f" ({res['status']})"
        ax_top.plot(
            t_dense, y_dense,
            color=COLORS[solver_name], ls=LINE_STYLES[solver_name], lw=1.9,
            label=f"{solver_name}{suffix}",
        )
        ax_bot.plot(
            t_all, resid,
            color=COLORS[solver_name], ls=LINE_STYLES[solver_name], lw=1.3, alpha=0.9,
        )

    ax_top.set_title(title, fontweight="bold")
    ax_top.set_ylabel("Monthly Cases")
    ax_top.legend(loc=legend_loc, frameon=True, framealpha=0.92)
    ax_bot.set_ylabel("Residual")
    ax_bot.set_xlabel("Year (Month Index t)")
    ax_bot.set_xticks(year_ticks)
    ax_bot.set_xticklabels(year_labels)

    fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_data_fits(data, exp_out, fig_dir="outputs/figures"):
    """Fig 1a & 1b: Standalone Nationwide and Region XI monthly fits with residuals."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig_nat = _plot_single_fit(
        data["t"], data["nationwide"], exp_out["results"]["nat_good"],
        title="Nationwide Monthly Dengue Cases vs. Fitted Wave Model (k = 5)",
        legend_loc="upper left",
        out_path=fig_dir / "fig1a_fit_nationwide.png",
    )
    fig_reg = _plot_single_fit(
        data["t"], data["region"], exp_out["results"]["reg_good"],
        title=f"{data['region_name']} Monthly Dengue Cases vs. Fitted Wave Model (k = 5)",
        legend_loc="upper right",
        out_path=fig_dir / "fig1b_fit_region_xi.png",
    )
    return fig_nat, fig_reg


def plot_convergence(exp_out, fig_dir="outputs/figures"):
    """Fig 2a & 2b: Standalone residual norm and step norm convergence plots (poor init)."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    res_poor = exp_out["results"]["nat_poor"]
    tol_step = exp_out["config"]["tol_step"]

    # Fig 2a: Residual 2-norm vs. iteration
    fig_res, ax1 = plt.subplots(figsize=(6.8, 4.3))
    for solver_name in ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]:
        res = res_poor[solver_name]
        r_vals = np.maximum(res["history"]["res_norm"], 1e-16)
        it_r = np.arange(len(r_vals))
        ax1.semilogy(
            it_r, r_vals, color=COLORS[solver_name], ls=LINE_STYLES[solver_name],
            lw=2.0, marker="o", ms=3.0, markevery=max(1, len(it_r) // 12),
            label=f"{solver_name} ({res['status']})",
        )
    ax1.set_title("Residual 2-Norm vs. Iteration from Poor Start (Nationwide)", fontweight="bold")
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel(r"$\|r_k\|_2$ (scaled units)")
    ax1.legend(loc="best", frameon=True, framealpha=0.92)
    fig_res.savefig(fig_dir / "fig2a_convergence_residual.png", bbox_inches="tight")

    # Fig 2b: Step 2-norm vs. iteration
    fig_step, ax2 = plt.subplots(figsize=(6.8, 4.3))
    for solver_name in ["GN-Normal", "GN-QR", "Levenberg-Exact", "Levenberg-FD"]:
        res = res_poor[solver_name]
        s_vals = res["history"]["step_norm"]
        if len(s_vals) > 0:
            s_arr = np.maximum(s_vals, 1e-16)
            it_s = np.arange(1, len(s_arr) + 1)
            ax2.semilogy(
                it_s, s_arr, color=COLORS[solver_name], ls=LINE_STYLES[solver_name],
                lw=2.0, marker="o", ms=3.0, markevery=max(1, len(it_s) // 12),
                label=f"{solver_name} ({res['status']})",
            )
    ax2.axhline(tol_step, color="#555555", ls="--", lw=1.0, label=f"Step tolerance ({tol_step:.0e})")
    ax2.set_title("Step 2-Norm vs. Iteration from Poor Start (Nationwide)", fontweight="bold")
    ax2.set_xlabel("Iteration k")
    ax2.set_ylabel(r"$\|s_k\|_2$")
    ax2.legend(loc="best", frameon=True, framealpha=0.92)
    fig_step.savefig(fig_dir / "fig2b_convergence_step.png", bbox_inches="tight")

    return fig_res, fig_step


def plot_conditioning_svd(data, exp_out, fig_dir="outputs/figures"):
    """Fig 3a & 3b: Standalone conditioning-per-iteration and SVD singular-value spectrum plots."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 3a: cond_2(J) vs cond_2(J^T J) per iteration
    res_poor = exp_out["results"]["nat_poor"]
    lev_hist = res_poor["Levenberg-Exact"]["history"]
    gn_hist = res_poor["GN-Normal"]["history"]
    it_lev = np.arange(len(lev_hist["cond_J"]))
    it_gn = np.arange(len(gn_hist["cond_J"]))

    fig_cond, ax1 = plt.subplots(figsize=(6.8, 4.3))
    ax1.semilogy(it_lev, lev_hist["cond_J"], color=COLORS["Levenberg-Exact"], ls="-", lw=2.0, label=r"Levenberg-Exact: $\mathrm{cond}_2(J)$")
    ax1.semilogy(it_lev, lev_hist["cond_JTJ"], color=COLORS["Levenberg-Exact"], ls="--", lw=1.8, alpha=0.85, label=r"Levenberg-Exact: $\mathrm{cond}_2(J^T J)$")
    ax1.semilogy(it_gn, gn_hist["cond_J"], color=COLORS["GN-Normal"], ls="-", lw=2.0, marker="o", ms=3.5, label=r"GN-Normal (diverged): $\mathrm{cond}_2(J)$")
    ax1.semilogy(it_gn, gn_hist["cond_JTJ"], color=COLORS["GN-Normal"], ls="--", lw=1.8, marker="s", ms=3.5, label=r"GN-Normal (diverged): $\mathrm{cond}_2(J^T J)$")
    ax1.set_title("Conditioning per Iteration During Poor-Start Solve", fontweight="bold")
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel("2-Norm Condition Number")
    ax1.legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.4)
    fig_cond.savefig(fig_dir / "fig3a_conditioning_iter.png", bbox_inches="tight")

    # Fig 3b: Singular values of final Jacobian J
    spectra = exp_out["svd_spectra"]
    plot_specs = [
        ("Nationwide (k=5)", COLORS["Nationwide"], "o", "-"),
        (f"{data['region_name']} (k=5)", COLORS["Region"], "s", "-"),
        ("Well-separated 2-peak (2016-2017)", "#009E73", "^", "--"),
        ("Overlapping 2-peak (2018-2019Q1)", "#D55E00", "D", "--"),
    ]
    fig_svd, ax2 = plt.subplots(figsize=(6.8, 4.3))
    for label, color, marker, ls in plot_specs:
        sv = spectra[label]
        ax2.semilogy(np.arange(1, len(sv) + 1), sv, color=color, ls=ls, marker=marker, ms=4.8, lw=1.9, label=label)
    ax2.set_title("Singular Value Spectrum of Final Jacobian J (FNC Ch. 7.3)", fontweight="bold")
    ax2.set_xlabel("Singular Value Index i")
    ax2.set_ylabel(r"Singular Value $\sigma_i(J)$")
    ax2.set_xticks(np.arange(1, 17, 2))
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.4)
    fig_svd.savefig(fig_dir / "fig3b_svd_spectrum.png", bbox_inches="tight")

    return fig_cond, fig_svd


def plot_multistart(exp_out, fig_dir="outputs/figures"):
    """Fig 4a & 4b: Standalone multi-start success rate and iteration distribution plots."""
    apply_plot_style()
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_ms = exp_out["tables"]["multistart"]
    records = exp_out["multistart_records"]
    n_trials = exp_out["config"]["n_multistart"]
    solver_names = df_ms["Solver"].tolist()
    rates = df_ms["Success Rate (%)"].to_numpy()
    bar_colors = [COLORS[s] for s in solver_names]

    # Fig 4a: Success rate bar chart
    fig_rate, ax1 = plt.subplots(figsize=(6.6, 4.2))
    bars = ax1.bar(solver_names, rates, color=bar_colors, edgecolor="#222222", linewidth=0.8, width=0.55)
    for bar, rate in zip(bars, rates):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, rate + 2.0, f"{rate:.0f}%", ha="center", va="bottom", fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Convergence Success Rate (%)")
    ax1.set_title(f"Multi-Start Convergence Success Rate ({n_trials} Random Starts, seed = {exp_out['config']['seed']})", fontweight="bold")
    fig_rate.savefig(fig_dir / "fig4a_multistart_success.png", bbox_inches="tight")

    # Fig 4b: Iteration distribution boxplot
    iter_data, iter_labels = [], []
    for s in solver_names:
        conv_iters = [r["iterations"] for r in records[s] if r["converged"]]
        if len(conv_iters) > 0:
            iter_data.append(conv_iters)
            iter_labels.append(f"{s}\n(n={len(conv_iters)}, med={np.median(conv_iters):.0f})")
        else:
            iter_data.append([np.nan])
            iter_labels.append(f"{s}\n(n=0)")

    fig_iter, ax2 = plt.subplots(figsize=(6.8, 4.2))
    bp = ax2.boxplot(
        iter_data, tick_labels=iter_labels, patch_artist=True, widths=0.5,
        medianprops=dict(color="#111111", linewidth=1.8),
    )
    for patch, c in zip(bp["boxes"], bar_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.set_ylabel("Iterations to Converge")
    ax2.set_title("Iteration Distribution Across Converged Multi-Start Runs", fontweight="bold")
    ax2.tick_params(axis="x", labelsize=8.4)
    fig_iter.savefig(fig_dir / "fig4b_multistart_iters.png", bbox_inches="tight")

    return fig_rate, fig_iter


def plot_fd_stepsize(exp_out, fig_dir="outputs/figures"):
    """Fig 5: Standalone log-log plot of FD Jacobian error vs. step size h."""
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
    ax.set_title("Finite-Difference Jacobian Accuracy vs. Step Size h (FNC Ch. 1.1 & 5.4)", fontweight="bold")
    ax.invert_xaxis()
    ax.legend(loc="upper center", frameon=True, framealpha=0.92)

    fig.savefig(fig_dir / "fig5_fd_stepsize.png", bbox_inches="tight")
    return fig


def _plot_single_decomposition(t_all, series, x, title, out_path):
    """Plot NLLS wave decomposition: endemic baseline + individual separated Gaussian waves."""
    apply_plot_style()
    t_dense = np.linspace(0, t_all[-1], 400)
    year_ticks = [0, 12, 24, 36, 48, 59]
    year_labels = ["2016", "2017", "2018", "2019", "2020", "Dec 20"]

    y_raw, scale = series["y_raw"], series["scale"]
    baseline = x[0] * scale
    peaks = x[1:].reshape(-1, 3)
    order = np.argsort(peaks[:, 1])

    wave_colors = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    # Endemic baseline band
    ax.fill_between(t_dense, 0, baseline, color="#BBBBBB", alpha=0.35, label=f"Endemic baseline ({baseline:,.0f}/mo)")

    # Individual separated Gaussian components (stacked above baseline)
    y_total = np.full_like(t_dense, baseline)
    month_abbr = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for idx_plot, p_idx in enumerate(order):
        a, mu, sigma = peaks[p_idx]
        comp = (a * scale) * np.exp(-0.5 * ((t_dense - mu) / sigma) ** 2)
        y_total += comp
        cal_idx = int(round(float(mu)))
        cal_label = f"{month_abbr[cal_idx % 12]} {2016 + cal_idx // 12}"
        ax.fill_between(
            t_dense, baseline, baseline + comp,
            color=wave_colors[idx_plot % len(wave_colors)], alpha=0.25,
        )
        ax.plot(
            t_dense, baseline + comp,
            color=wave_colors[idx_plot % len(wave_colors)], lw=1.6, ls="--",
            label=f"Wave {idx_plot + 1}: {cal_label} (FWHM {2.355 * sigma:.1f} mo)",
        )

    # Observed data and total reconstructed curve
    ax.plot(t_all, y_raw, "o", color=COLORS["Data"], ms=3.4, alpha=0.75, label="Reported cases")
    ax.plot(t_dense, y_total, color="#111111", lw=1.9, label="Total NLLS fit")

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Year (Month Index t)")
    ax.set_ylabel("Monthly Cases")
    ax.set_xticks(year_ticks)
    ax.set_xticklabels(year_labels)
    ax.set_ylim(0, max(float(np.max(y_raw)), float(np.max(y_total))) * 1.15)
    ax.legend(loc="upper left" if "Nationwide" in title else "upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_wave_decomposition(data, exp_out, fig_dir="outputs/figures"):
    """Fig 6a & 6b: Standalone NLLS outbreak wave decompositions (Nationwide & Region XI)."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    x_nat = exp_out["results"]["nat_good"]["Levenberg-Exact"]["x"]
    x_reg = exp_out["results"]["reg_good"]["Levenberg-Exact"]["x"]

    fig_nat = _plot_single_decomposition(
        data["t"], data["nationwide"], x_nat,
        title="Nationwide NLLS Outbreak Wave Decomposition (2016–2020)",
        out_path=fig_dir / "fig6a_decomposition_nationwide.png",
    )
    fig_reg = _plot_single_decomposition(
        data["t"], data["region"], x_reg,
        title=f"{data['region_name']} NLLS Outbreak Wave Decomposition (2016–2020)",
        out_path=fig_dir / "fig6b_decomposition_region_xi.png",
    )
    return fig_nat, fig_reg


def generate_all_figures(data, exp_out, fig_dir="outputs/figures"):
    """Build, save, and return all 11 standalone figures."""
    f1a, f1b = plot_data_fits(data, exp_out, fig_dir=fig_dir)
    f2a, f2b = plot_convergence(exp_out, fig_dir=fig_dir)
    f3a, f3b = plot_conditioning_svd(data, exp_out, fig_dir=fig_dir)
    f4a, f4b = plot_multistart(exp_out, fig_dir=fig_dir)
    f5 = plot_fd_stepsize(exp_out, fig_dir=fig_dir)
    f6a, f6b = plot_wave_decomposition(data, exp_out, fig_dir=fig_dir)
    return {
        "fig1a": f1a, "fig1b": f1b,
        "fig2a": f2a, "fig2b": f2b,
        "fig3a": f3a, "fig3b": f3b,
        "fig4a": f4a, "fig4b": f4b,
        "fig5": f5,
        "fig6a": f6a, "fig6b": f6b,
    }
