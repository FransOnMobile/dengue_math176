# Philippine Dengue Outbreak Fitting via Nonlinear Least Squares (MATH 176)

**Authors:**
- CARBONEL, JAMES NILBERT
- MALABUTE, ZYRELLE ANN
- MORALES, FRANCIS PAUL KOLLIN

---

## 1. Project Overview & Goal

This repository contains the Python codebase, experiments, and figures for our undergraduate Numerical Analysis I (MATH 176) mini-project on **nonlinear least squares (NLLS)** data fitting, based on Tobin Driscoll and Richard Braun's *Fundamentals of Numerical Computation (FNC)*.

Our goal is to fit a multi-peak nonlinear wave model to monthly Philippine dengue case counts (2016–2020) for two tightly connected reasons:
1. **Why Nonlinear Least Squares (NLLS) is uniquely required:** Raw monthly case counts only show the blended total curve, and ordinary linear least squares cannot solve for unknown outbreak peak dates ($\mu_j$) or wave durations ($\sigma_j$) because both appear nonlinearly inside the exponential terms. Only NLLS can simultaneously **decompose overlapping outbreaks** into their hidden endemic baseline ($c$) and individual Gaussian waves—separating, for example, the decaying tail of the 2019 national epidemic from the early 2020 wave, or separating a sharp July 2016 spike in Region XI from a year-long elevated wave underneath it.
2. **Numerical algorithm comparison:** Separating overlapping waves creates strongly coupled, ill-conditioned Jacobians. We rigorously compare how the four MATH 176 NLLS methods behave on this exact decomposition problem in terms of:
   - **Accuracy** (RMSE and MAE in actual case counts)
   - **Convergence speed** (iterations and runtime)
   - **Conditioning and numerical stability** ($\text{cond}_2(J)$ vs. $\text{cond}_2(J^T J)$ and SVD singular value spectra)
   - **Sensitivity to starting guesses** (good start, shifted/poor start, and 50 randomized multi-start trials)
   - **Exact vs. finite-difference Jacobians** (including the truncation vs. rounding error tradeoff across step sizes $h$)

All methods stay strictly within our MATH 176 syllabus: floating-point arithmetic and conditioning (FNC Ch. 1 & 2.7–2.8), Normal Equations and thin QR factorization (FNC Ch. 3.1–3.3), Gauss-Newton and Levenberg's method (FNC Ch. 4.6–4.7), finite-difference derivatives (FNC Ch. 5.4–5.5), and SVD (FNC Ch. 7.3).

---

## 2. Dataset Description & Preprocessing

- **Source:** Kaggle — *Philippines Dengue Cases 2016–2020* (Department of Health / DOH monthly surveillance data), stored at `data/dengue.csv`.
- **Size & Completeness:** 1,020 rows across 17 Philippine regions, 5 columns (`Month`, `Year`, `Region`, `Dengue_Cases`, `Dengue_Deaths`), 0 missing values, covering January 2016 to December 2020 (60 months).
- **Two Series Compared:**
  - **Nationwide total:** Sum of `Dengue_Cases` across all 17 regions each month (range: 2,461 to 89,642 cases). Shows five large annual waves, including the extreme 2019 surge and a double-humped 2018–early 2019 wave.
  - **Region XI:** Monthly cases for `Region XI` alone (range: 51 to 2,330 cases). Smaller counts with sharper, noisier local peaks, letting us test solver behavior on both aggregate and regional data.
- **Chronological Indexing:** `Month` (text) and `Year` (2016–2020) are mapped to a single integer index $t = 0, 1, \dots, 59$ via $t = 12(\text{Year} - 2016) + (\text{Month\_Num} - 1)$.
- **Scaling:** During optimization, each series is divided by its maximum case count ($y_{\text{scaled}} = y / \max(y) \in [0, 1]$). Scaling keeps baseline and amplitude parameters near $O(1)$, preventing large conditioning distortions or floating-point overflow. After optimization, fitted curves are multiplied back by $\max(y)$ so RMSE and MAE are always reported in actual monthly dengue cases.

---

## 3. Mathematical Model & Numerical Methods

### Sum-of-Gaussians Model & Residuals
We model monthly cases as a constant baseline plus $k$ Gaussian peaks ($k = 5$ for the five annual waves in 2016–2020, and $k = 2$ for short window comparisons):

$$\hat{y}(t; x) = c + \sum_{j=1}^{k} a_j \exp\!\left(-\frac{(t - \mu_j)^2}{2\sigma_j^2}\right)$$

The parameter vector $x \in \mathbb{R}^{1 + 3k}$ holds $[c, a_1, \mu_1, \sigma_1, \dots, a_k, \mu_k, \sigma_k]$. The residual vector is $r_i(x) = \hat{y}(t_i; x) - y_i$, and we minimize $\frac{1}{2}\|r(x)\|_2^2$.

### Analytic vs. Finite-Difference Jacobians
- **Analytic Jacobian $J(x)$:** Letting $g_{ij} = \exp\!\left(-\frac{(t_i - \mu_j)^2}{2\sigma_j^2}\right)$, the exact partial derivatives are:
  $$\frac{\partial r_i}{\partial c} = 1, \quad \frac{\partial r_i}{\partial a_j} = g_{ij}, \quad \frac{\partial r_i}{\partial \mu_j} = a_j g_{ij}\frac{t_i - \mu_j}{\sigma_j^2}, \quad \frac{\partial r_i}{\partial \sigma_j} = a_j g_{ij}\frac{(t_i - \mu_j)^2}{\sigma_j^3}$$
- **Finite-Difference Jacobian $J_{\text{fd}}(x; h)$:** Approximates each column $j$ using either forward differences $(r(x + h e_j) - r(x))/h$ ($O(h)$ truncation error) or central differences $(r(x + h e_j) - r(x - h e_j))/(2h)$ ($O(h^2)$ truncation error).

### Four NLLS Solvers
1. **GN-Normal (Gauss-Newton via Normal Equations):** At each step, solves $(J^T J) s_k = -J^T r_k$ directly. Fast, but forming $J^T J$ squares the condition number ($\text{cond}_2(J^T J) \approx \text{cond}_2(J)^2$) and full steps can overshoot.
2. **GN-QR (Gauss-Newton via Thin QR):** Solves $\min_{s_k} \|J s_k + r_k\|_2$ using thin QR factorization without forming $J^T J$, avoiding condition-number squaring. Still takes unregularized full steps.
3. **Levenberg-Exact (FNC Ch. 4.6–4.7):** Regularizes the Gauss-Newton step by solving the augmented least-squares system
   $$\begin{bmatrix} J \\ \sqrt{\lambda}\, I \end{bmatrix} s_k \approx \begin{bmatrix} -r_k \\ 0 \end{bmatrix}$$
   via thin QR. If $\|r(x_k + s_k)\|_2 < \|r(x_k)\|_2$, the step is accepted and $\lambda$ decreases; otherwise the step is rejected and $\lambda$ increases.
4. **Levenberg-FD:** Identical to `Levenberg-Exact`, except $J$ is computed using forward finite differences with $h = \sqrt{\varepsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$.

### Conditioning via SVD (FNC Ch. 7.3)
Using the singular values $\sigma_1 \ge \dots \ge \sigma_p \ge 0$ of $J$, we compute $\text{cond}_2(J) = \sigma_1 / \sigma_p$ and inspect the full singular value spectrum to see when overlapping peaks produce small singular values and ill-conditioned Jacobians.

---

## 4. How the Methods Are Applied in Python

All implementation lives inside `src/` so the notebook stays a thin, readable driver:

- **`src/data_loader.py`:** Reads `data/dengue.csv` with `pandas`, builds `t = 0..59`, aggregates Nationwide and `Region XI` series, scales $y$ by `np.max(y)`, and returns a summary `DataFrame`.
- **`src/model.py`:** Implements `predict_gaussians`, `residual`, `analytic_jacobian`, `finite_diff_jacobian` (forward and central), `verify_jacobian` (2-norm relative error check), and `check_valid_params`.
  - **Safe divergence handling:** Before accepting any parameter update, `check_valid_params` checks for non-finite values, non-positive/near-zero widths ($\sigma_j \le 10^{-3}$), runaway widths ($\sigma_j > 50$), amplitude overflows ($|a_j| > 10^3$), or out-of-bounds centers ($\mu_j \notin [-30, 90]$). Singular matrices (`np.linalg.LinAlgError`) are caught cleanly; instead of crashing, the solver stops and records `status = "diverged"` with a short reason.
- **`src/solvers.py`:**
  - `GN-Normal` calls `np.linalg.solve(J.T @ J, -J.T @ r)` (LU factorization with row pivoting).
  - `GN-QR` calls `np.linalg.qr(J, mode="reduced")` followed by our from-scratch `back_substitute(R, Q.T @ (-r))`.
  - `Levenberg-Exact` and `Levenberg-FD` stack `np.vstack([J, np.sqrt(lam) * I])` and `np.concatenate([-r, 0])`, then solve via the same thin QR + `back_substitute` routine.
  - `svd_conditioning` calls `np.linalg.svd(..., compute_uv=False)` on both $J$ and $J^T J$ at every iteration to record $\text{cond}_2(J)$, $\text{cond}_2(J^T J)$, and final singular values.
  - `scipy_lm_sanity_check` calls `scipy.optimize.least_squares(..., method="lm")` once as a reference check.
- **`src/experiments.py`:** Runs all 5 experiments with a fixed `np.random.default_rng(42)`, prints/returns pandas DataFrames, and writes `outputs/results_summary.csv` and strictly valid `outputs/results_summary.json`.
- **`src/plotting.py`:** Generates and saves all 5 figures at 300 DPI using a colorblind-friendly Okabe-Ito palette and returns the `matplotlib` figure objects for inline display.

---

## 5. Testing & Experimental Setup

1. **Experiment 1 — Good Initial Guess:** Peaks placed near annual local maxima of the 3-month smoothed series for both Nationwide and `Region XI` ($k = 5$). Records RMSE, MAE, final $\|r\|_2$, iterations, runtime (ms), max $\text{cond}_2(J)$, and max $\text{cond}_2(J^T J)$.
2. **Experiment 2 — Poor / Shifted Initial Guess:** Peak centers shifted by $\pm 2$ months and widths scaled by $1.5\times$ / $0.7\times$ to expose where unregularized `GN-Normal` and `GN-QR` diverge while `Levenberg-Exact` and `Levenberg-FD` recover.
3. **Experiment 3 — 50-Trial Multi-Start Sensitivity Test:** 50 randomized starting guesses perturbed around the Nationwide good guess (`seed = 42`). Records convergence success rate (%), median iterations, and median RMSE.
4. **Experiment 4 — Finite-Difference Step-Size Tradeoff (FNC Ch. 1.1 & 5.4):** Evaluates $\|J_{\text{fd}}(h) - J_{\text{exact}}\|_2 / \|J_{\text{exact}}\|_2$ for $h = 10^{-1}, 10^{-2}, \dots, 10^{-15}$ using both forward and central differences, illustrating the V-shaped tradeoff between truncation error and rounding error.
5. **Experiment 5 — Conditioning via SVD (FNC Ch. 7.3):** Computes singular values of $J$ at the final fit for Nationwide ($k = 5$), `Region XI` ($k = 5$), a well-separated 2-peak window (`2016–2017`), and an overlapping 2-peak window (`2018–2019Q1`), plus per-iteration $\text{cond}_2(J)$ vs. $\text{cond}_2(J^T J)$.
6. **SciPy Sanity Check:** Verifies `Levenberg-Exact` matches `scipy.optimize.least_squares(..., method="lm")` (`0.00` RMSE difference on both Nationwide and `Region XI`).

### Exact Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `seed` | `42` | Random seed (`np.random.default_rng(42)`) |
| `k` | `5` (and `2`) | Number of Gaussian peaks (5 annual waves; 2 for window test) |
| `max_iter` | `200` | Maximum iterations per solver |
| `tol_grad` | `1e-8` | Gradient stopping rule ($\|J^T r\|_2 < 10^{-8}$) |
| `tol_step` | `1e-8` | Step-size stopping rule ($\|s_k\|_2 < 10^{-8}$) |
| `lambda_init` | `1e-2` | Initial Levenberg damping parameter $\lambda_0$ |
| `lambda_up` / `lambda_down` | `4.0` / `0.1` | Multiplicative update factors for $\lambda$ (FNC Ch. 4.6) |
| `lambda_min` / `lambda_max` | `1e-12` / `1e10` | Lower and upper bounds on $\lambda$ |
| `fd_step` ($h$) | $\sqrt{\varepsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$ | Forward finite-difference step size for `Levenberg-FD` |
| `n_multistart` | `50` | Number of randomized trials in the multi-start test |

---

## 6. Summary of Outputs & Repository Structure

```text
.
├── data/
│   └── dengue.csv                     # Monthly Philippine dengue cases (2016–2020, 17 regions)
├── src/
│   ├── __init__.py                    # Package marker
│   ├── data_loader.py                 # CSV loading, t=0..59 indexing, scaling, summary table
│   ├── model.py                       # Sum-of-Gaussians model, analytic/FD Jacobians, derivative check
│   ├── solvers.py                     # GN-Normal, GN-QR, Levenberg-Exact, Levenberg-FD, SciPy check
│   ├── experiments.py                 # Runs all 5 experiments and saves CSV/JSON summaries
│   └── plotting.py                    # Generates and saves all 5 figures (300 DPI PNGs)
├── outputs/
│   ├── results_summary.csv            # Good/poor init and 2-peak window metrics
│   ├── outbreak_parameters.csv        # Fitted calendar peak months, durations (FWHM), and onset dates
│   ├── results_summary.json           # Complete structured results (all experiments, outbreak profile & SciPy check)
│   └── figures/
│       ├── fig1a_fit_nationwide.png        # Nationwide monthly cases vs. fitted curves + residuals
│       ├── fig1b_fit_region_xi.png         # Region XI monthly cases vs. fitted curves + residuals
│       ├── fig2a_convergence_residual.png  # Residual 2-norm ||r_k||_2 vs. iteration (poor init)
│       ├── fig2b_convergence_step.png      # Step 2-norm ||s_k||_2 vs. iteration (poor init)
│       ├── fig3a_conditioning_iter.png     # cond_2(J) vs. cond_2(J^T J) per iteration
│       ├── fig3b_svd_spectrum.png          # SVD singular value spectrum of final Jacobian J
│       ├── fig4a_multistart_success.png    # Convergence success rate (%) across 50 random starts
│       ├── fig4b_multistart_iters.png      # Iteration distribution across converged runs
│       ├── fig5_fd_stepsize.png            # Log-log FD Jacobian error vs. step size h
│       ├── fig6a_decomposition_nationwide.png # Nationwide NLLS wave decomposition (baseline + 5 waves)
│       └── fig6b_decomposition_region_xi.png  # Region XI NLLS wave decomposition (baseline + 5 waves)
├── dengue_nlls_analysis.ipynb         # Main runner notebook reproducing all tables and all 11 figures
├── requirements.txt                   # Minimal Python dependencies
└── README.md                          # Project documentation
```

---

## 7. Setup & How to Run

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
2. **Run interactively in Jupyter (`dengue_nlls_analysis.ipynb` is our main runner):**
   ```bash
   jupyter notebook dengue_nlls_analysis.ipynb
   ```
   Then select **Kernel → Restart & Run All** to reproduce every table and all 11 standalone figures.
3. **Or run the notebook headlessly from the terminal:**
   ```bash
   jupyter nbconvert --to notebook --execute --inplace dengue_nlls_analysis.ipynb
   ```
   This executes all cells top-to-bottom, saves all outputs and plots inline, and refreshes `outputs/`.

---

## 8. References

1. T. A. Driscoll and R. J. Braun, *Fundamentals of Numerical Computation*, SIAM, 2017 (Chapters 1, 2.7–2.8, 3.1–3.3, 4.6–4.7, 5.4–5.5, and 7.3).
2. Philippine Department of Health (DOH), *Philippines Dengue Cases 2016–2020*, Kaggle dataset (`data/dengue.csv`).
3. Python Scientific Stack: `numpy`, `scipy`, `pandas`, `matplotlib`, and `jupyter`.
