# 3D Weather Sweet-Spot Modeling of Philippine Dengue via Nonlinear Least Squares (MATH 176)

**Authors:**
- CARBONEL, JAMES NILBERT
- MALABUTE, ZYRELLE ANN
- MORALES, FRANCIS PAUL KOLLIN

---

## 1. Project Overview & Goal

This repository contains the Python codebase, experiments, and figures for our undergraduate Numerical Analysis I (MATH 176) mini-project on **nonlinear least squares (NLLS)** data fitting, based on Tobin Driscoll and Richard Braun's *Fundamentals of Numerical Computation (FNC)*.

Our goal is to fit an 8-parameter **3D multiplicative Gaussian model** relating lagged weekly **Temperature**, **Specific Humidity**, and **Rainfall** to Philippine dengue incidence (2016–2025) for two connected reasons:
1. **Bounded environmental response:** A 3D linear plane assumes dengue keeps increasing or decreasing forever as weather gets hotter or wetter, so it cannot represent a bounded environmental sweet spot where mosquito breeding and survival peak. Nonlinear least squares (NLLS) jointly estimates the baseline ($c$), peak height ($A$), optimal weather centers ($T_{\text{opt}}, H_{\text{opt}}, R_{\text{opt}}$), and tolerance widths ($\sigma_T, \sigma_H, \sigma_R$) inside the exponential.
2. **Numerical algorithm comparison:** Fitting an 8-parameter 3D bell curve to correlated tropical weather data creates strongly coupled, ill-conditioned Jacobians. We rigorously compare how the four MATH 176 NLLS solvers behave in terms of:
   - **Train and 2024–2025 test accuracy** compared against a 3D linear least squares baseline (via thin QR)
   - **Convergence speed and reliability** across good starts, poor starts, and 50 randomized multi-start trials
   - **Feature scaling and conditioning** (raw unscaled vs. standardized inputs; $\text{cond}_2(J)$ vs. $\text{cond}_2(J^T J)$)
   - **Exact vs. finite-difference Jacobians** (including the V-shaped truncation vs. rounding error tradeoff)
   - **Wide vs. narrow climate identifiability** via the 8-value SVD spectrum of $J$

All methods stay strictly within our MATH 176 syllabus: floating-point precision and conditioning (FNC Ch. 1 & 2.7–2.8), Normal Equations and thin QR factorization (FNC Ch. 3.1–3.3), Gauss-Newton and Levenberg's method (FNC Ch. 4.6–4.7), finite-difference Jacobians (FNC Ch. 5.4–5.5), and SVD (FNC Ch. 7.3).

---

## 2. Dataset Description & Preprocessing

- **Source:** UPRI-NOAH / DOH *Dengue and Environmental Variables Dataset* (`data/Dengue_Environmental-Vars_Dataset.xlsx`, sheet: `Regional Data`, 2016–2025).
- **Columns Used:** `REGION`, `YR`, `WN`, `DC_DOH`, `RF_HDX` (mm/week), `Temp_ERA5-Land` (°C), `SH_ERA5-Land` (g/kg), `FLAG_DEKADAL_APPROX`, and `FLAG_PLAUSIBILITY`.
- **Quality Flags & Cleaning (7,072 raw rows across 17 regions):**
  - `0` missing values in the core dengue and weather columns.
  - `FLAG_PLAUSIBILITY == 1` (>500% week-over-week dengue jump): `6` rows dropped.
  - `FLAG_DEKADAL_APPROX == 1` (10-day CHIRPS rainfall disaggregation): flagged on all `7,072` rows (100% of `Regional Data`), so these rows are retained and explicitly documented.
- **Gap-Safe 3-Week Weather Lag (`LAG_WEEKS = 3`):** Because years 2020 and 2021 are absent from the regional sheet, lagged features (`T_lag`, `H_lag`, `R_lag`) are matched strictly within each `REGION` across consecutive `(YR, WN)` weeks (`week_idx = YR * 52 + (WN - 1)`). This drops `102` boundary weeks (2016 W1–W3 and 2022 W1–W3 across 17 regions) and prevents any weather leakage across the 2020–2021 gap, leaving **6,964 clean rows**.
- **Two Datasets & Chronological Train/Test Split (`YR <= 2023` train / `YR >= 2024` test):**
  1. **Pooled All Regions (17 regions):** 5,196 train / 1,768 test rows. Each region's `DC_DOH` is divided by its **training-set mean** (relative dengue index where `1.0` = typical week for that region) so high-population regions like NCR do not dominate cooler regions like CAR.
  2. **Single Region (`REGION XI`):** 306 train / 104 test rows. `DC_DOH` is divided by its training-set max (`629` cases) during optimization and multiplied back when reporting RMSE and MAE in actual weekly case counts.
- **Standardization & Back-Conversion:** `T_lag`, `H_lag`, and `R_lag` are standardized using **training-set mean and standard deviation** for optimization (raw unscaled arrays are also retained for Experiment 4). Fitted standardized parameters are converted back to physical units (°C, g/kg, mm/week) via `params_to_physical`.

---

## 3. Mathematical Model & Numerical Methods

### 8-Parameter 3D Multiplicative Gaussian
For lagged weather vector $(T_i, H_i, R_i)$ and parameter vector $x = [c, A, T_{\text{opt}}, \sigma_T, H_{\text{opt}}, \sigma_H, R_{\text{opt}}, \sigma_R]$:

$$\hat{y}(T, H, R; x) = c + A \exp\!\left( -\frac{(T - T_{\text{opt}})^2}{2\sigma_T^2} - \frac{(H - H_{\text{opt}})^2}{2\sigma_H^2} - \frac{(R - R_{\text{opt}})^2}{2\sigma_R^2} \right)$$

We minimize $\frac{1}{2}\|r(x)\|_2^2$ where $r_i(x) = \hat{y}(T_i, H_i, R_i; x) - y_i$, and compare against a **3D linear least squares baseline** $\hat{y}_{\text{lin}} = b_0 + b_1 T + b_2 H + b_3 R$ solved via thin QR factorization (FNC Ch. 3.3).

### Analytic vs. Finite-Difference Jacobians
- **Analytic Jacobian $J(x) \in \mathbb{R}^{m \times 8}$:** Exact partial derivatives with respect to $c, A, T_{\text{opt}}, \sigma_T, H_{\text{opt}}, \sigma_H, R_{\text{opt}}, \sigma_R$.
- **Finite-Difference Jacobian $J_{\text{fd}}(x; h)$:** Forward ($O(h)$ truncation) and central ($O(h^2)$ truncation) approximations verified against $J(x)$ using the relative 2-norm error (passes with `6.875e-11 < 1e-6`).

### Four NLLS Solvers (Unchanged Core in `src/solvers.py`)
1. **GN-Normal:** Solves $(J^T J) s_k = -J^T r_k$ using `np.linalg.solve` (LU with row pivoting).
2. **GN-QR:** Solves $\min \|J s_k + r_k\|_2$ via thin QR factorization + back substitution.
3. **Levenberg-Exact (FNC Ch. 4.6–4.7):** Solves the augmented system $[J;\; \sqrt{\lambda}\, I]\, s_k \approx [-r_k;\; 0]$ via thin QR + back substitution, adjusting $\lambda$ up by $4\times$ on rejected steps and down by $0.1\times$ on accepted steps.
4. **Levenberg-FD:** Same Levenberg solver using forward finite differences with $h = \sqrt{\varepsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$.

### Conditioning via SVD (FNC Ch. 7.3)
Singular values $\sigma_1 \ge \dots \ge \sigma_8$ of $J$ are computed via `np.linalg.svd` to measure $\text{cond}_2(J) = \sigma_1 / \sigma_8$ and compare wide national climate ranges against Region XI's narrow 4 °C temperature range.

---

## 4. How the Methods Are Applied in Python

- **`src/data_loader.py`:** Reads `Regional Data` via `openpyxl`, cleans flags, constructs gap-safe 3-week lags, builds chronological train/test splits, standardizes inputs, and provides `params_to_physical`.
- **`src/model.py`:** Implements `predict_weather_gaussian`, `residual`, `analytic_jacobian` ($m \times 8$), `finite_diff_jacobian`, `verify_jacobian`, `fit_linear_baseline_qr`, and `check_valid_params` (safely catching near-zero widths $|\sigma| < 10^{-8}$, overflows, non-finite values, and singular matrices).
- **`src/solvers.py`:** Implements `GN-Normal`, `GN-QR`, `Levenberg-Exact`, `Levenberg-FD`, `back_substitute`, `svd_conditioning`, and `scipy_lm_sanity_check` from scratch in NumPy.
- **`src/experiments.py`:** Runs all 7 experiments (`seed = 42`) and exports `outputs/results_summary.csv`, `outputs/sweet_spot_parameters.csv`, and strictly valid `outputs/results_summary.json`.
- **`src/plotting.py`:** Generates and saves all 13 standalone 300 DPI colorblind-friendly figures in `outputs/figures/`.

---

## 5. Testing & Experimental Setup

1. **Good Initial Guess (Standardized):** `c` at 25th percentile of $y$, `A` at (90th − 25th) percentile, centers at mean weather of top-decile dengue weeks, $\sigma = 1.0$. Evaluated on both Pooled All Regions and Region XI against the 3D linear QR baseline (train and 2024–2025 test RMSE).
2. **Poor / Shifted Initial Guess:** Because nonlinear least squares is non-convex, a good starting guess only tests local convergence near the optimum; shifting centers by $(-2.2, +2.2, -2.0)$ and scaling widths by $(0.4, 2.5, 0.4)$ tests global robustness when the initial linear approximation is poor, exposing Gauss-Newton divergence versus Levenberg recovery.
3. **50-Trial Multi-Start Sensitivity (`seed = 42`):** Perturbed starts on both Pooled All Regions and Region XI.
4. **Raw (Unscaled) vs. Standardized Inputs:** Runs all four solvers on raw unscaled `Temp_ERA5-Land`, `SH_ERA5-Land`, and `RF_HDX` on Pooled All Regions to measure how scale mismatch inflates $\text{cond}_2(J)$ and $\text{cond}_2(J^T J)$.
5. **Finite-Difference Step-Size Sweep:** Evaluates $\|J_{\text{fd}}(h) - J_{\text{exact}}\|_2 / \|J_{\text{exact}}\|_2$ across $h = 10^{-1}, \dots, 10^{-15}$ for forward and central differences.
6. **SVD Conditioning:** Compares the 8 singular values of $J$ across Pooled Standardized, Pooled Raw, and Region XI Standardized.
7. **SciPy Sanity Check:** Confirms `Levenberg-Exact` matches `scipy.optimize.least_squares(..., method="lm")`.

### Exact Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `SEED` | `42` | Random seed (`np.random.default_rng(42)`) |
| `LAG_WEEKS` | `3` | Gap-safe weather lag (consecutive weekly steps) |
| `TRAIN_END_YEAR` | `2023` | Chronological split (`<= 2023` train, `>= 2024` test) |
| `max_iter` | `200` | Maximum iterations per solver |
| `tol_grad` | `1e-8` | Gradient stopping rule ($\|J^T r\|_2 < 10^{-8}$) |
| `tol_step` | `1e-8` | Step-size stopping rule ($\|s_k\|_2 < 10^{-8}$) |
| `tol_res` | `1e-6` | Relative residual decrease rule ($|\Delta\|r\|_2|/\|r\|_2 < 10^{-6}$) |
| `lambda_init` | `1e-2` | Initial Levenberg damping parameter $\lambda_0$ |
| `lambda_up` / `lambda_down` | `4.0` / `0.1` | Multiplicative update factors for $\lambda$ (FNC Ch. 4.6) |
| `fd_step` ($h$) | $\sqrt{\varepsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$ | Forward finite-difference step size for `Levenberg-FD` |
| `n_multistart` | `50` | Number of randomized trials per dataset |

---

## 6. Summary of Outputs & Repository Structure

```text
.
├── data/
│   └── Dengue_Environmental-Vars_Dataset.xlsx  # UPRI-NOAH / DOH regional weekly dataset (2016–2025)
├── src/
│   ├── __init__.py                             # Package marker
│   ├── data_loader.py                          # Excel loader, flag filtering, gap-safe lag, scaling
│   ├── model.py                                # 8-param 3D Gaussian, analytic/FD Jacobians, 3D linear QR baseline
│   ├── solvers.py                              # GN-Normal, GN-QR, Levenberg-Exact, Levenberg-FD, SciPy check
│   ├── experiments.py                          # Runs all 7 experiments and saves CSV/JSON summaries
│   └── plotting.py                             # Generates and saves all 13 standalone 300 DPI PNGs
├── outputs/
│   ├── results_summary.csv                     # Good/poor/raw solver metrics vs. linear QR baseline
│   ├── sweet_spot_parameters.csv               # Fitted physical-unit parameters (°C, g/kg, mm/wk)
│   ├── region_xi_monthly_risk.csv              # Monthly NLLS high-risk weather frequency & cases (Region XI)
│   ├── results_summary.json                    # Complete structured results
│   └── figures/
│       ├── fig1a_slice_TH_pooled.png           # Pooled (T, H) 2D contour slice
│       ├── fig1b_slice_TR_pooled.png           # Pooled (T, R) 2D contour slice
│       ├── fig1c_slice_HR_pooled.png           # Pooled (H, R) 2D contour slice
│       ├── fig2a_convergence_residual.png      # Residual 2-norm vs. iteration (poor start)
│       ├── fig2b_convergence_step.png          # Step 2-norm vs. iteration (poor start)
│       ├── fig3a_conditioning_iter.png         # Standardized vs. raw cond_2(J) & cond_2(J^T J)
│       ├── fig3b_svd_spectrum.png              # 8-parameter SVD spectrum (Pooled vs. Region XI)
│       ├── fig4a_multistart_success.png        # 50-trial success rates (Pooled & Region XI)
│       ├── fig4b_multistart_iters.png          # Iteration distribution (Pooled converged runs)
│       ├── fig5_fd_stepsize.png                # 8-param FD step-size V-curve (forward vs. central)
│       ├── fig6a_slice_TH_region_xi.png        # Region XI (T, H) 2D contour slice
│       ├── fig6b_slice_TR_region_xi.png        # Region XI (T, R) 2D contour slice
│       ├── fig6c_slice_HR_region_xi.png        # Region XI (H, R) 2D contour slice
│       ├── fig7a_monthly_risk_region_xi.png    # Region XI monthly high-risk weather frequency & cases
│       └── fig7b_monthly_risk_pooled.png       # Pooled monthly high-risk weather frequency & cases
├── dengue_nlls_analysis.ipynb                  # Main runner notebook (all outputs & 15 plots inline)
├── requirements.txt                            # Minimal Python dependencies (includes openpyxl)
└── README.md                                   # Project documentation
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
   Then select **Kernel → Restart & Run All**.
3. **Or execute headlessly from the terminal:**
   ```bash
   jupyter nbconvert --to notebook --execute --inplace dengue_nlls_analysis.ipynb
   ```

---

## 8. References

1. T. A. Driscoll and R. J. Braun, *Fundamentals of Numerical Computation*, SIAM, 2017 (Chapters 1, 2.7–2.8, 3.1–3.3, 4.6–4.7, 5.4–5.5, and 7.3).
2. UPRI-NOAH / Philippine Department of Health (DOH), *Dengue and Environmental Variables Dataset (`Regional Data`, 2016–2025)* (`data/Dengue_Environmental-Vars_Dataset.xlsx`, integrating DOH surveillance, ERA5-Land temperature & specific humidity, and CHIRPS/HDX rainfall).
3. Python Scientific Stack: `numpy`, `scipy`, `pandas`, `matplotlib`, `openpyxl`, and `jupyter`.
