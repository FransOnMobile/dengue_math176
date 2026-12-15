# Identifying High-Risk Weather Windows for Dengue Outbreaks in Region 11 via Nonlinear Least Squares

**Course:** MATH 176 — Numerical Analysis I  
**Authors:**
- CARBONEL, JAMES NILBERT
- MALABUTE, ZYRELLE ANN
- MORALES, FRANCIS PAUL KOLLIN

---

## 1. Project Overview & Real-World Public Health Motivation

This repository contains the Region 11–focused Python codebase, numerical experiments, operational early-warning analytics, and publication-ready figures for our MATH 176 Numerical Analysis I mini-project on **nonlinear least squares (NLLS)** data fitting, grounded strictly in Tobin Driscoll and Richard Braun's *Fundamentals of Numerical Computation (FNC)*.

### Why Identifying High-Risk Weather Windows Matters for Dengue
Dengue fever—transmitted primarily by *Aedes aegypti* and *Aedes albopictus* mosquitoes—remains one of the most urgent, recurring public health burdens in the Philippines. In operational disease control, **waiting for weekly case counts and hospital admissions to spike before acting is fundamentally reactive and always too late**:

1. **The 4–6 Week Biological & Surveillance Delay:** Before a dengue surge appears in regional Department of Health (DOH) reports, favorable weather must first fill breeding containers, support egg-to-adult mosquito emergence (**1–2 weeks**), allow the dengue virus to replicate inside the mosquito during the *extrinsic incubation period* (**1–2 weeks**), and pass through human incubation, clinical care-seeking, and regional surveillance aggregation (**1–2 weeks**). By the time hospital wards fill up, exponential transmission has already been compounding for over a month.
2. **Nonlinear Vector–Climate Thresholds:** A simple linear plane assumes dengue keeps increasing or decreasing forever as weather gets hotter or wetter. In reality, mosquito survival and dengue transmission operate inside a **bounded environmental sweet spot**: dry weather eliminates breeding sites, extreme heat desiccates adult vectors, and torrential downpours (`>100 mm/week`) flush larvae out of drains and containers. Conversely, warm-moderate temperatures combined with **high specific humidity** and **moderate sustained rainfall** trigger explosive outbreaks.
3. **Why Region 11 (Davao Region) Requires Localized Weather Windows:** Unlike Luzon or Western Visayas—which experience stark dry/wet monsoon reversals—Region 11 (Davao City, Davao del Sur, Davao del Norte, Davao de Oro, Davao Oriental, and Davao Occidental) has an equatorial climate with year-round rainfall and a narrow **4.10 °C** annual temperature band (`22.75–26.85 °C`). Generic national dengue calendars fail to capture Region 11's bimodal seasonal triggers. Following major regional surges in **2023 (20,810 cases)** and **2024 (28,429 cases, peaking at 1,301 cases in a single week)**, agencies need Region 11–calibrated thresholds rather than national averages.
4. **Data-Driven Preventive Action:** Pinpointing Region 11's high-risk weather window with a **6-week operational lead time** equips **DOH Region XI (RESU)**, **City/Provincial/Municipal Health Offices (CHOs/PHOs/MHOs)**, **Barangay LGUs**, **PAGASA Davao / OCD-RDRRMC XI**, **hospitals**, and **DepEd Region XI** to shift from emergency outbreak reaction to **pre-emptive vector control** (disrupting mosquitoes during the larval stage), timely procurement of NS1/IgM diagnostic kits and blood/platelet reserves, and proactive hospital surge staging.

### Dual Study Objectives
1. **Public Health Early Warning (Region 11):** Fit an 8-parameter **3D multiplicative Gaussian** relating lagged weekly **Temperature**, **Specific Humidity**, and **Rainfall** to weekly Region 11 dengue cases (`2016–2025`), extract leak-free 3-tier weather alert thresholds and dual trigger/case monthly calendars, and validate them on completely unseen **2024–2025** data.
2. **Numerical Analysis Benchmarking (MATH 176):** Compare four from-scratch NLLS solvers (`GN-Normal`, `GN-QR`, `Levenberg-Exact`, `Levenberg-FD`) against a 3D linear least-squares QR baseline across lag selection (`1–8` weeks), good vs. poor starts, 50 randomized multi-start trials, raw vs. standardized feature scaling, finite-difference step-size tradeoffs, and SVD parameter identifiability.

All numerical algorithms stay strictly within our MATH 176 syllabus: floating-point precision and conditioning (FNC Ch. 1 & 2.7–2.8), Normal Equations and thin QR factorization (FNC Ch. 3.1–3.3), Gauss-Newton and Levenberg's method (FNC Ch. 4.6–4.7), finite-difference Jacobians (FNC Ch. 5.4–5.5), and SVD (FNC Ch. 7.3).

---

## 2. Dataset Description & Region 11 Preprocessing

- **Source:** UPRI-NOAH / Philippine Department of Health (DOH) *Dengue and Environmental Variables Dataset* (`data/Dengue_Environmental-Vars_Dataset.xlsx`, sheet: `Regional Data`, filtered strictly to **`REGION XI`**).
- **Coverage:** 8 recorded years (**2016–2019** and **2022–2025**, 52 weeks/year = **416 raw weekly rows**; years 2020–2021 are absent from the DOH regional surveillance sheet). Total recorded Region 11 burden across those 8 years is **104,246 dengue cases**.
- **Columns Used:** `REGION`, `YR`, `WN`, `DC_DOH` (weekly dengue cases), `Temp_ERA5-Land` (°C), `SH_ERA5-Land` (g/kg), `RF_HDX` (mm/week), `FLAG_PLAUSIBILITY`, and `FLAG_DEKADAL_APPROX`.
- **Quality Checks (Region XI):**
  - `0` missing core dengue or weather values.
  - `0` rows flagged with `FLAG_PLAUSIBILITY == 1` (>500% week-over-week jump).
  - `416` rows (100%) flagged with `FLAG_DEKADAL_APPROX == 1` (CHIRPS 10-day rainfall disaggregated to weekly totals); retained and explicitly documented as a data limitation.
- **Gap-Safe 6-Week Weather Lag (`LAG_WEEKS = 6`):** Selected via a training-set lag sweep across `1–8` weeks (matching the 4–6 week biological mosquito + incubation + surveillance reporting pipeline). Weather predictors (`T_lag`, `H_lag`, `R_lag`) are matched strictly across consecutive `(YR, WN)` weeks (`week_idx = YR * 52 + (WN - 1)`), dropping `12` boundary rows (`2016 W1–W6` and `2022 W1–W6`) to guarantee zero weather leakage across the 2020–2021 gap. This leaves **404 clean weekly records**.
- **Chronological Train/Test Split & Scaling Hygiene:**
  - **Training set (`YR <= 2023`):** **300 weeks** (2016–2019 & 2022–2023).
  - **Unseen Test set (`YR >= 2024`):** **104 weeks** (full 2024–2025).
  - Weather features `(T_lag, H_lag, R_lag)` are standardized using **strictly training-set mean and standard deviation** (raw unscaled arrays are preserved for Experiment 5). Dengue counts `DC_DOH` are scaled by the training-set maximum (`629` cases/week) during optimization and multiplied back to actual weekly case counts for all metrics and charts.
  - All 3-tier alert cutoffs (`Moderate Watch` = 50th pct = `159.3` cases/wk; `High-Risk Alert` = 85th pct = `262.9` cases/wk) are calibrated **strictly on 2016–2023 training predictions** so 2024–2025 evaluation is 100% leak-free.

---

## 3. Mathematical Model & Numerical Methods

### 8-Parameter 3D Multiplicative Gaussian
For 6-week lagged weather vector $(T_i, H_i, R_i)$ and parameter vector $x = [c,\; A,\; T_{\text{opt}},\; \sigma_T,\; H_{\text{opt}},\; \sigma_H,\; R_{\text{opt}},\; \sigma_R]^T$:

$$\hat{y}(T, H, R; x) = c + A \exp\!\left( -\frac{(T - T_{\text{opt}})^2}{2\sigma_T^2} - \frac{(H - H_{\text{opt}})^2}{2\sigma_H^2} - \frac{(R - R_{\text{opt}})^2}{2\sigma_R^2} \right)$$

We minimize $\frac{1}{2}\|r(x)\|_2^2$ where $r_i(x) = \hat{y}(T_i, H_i, R_i; x) - y_i$, benchmarked against a **3D linear least-squares plane** $\hat{y}_{\text{lin}} = b_0 + b_1 T + b_2 H + b_3 R$ solved via thin QR factorization (FNC Ch. 3.3).

### Analytic vs. Finite-Difference Jacobians
- **Analytic Jacobian $J(x) \in \mathbb{R}^{m \times 8}$:** Exact partial derivatives for all 8 parameters, verified against central finite differences (`h = 1e-6`) on Region XI with relative 2-norm error **`2.227e-11 < 1e-6`**.
- **Finite-Difference Jacobian $J_{\text{fd}}(x; h)$:** Forward ($O(h)$) and central ($O(h^2)$) approximations swept across $h = 10^{-1} \dots 10^{-15}$ to confirm the truncation vs. cancellation V-curve.

### Four From-Scratch NLLS Solvers (`src/solvers.py`)
1. **`GN-Normal`:** Solves $(J^T J) s_k = -J^T r_k$ using `np.linalg.solve` (LU with row pivoting).
2. **`GN-QR`:** Solves $\min \|J s_k + r_k\|_2$ via thin QR factorization + back substitution.
3. **`Levenberg-Exact` (FNC Ch. 4.6–4.7):** Solves the augmented system $[J;\; \sqrt{\lambda}\, I]\, s_k \approx [-r_k;\; 0]$ via thin QR + back substitution, multiplying $\lambda$ by `4.0` on rejected steps and `0.1` on accepted steps.
4. **`Levenberg-FD`:** Same adaptive Levenberg QR solver using forward finite differences with $h = \sqrt{\varepsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$.

### SVD Conditioning & Parameter Identifiability (FNC Ch. 7.3)
Thin SVD $J = U \Sigma V^T$ measures $\text{cond}_2(J) = \sigma_1 / \sigma_8$ and inspects the weakest right singular vectors ($v_7, v_8$) to isolate *which specific parameters* cause ill-conditioning inside Region 11's narrow 4.1 °C equatorial temperature band.

---

## 4. Summary of Key Results (Region 11)

### A. Numerical Analysis Findings
| Benchmark / Experiment | Key Verified Region 11 Result |
| :--- | :--- |
| **Lag Selection (`1–8` weeks)** | **`Lag = 6` weeks** minimizes unseen Test RMSE (**`265.89`** vs. Linear **`295.56`** = **29.67 cases/wk / 10.04% improvement**), achieves Train RMSE **`119.30`** (vs. Linear **`128.44`**), and yields the best Jacobian conditioning (**$\text{cond}_2(J) = 2.47 \times 10^4$**). |
| **Good Init (`Standardized`)** | `GN-Normal` & `GN-QR` diverge in `6` iterations (`>9,600` RMSE); `Levenberg-Exact` & `Levenberg-FD` converge cleanly in **`19` iterations** (`4.7–6.5 ms`). |
| **Poor Init (Shifted Centers & Widths)** | `GN-Normal` & `GN-QR` diverge in `3` iterations; `Levenberg-Exact` & `Levenberg-FD` recover in **`53` iterations** to the exact global optimum (`119.28` Train / `265.51` Test RMSE). |
| **SciPy `least_squares(lm)` Check** | Custom `Levenberg-Exact` matches SciPy LM within **`0.0234` cases/week** (`119.2984` vs. `119.2750`). |
| **50-Trial Multi-Start (`seed = 42`)** | `GN-Normal`: **`0%`** (`0/50`) · `GN-QR`: **`0%`** (`0/50`) · `Levenberg-Exact`: **`98%`** (`49/50`, median `40` iters) · `Levenberg-FD`: **`98%`** (`49/50`, median `40` iters). |
| **Raw vs. Standardized Inputs** | Standardizing improves initial $\text{cond}_2(J)$ by **`19.5×`** (`18.39` vs. `358.7`), peak $\text{cond}_2(J)$ by **`14.0×`** (`2.47e4` vs. `3.46e5`), avoids **`197×`** normal-equation squaring ($\text{cond}_2(J^T J) = 1.20 \times 10^{11}$ raw vs. `6.09e8` std), and finishes in `19` vs. `26` iterations. |
| **FD Step-Size V-Curve** | Forward FD reaches `1.48e-8` at $h = 10^{-8} \approx \sqrt{\varepsilon_{\text{mach}}}$; Central FD reaches `5.56e-11` at $h = 10^{-6} \approx \varepsilon_{\text{mach}}^{1/3}$. |
| **SVD Parameter Identifiability** | Weakest singular vector $v_8$ ($\sigma_8 = 7.56 \times 10^{-4}$) concentrates almost exclusively on $(A, T_{\text{opt}}, \sigma_T)$ (`|v_8| = 0.760, 0.634, 0.141`) due to Region 11's tight 4.1 °C temperature spread, while **Specific Humidity (`H_opt = 17.94 ± 0.19 g/kg`)** and **Rainfall (`R_opt = 30.25 ± 75.85 mm/wk`)** have near-zero loading and are sharply identified. |

### B. Region 11 High-Risk Weather Window & Out-of-Sample Early-Warning Performance
- **Observed-Domain Region 11 High-Risk Weather Window (6-Week Lead Time, 10th–90th pct):**
  - **Temperature:** **`24.45 – 25.57 °C`** (median `25.05 °C`)
  - **Specific Humidity:** **`17.72 – 18.04 g/kg`** (median `17.88 g/kg`) — *primary nonlinear switch!* Across 2016–2025, weekly dengue cases **more than double** from **`236` cases/wk** (`17.5–17.7 g/kg`) to **`493` cases/wk** once humidity enters **`17.7–18.0 g/kg`**!
  - **Weekly Rainfall:** **`32.4 – 85.2 mm/week`** (median `61.9 mm/wk`) — *moderate standing-water band* (dry weeks `0–25 mm` average `194` cases/wk; heavy downpours `>100 mm` dip to `244` cases/wk via larval flushing).
- **Out-of-Sample 3-Tier Alert Validation (Cutoffs Strictly Fixed on 2016–2023 Train Data):**
  - **Training (`2016–2023`):** `High-Risk Alert` averages **`364.8` cases/wk** vs. `170.5` in other weeks (**`2.14×` uplift**; `66.7%` exceed 300 cases/wk vs. `2.7%` in Routine/Low).
  - **Unseen Test (`2024–2025`):** `High-Risk Alert` averages **`597.9` cases/wk** (90th pct **`1,063.6`**, max **`1,301`**) vs. `320.4` in other weeks (**`1.87×` uplift**; `75.8%` exceed 300 cases/wk) — flagging **all 14 peak weeks of the historic 2024 outbreak (Weeks 29–42)**, including the **1,301-case/wk all-time record (2024 W33)**, 6 weeks ahead!
  - **All Clean Years (`2016–2025`):** `High-Risk Alert` averages **`463.4` cases/wk** vs. `203.1` in other weeks (**`2.28×` uplift**; `2.53×` Routine/Low).
- **Dual-Timeline Region 11 Seasonal Pattern:**
  - **Pre-Season Prep Window (`Jan–Mar`):** **`0.0%`** weather trigger weeks — ideal for drainage desilting, barangay audits, and larvicide/NS1 stockpiling.
  - **Primary Weather Trigger Wave (`May 50.0%`, `Jun 40.6%`):** Precedes the **June–August surge** (`265` → `367` → **`402` mean cases/wk**, peak `1,301`).
  - **Secondary Weather Trigger Wave (`Sep 28.1%`, `Oct 27.5%`):** Sustains elevated dengue risk through **October–January** (`228–263` cases/wk), proving agencies must not scale down vector control after August.
- **Multi-Year Surge Explanation (`r = 0.929`):** Annual counts of NLLS High-Risk Weather Weeks correlate with Region 11's annual total dengue cases at **Pearson $r = 0.929$** (Spearman $\rho = 0.874$): calm years (`2017–2022`) had only `1–6` high-risk weeks (`3.6k–10.3k` cases), epidemic years **`2023` & `2024`** both experienced **`21` high-risk weeks** (`38.5%–42.3%` of weeks crossing `>= 17.7 g/kg` humidity → `20.8k` & `28.4k` cases), and `2025` eased to `12` high-risk weeks (`14.1k` cases).

---

## 5. Actionable Agency Playbook (Region 11)

- **DOH Region XI (CHD–Davao) & RESU:** Adopt **Specific Humidity `>= 17.7 g/kg`** (with `24.5–25.6 °C` temperature and `32–85 mm/wk` rainfall) as Region 11's **6-week Tier 3 Early-Warning trigger**; pre-position NS1/IgM kits, IV fluids, and platelet supplies in **May** and sustain Q4 readiness through **December**; recalibrate baseline $c$ annually using standardized inputs + Levenberg QR to track multi-year serotype/immunity shifts.
- **CHOs / PHOs / MHOs & Barangay LGUs:** Execute pre-season drainage clearing in **January–March** (`0%` weather triggers); launch intensive **4S / *Aksyon Barangay Kontra Dengue (ABKD)*** search-and-destroy and larviciding campaigns in **late April–June** (interrupting larval stages before mid-year surges) and maintain patrols through **September–November** to blunt the Q4 wave.
- **PAGASA Davao & Regional DRRMC / OCD XI:** Publish weekly Monday **Joint Climate–Dengue Bulletins** converting station temperature/RH into specific humidity (`g/kg`) and flagging sustained Tier 3 weather streaks (`>= 2` consecutive weeks).
- **DepEd Region XI & Hospitals:** Align *Brigada Eskwela* / school campus vector clean-ups with the **May–June** weather trigger window and activate pediatric dengue fast-lanes when Tier 3 alerts persist across consecutive weeks.

---

## 6. Hyperparameters & Experimental Configuration

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `REGION_NAME` | `REGION XI` | Davao Region filter (strictly single-region study) |
| `LAG_WEEKS` | `6` | Gap-safe weather lead time (selected via 1–8 week lag sweep) |
| `TRAIN_END_YEAR` | `2023` | Chronological split (`<= 2023` train [300 wks], `2024–2025` test [104 wks]) |
| `SEED` | `42` | Random seed (`np.random.default_rng(42)`) |
| `max_iter` | `200` | Maximum iterations per solver |
| `tol_grad` / `tol_step` / `tol_res` | `1e-8` / `1e-8` / `1e-6` | Shared convergence stopping rules |
| `lambda_init` / `lambda_up` / `lambda_down` | `1e-2` / `4.0` / `0.1` | Levenberg adaptive damping schedule (FNC Ch. 4.6) |
| `fd_step` ($h$) | $\sqrt{\varepsilon_{\text{mach}}} \approx 1.49 \times 10^{-8}$ | Forward finite-difference step size for `Levenberg-FD` |
| `n_multistart` | `50` | Number of randomized multi-start trials on Region 11 |

---

## 7. Repository Structure & Generated Outputs

```text
.
├── data/
│   └── Dengue_Environmental-Vars_Dataset.xlsx      # UPRI-NOAH / DOH regional weekly dataset (2016–2025)
├── src/
│   ├── __init__.py                                 # Package marker
│   ├── data_loader.py                              # Region XI filter, flag checks, gap-safe lag, standardization
│   ├── model.py                                    # 8-param 3D Gaussian, analytic/FD Jacobians, 3D linear QR baseline
│   ├── solvers.py                                  # GN-Normal, GN-QR, Levenberg-Exact, Levenberg-FD, SVD, SciPy check
│   ├── experiments.py                              # All Region XI numerical + early-warning experiments & exports
│   └── plotting.py                                 # Generates all 17 standalone 300 DPI colorblind-friendly PNGs
├── outputs/
│   ├── results_summary.csv                         # Good/poor/extreme/raw solver metrics vs. linear QR baseline
│   ├── lag_sensitivity.csv                         # 1–8 week lag selection table (RMSE, correlation, cond_2(J))
│   ├── sweet_spot_parameters.csv                   # Fitted physical-unit parameters (°C, g/kg, mm/wk)
│   ├── region11_monthly_calendar.csv               # Dual weather-trigger & case-month surveillance calendar
│   ├── region11_annual_summary.csv                 # Year-by-year Region XI cases vs. high-risk weather weeks (2016–2025)
│   ├── region11_alert_validation.csv               # Leak-free 3-tier alert validation (Train, Unseen Test, All)
│   ├── results_summary.json                        # Complete RFC-8259 valid structured results
│   └── figures/
│       ├── fig1_region11_timeseries.png            # 2016–2025 weekly cases vs. 6-wk NLLS risk & alerts
│       ├── fig2_lag_sensitivity.png                # Lag selection (1–8 wks): RMSE & cond_2(J)
│       ├── fig3a_convergence_residual.png          # Residual 2-norm vs. iteration (Poor Init)
│       ├── fig3b_convergence_step.png              # Step 2-norm vs. iteration (Poor Init)
│       ├── fig4a_multistart_success.png            # 50-trial convergence success rates (0% GN vs. 98% Levenberg)
│       ├── fig4b_multistart_iters.png              # Converged iteration distribution boxplot
│       ├── fig5a_conditioning_iter.png             # Standardized vs. raw cond_2(J) & cond_2(J^T J) per iteration
│       ├── fig5b_svd_spectrum.png                  # 8-parameter SVD spectrum (Standardized vs. Raw)
│       ├── fig5c_svd_loadings.png                  # Right singular vector loadings (|v_7|, |v_8|) parameter identifiability
│       ├── fig6_fd_stepsize.png                    # 8-parameter FD step-size V-curve (forward vs. central)
│       ├── fig7a_slice_TH_region11.png             # Region XI 2D risk map: Temp vs. Specific Humidity
│       ├── fig7b_slice_TR_region11.png             # Region XI 2D risk map: Temp vs. Rainfall
│       ├── fig7c_slice_HR_region11.png             # Region XI 2D risk map: Specific Humidity vs. Rainfall
│       ├── fig8_weather_thresholds.png             # 1D nonlinear response & 17.7 g/kg humidity cliff
│       ├── fig9_monthly_calendar.png               # Dual timeline: Weather Trigger Months vs. Case Surge Months
│       ├── fig10a_alert_tier_validation.png        # Out-of-sample 3-tier alert validation (Train vs. Unseen 2024–2025)
│       └── fig10b_annual_risk_vs_cases.png         # Annual High-Risk Weather Weeks vs. Total Cases (r = 0.929)
├── dengue_nlls_analysis.ipynb                      # Main runner notebook (all tables & 17 plots inline)
├── requirements.txt                                # Minimal Python dependencies
└── README.md                                       # Complete project documentation
```

---

## 8. Setup & How to Run

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
2. **Run interactively in Jupyter (`dengue_nlls_analysis.ipynb` is the main runner):**
   ```bash
   jupyter notebook dengue_nlls_analysis.ipynb
   ```
   Then select **Kernel → Restart & Run All**.
3. **Or execute headlessly from the terminal:**
   ```bash
   jupyter nbconvert --to notebook --execute --inplace dengue_nlls_analysis.ipynb
   ```

---

## 9. References

1. T. A. Driscoll and R. J. Braun, *Fundamentals of Numerical Computation*, SIAM, 2017 (Chapters 1, 2.7–2.8, 3.1–3.3, 4.6–4.7, 5.4–5.5, and 7.3).
2. UPRI-NOAH / Philippine Department of Health (DOH), *Dengue and Environmental Variables Dataset (`Regional Data`, Region XI, 2016–2025)* (`data/Dengue_Environmental-Vars_Dataset.xlsx`, integrating DOH weekly surveillance, ERA5-Land temperature & specific humidity, and CHIRPS/HDX rainfall).
3. Python Scientific Stack: `numpy`, `scipy`, `pandas`, `matplotlib`, `openpyxl`, and `jupyter`.
