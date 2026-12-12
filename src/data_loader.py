"""Weekly regional dengue & weather loader with gap-safe lagging and scaling."""

from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLS = [
    "REGION",
    "YR",
    "WN",
    "DC_DOH",
    "RF_HDX",
    "Temp_ERA5-Land",
    "SH_ERA5-Land",
    "FLAG_DEKADAL_APPROX",
    "FLAG_PLAUSIBILITY",
]


def standardize_features(X_train, X_test):
    """Standardize (T, H, R) columns using training-set mean and standard deviation."""
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


def params_to_physical(x_std, mean_X, std_X, y_scale=1.0):
    """Convert fitted standardized 8-parameter vector back to physical units (°C, g/kg, mm).

    Standardized parameter layout:
        x_std = [c, A, T_opt, sigma_T, H_opt, sigma_H, R_opt, sigma_R]
    """
    c_phys = float(x_std[0] * y_scale)
    A_phys = float(x_std[1] * y_scale)
    T_opt = float(x_std[2] * std_X[0] + mean_X[0])
    sigma_T = float(abs(x_std[3]) * std_X[0])
    H_opt = float(x_std[4] * std_X[1] + mean_X[1])
    sigma_H = float(abs(x_std[5]) * std_X[1])
    R_opt = float(x_std[6] * std_X[2] + mean_X[2])
    sigma_R = float(abs(x_std[7]) * std_X[2])
    return np.array(
        [c_phys, A_phys, T_opt, sigma_T, H_opt, sigma_H, R_opt, sigma_R],
        dtype=float,
    )


def load_weather_dengue_data(
    excel_path,
    sheet_name="Regional Data",
    region_name="REGION XI",
    lag_weeks=3,
    train_end_year=2023,
):
    """Load UPRI-NOAH regional weekly dengue + weather data with gap-safe lags.

    Parameters
    ----------
    excel_path : str or Path
        Path to ``data/Dengue_Environmental-Vars_Dataset.xlsx``.
    sheet_name : str, default="Regional Data"
        Excel sheet name to load.
    region_name : str, default="REGION XI"
        Target single region (matched case-insensitively to exact CSV spelling).
    lag_weeks : int, default=3
        Number of consecutive weeks to lag Temperature, Specific Humidity, and Rainfall.
    train_end_year : int, default=2023
        Last calendar year included in the chronological training split.

    Returns
    -------
    dict
        Contains ``pooled`` and ``region`` dataset dictionaries (each with train/test
        standardized and raw feature matrices, scaled and unscaled targets, and scaling
        constants), plus ``summary_table`` and ``flag_summary`` DataFrames.
    """
    excel_path = Path(excel_path)
    df_raw = pd.read_excel(excel_path, sheet_name=sheet_name)
    df_raw.columns = [str(c).strip().replace("\n", " ") for c in df_raw.columns]

    missing_cols = [c for c in REQUIRED_COLS if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in '{sheet_name}': {missing_cols}")

    df = df_raw[REQUIRED_COLS].copy()
    df["REGION"] = df["REGION"].astype(str).str.strip()
    n_raw = len(df)

    # Match region_name safely (handles e.g. 'Region XI' -> 'REGION XI')
    unique_regions = sorted(df["REGION"].unique().tolist())
    region_lookup = {r.upper(): r for r in unique_regions}
    if region_name.upper() not in region_lookup:
        raise ValueError(
            f"Region '{region_name}' not found. Available regions: {unique_regions}"
        )
    exact_region = region_lookup[region_name.upper()]

    # Inspect raw units and convert defensively if needed
    temp_unit_note = "°C (raw)"
    if float(df["Temp_ERA5-Land"].median()) > 100.0:
        df["Temp_ERA5-Land"] = df["Temp_ERA5-Land"] - 273.15
        temp_unit_note = "°C (converted from K)"

    sh_unit_note = "g/kg (raw)"
    if float(df["SH_ERA5-Land"].max()) < 0.1:
        df["SH_ERA5-Land"] = df["SH_ERA5-Land"] * 1000.0
        sh_unit_note = "g/kg (converted from kg/kg)"

    rf_unit_note = "mm/week (raw)"

    # Inspect flag counts before filtering
    n_plaus_flagged = int((df["FLAG_PLAUSIBILITY"] == 1).sum())
    n_dekadal_flagged = int((df["FLAG_DEKADAL_APPROX"] == 1).sum())
    n_missing_core = int(
        df[["DC_DOH", "Temp_ERA5-Land", "SH_ERA5-Land", "RF_HDX"]].isna().any(axis=1).sum()
    )

    # Drop rows with missing core measurements
    df = df.dropna(subset=["DC_DOH", "Temp_ERA5-Land", "SH_ERA5-Land", "RF_HDX"]).copy()

    # Create gap-safe lagged weather features strictly across consecutive (YR, WN) weeks
    # Every year in Regional Data has ISO weeks 1..52, so week_idx = YR * 52 + (WN - 1)
    df["YR"] = df["YR"].astype(int)
    df["WN"] = df["WN"].astype(int)
    df["week_idx"] = df["YR"] * 52 + (df["WN"] - 1)

    weather_lookup = df[["REGION", "week_idx", "Temp_ERA5-Land", "SH_ERA5-Land", "RF_HDX"]].copy()
    weather_lookup["target_week_idx"] = weather_lookup["week_idx"] + int(lag_weeks)
    weather_lookup = weather_lookup.rename(
        columns={
            "Temp_ERA5-Land": "T_lag",
            "SH_ERA5-Land": "H_lag",
            "RF_HDX": "R_lag",
        }
    )[["REGION", "target_week_idx", "T_lag", "H_lag", "R_lag"]]

    df = df.merge(
        weather_lookup,
        left_on=["REGION", "week_idx"],
        right_on=["REGION", "target_week_idx"],
        how="left",
    ).drop(columns=["target_week_idx"])

    # Drop rows flagged as implausible in FLAG_PLAUSIBILITY and rows without a valid lagged week
    # Keep FLAG_DEKADAL_APPROX == 1 rows because 100% of Regional Data RF_HDX is dekadal-disaggregated
    n_before_plaus = len(df)
    df = df[df["FLAG_PLAUSIBILITY"] == 0].copy()
    n_dropped_plaus = n_before_plaus - len(df)

    n_before_lag_drop = len(df)
    df = df.dropna(subset=["T_lag", "H_lag", "R_lag"]).copy()
    n_dropped_lag = n_before_lag_drop - len(df)

    df = df.sort_values(["REGION", "YR", "WN"]).reset_index(drop=True)
    month_abbr = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df["Month_Num"] = np.clip(((df["WN"] - 1) * 12) // 52 + 1, 1, 12)
    df["Month"] = df["Month_Num"].map(lambda m: month_abbr[m - 1])

    # Determine chronological train / test split
    years_present = sorted(df["YR"].unique().tolist())
    if max(years_present) <= train_end_year:
        train_end_year = years_present[-2]

    # --- Dataset 1: Pooled All Regions (normalized by each region's training-set mean) ---
    pooled_train_mask = df["YR"] <= train_end_year
    pooled_test_mask = df["YR"] > train_end_year

    reg_train_means = (
        df.loc[pooled_train_mask].groupby("REGION")["DC_DOH"].mean()
    )
    df["DC_rel"] = df["DC_DOH"] / df["REGION"].map(reg_train_means)

    X_pool_train_raw = df.loc[pooled_train_mask, ["T_lag", "H_lag", "R_lag"]].to_numpy(dtype=float)
    X_pool_test_raw = df.loc[pooled_test_mask, ["T_lag", "H_lag", "R_lag"]].to_numpy(dtype=float)
    y_pool_train = df.loc[pooled_train_mask, "DC_rel"].to_numpy(dtype=float)
    y_pool_test = df.loc[pooled_test_mask, "DC_rel"].to_numpy(dtype=float)

    X_pool_train_std, X_pool_test_std, pool_mean_X, pool_std_X = standardize_features(
        X_pool_train_raw, X_pool_test_raw
    )

    # --- Dataset 2: Single Region (REGION XI, scaled by training-set max during optimization) ---
    df_reg = df[df["REGION"] == exact_region].copy().reset_index(drop=True)
    reg_train_mask = df_reg["YR"] <= train_end_year
    reg_test_mask = df_reg["YR"] > train_end_year

    X_reg_train_raw = df_reg.loc[reg_train_mask, ["T_lag", "H_lag", "R_lag"]].to_numpy(dtype=float)
    X_reg_test_raw = df_reg.loc[reg_test_mask, ["T_lag", "H_lag", "R_lag"]].to_numpy(dtype=float)
    y_reg_train_raw = df_reg.loc[reg_train_mask, "DC_DOH"].to_numpy(dtype=float)
    y_reg_test_raw = df_reg.loc[reg_test_mask, "DC_DOH"].to_numpy(dtype=float)

    reg_y_scale = float(np.max(y_reg_train_raw))
    y_reg_train_scaled = y_reg_train_raw / reg_y_scale
    y_reg_test_scaled = y_reg_test_raw / reg_y_scale

    X_reg_train_std, X_reg_test_std, reg_mean_X, reg_std_X = standardize_features(
        X_reg_train_raw, X_reg_test_raw
    )

    # Flag & cleaning summary table
    flag_summary = pd.DataFrame([
        {
            "Check / Flag": "Raw rows in Regional Data",
            "Count": n_raw,
            "Action Taken": "Loaded (17 regions, 2016–2019 & 2022–2025)",
        },
        {
            "Check / Flag": "Missing core values (DC_DOH / Weather)",
            "Count": n_missing_core,
            "Action Taken": "Dropped (0 missing)",
        },
        {
            "Check / Flag": "FLAG_PLAUSIBILITY == 1 (>500% week jump)",
            "Count": n_plaus_flagged,
            "Action Taken": f"Dropped {n_dropped_plaus} implausible rows",
        },
        {
            "Check / Flag": "FLAG_DEKADAL_APPROX == 1 (10-day rainfall)",
            "Count": n_dekadal_flagged,
            "Action Taken": "Retained (100% of rows; documented as dekadal disaggregation)",
        },
        {
            "Check / Flag": f"Missing {lag_weeks}-week lag (2016 & 2022 W1–W{lag_weeks})",
            "Count": n_dropped_lag,
            "Action Taken": "Dropped to prevent leakage across the 2020–2021 gap",
        },
        {
            "Check / Flag": "Final clean rows retained (All Regions)",
            "Count": int(len(df)),
            "Action Taken": f"Train ({int(pooled_train_mask.sum())}, <= {train_end_year}) / Test ({int(pooled_test_mask.sum())}, >= {train_end_year + 1})",
        },
    ])

    # Concise dataset summary table
    years_str = f"{min(years_present)}–{max(years_present)} (2020–2021 skipped)"
    summary_table = pd.DataFrame([
        {
            "Dataset": "Pooled All Regions (17 regions)",
            "Clean Rows": int(len(df)),
            "Train / Test": f"{int(pooled_train_mask.sum())} / {int(pooled_test_mask.sum())}",
            "Years": years_str,
            "T_lag (°C)": f"{df['T_lag'].min():.2f} – {df['T_lag'].max():.2f}",
            "H_lag (g/kg)": f"{df['H_lag'].min():.2f} – {df['H_lag'].max():.2f}",
            "R_lag (mm/wk)": f"{df['R_lag'].min():.2f} – {df['R_lag'].max():.2f}",
            "Target Unit": "Relative index (1.0 = regional train mean)",
        },
        {
            "Dataset": f"{exact_region} (single region)",
            "Clean Rows": int(len(df_reg)),
            "Train / Test": f"{int(reg_train_mask.sum())} / {int(reg_test_mask.sum())}",
            "Years": years_str,
            "T_lag (°C)": f"{df_reg['T_lag'].min():.2f} – {df_reg['T_lag'].max():.2f}",
            "H_lag (g/kg)": f"{df_reg['H_lag'].min():.2f} – {df_reg['H_lag'].max():.2f}",
            "R_lag (mm/wk)": f"{df_reg['R_lag'].min():.2f} – {df_reg['R_lag'].max():.2f}",
            "Target Unit": f"Weekly cases (scaled by max = {reg_y_scale:.0f})",
        },
    ])

    return {
        "region_name": exact_region,
        "lag_weeks": int(lag_weeks),
        "train_end_year": int(train_end_year),
        "years": years_present,
        "unit_notes": {
            "Temp_ERA5-Land": temp_unit_note,
            "SH_ERA5-Land": sh_unit_note,
            "RF_HDX": rf_unit_note,
        },
        "pooled": {
            "name": "Pooled All Regions",
            "X_train_std": X_pool_train_std,
            "X_test_std": X_pool_test_std,
            "X_train_raw": X_pool_train_raw,
            "X_test_raw": X_pool_test_raw,
            "y_train_opt": y_pool_train,
            "y_test_opt": y_pool_test,
            "y_train_report": y_pool_train,
            "y_test_report": y_pool_test,
            "y_scale": 1.0,
            "y_unit": "relative index",
            "mean_X": pool_mean_X,
            "std_X": pool_std_X,
        },
        "region": {
            "name": exact_region,
            "X_train_std": X_reg_train_std,
            "X_test_std": X_reg_test_std,
            "X_train_raw": X_reg_train_raw,
            "X_test_raw": X_reg_test_raw,
            "y_train_opt": y_reg_train_scaled,
            "y_test_opt": y_reg_test_scaled,
            "y_train_report": y_reg_train_raw,
            "y_test_report": y_reg_test_raw,
            "y_scale": reg_y_scale,
            "y_unit": "weekly cases",
            "mean_X": reg_mean_X,
            "std_X": reg_std_X,
        },
        "summary_table": summary_table,
        "flag_summary": flag_summary,
        "df_clean": df,
    }
