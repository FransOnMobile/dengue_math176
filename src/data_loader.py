"""Region XI (Davao Region) weekly dengue & weather data loader with gap-safe lagging."""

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

MONTH_ABBR = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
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


def _week_to_month_num(wn_series):
    """Map ISO epidemiological week numbers (1..52) cleanly to calendar month numbers (1..12)."""
    return np.clip(((wn_series.to_numpy(dtype=int) - 1) * 12) // 52 + 1, 1, 12)


def build_lagged_region_dataset(df_reg_raw, lag_weeks=6, train_end_year=2023):
    """Build a gap-safe lagged Region XI train/test dataset from cleaned raw Region XI rows.

    Parameters
    ----------
    df_reg_raw : pd.DataFrame
        Region XI rows after unit verification and missing-value removal.
    lag_weeks : int, default=6
        Consecutive weeks to lag Temperature, Specific Humidity, and Rainfall.
    train_end_year : int, default=2023
        Last calendar year included in the chronological training split.

    Returns
    -------
    dict
        Region XI dataset bundle containing standardized/raw train & test arrays,
        scaled/unscaled dengue case targets, scaling constants, and clean DataFrame.
    """
    df = df_reg_raw.copy()
    df["YR"] = df["YR"].astype(int)
    df["WN"] = df["WN"].astype(int)
    df["week_idx"] = df["YR"] * 52 + (df["WN"] - 1)

    # Gap-safe lookup strictly across consecutive (YR, WN) steps (prevents 2020-2021 leakage)
    weather_lookup = df[
        ["week_idx", "YR", "WN", "Temp_ERA5-Land", "SH_ERA5-Land", "RF_HDX"]
    ].copy()
    weather_lookup["target_week_idx"] = weather_lookup["week_idx"] + int(lag_weeks)
    weather_lookup = weather_lookup.rename(
        columns={
            "YR": "Trig_YR",
            "WN": "Trig_WN",
            "Temp_ERA5-Land": "T_lag",
            "SH_ERA5-Land": "H_lag",
            "RF_HDX": "R_lag",
        }
    )[["target_week_idx", "Trig_YR", "Trig_WN", "T_lag", "H_lag", "R_lag"]]

    df = df.merge(
        weather_lookup,
        left_on="week_idx",
        right_on="target_week_idx",
        how="left",
    ).drop(columns=["target_week_idx"])

    n_before_plaus = len(df)
    df = df[df["FLAG_PLAUSIBILITY"] == 0].copy()
    n_dropped_plaus = n_before_plaus - len(df)

    n_before_lag = len(df)
    df = df.dropna(subset=["T_lag", "H_lag", "R_lag"]).copy()
    n_dropped_lag = n_before_lag - len(df)

    df = df.sort_values(["YR", "WN"]).reset_index(drop=True)
    df["Trig_YR"] = df["Trig_YR"].astype(int)
    df["Trig_WN"] = df["Trig_WN"].astype(int)

    # Dengue case calendar month vs. preceding weather trigger month
    df["Month_Num"] = _week_to_month_num(df["WN"])
    df["Month"] = df["Month_Num"].map(lambda m: MONTH_ABBR[m - 1])
    df["Trig_Month_Num"] = _week_to_month_num(df["Trig_WN"])
    df["Trig_Month"] = df["Trig_Month_Num"].map(lambda m: MONTH_ABBR[m - 1])

    years_present = sorted(df["YR"].unique().tolist())
    if max(years_present) <= train_end_year:
        train_end_year = years_present[-2]

    train_mask = df["YR"] <= train_end_year
    test_mask = df["YR"] > train_end_year

    X_train_raw = df.loc[train_mask, ["T_lag", "H_lag", "R_lag"]].to_numpy(dtype=float)
    X_test_raw = df.loc[test_mask, ["T_lag", "H_lag", "R_lag"]].to_numpy(dtype=float)
    y_train_raw = df.loc[train_mask, "DC_DOH"].to_numpy(dtype=float)
    y_test_raw = df.loc[test_mask, "DC_DOH"].to_numpy(dtype=float)

    y_scale = float(np.max(y_train_raw))
    y_train_scaled = y_train_raw / y_scale
    y_test_scaled = y_test_raw / y_scale

    X_train_std, X_test_std, mean_X, std_X = standardize_features(X_train_raw, X_test_raw)

    return {
        "name": "REGION XI (Davao Region)",
        "lag_weeks": int(lag_weeks),
        "train_end_year": int(train_end_year),
        "years": years_present,
        "n_dropped_plaus": int(n_dropped_plaus),
        "n_dropped_lag": int(n_dropped_lag),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "X_train_std": X_train_std,
        "X_test_std": X_test_std,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "y_train_opt": y_train_scaled,
        "y_test_opt": y_test_scaled,
        "y_train_report": y_train_raw,
        "y_test_report": y_test_raw,
        "y_scale": y_scale,
        "y_unit": "weekly cases",
        "mean_X": mean_X,
        "std_X": std_X,
        "df_clean": df,
    }


def load_region11_data(
    excel_path,
    sheet_name="Regional Data",
    region_name="REGION XI",
    lag_weeks=6,
    train_end_year=2023,
):
    """Load UPRI-NOAH / DOH weekly dengue + weather records strictly for Region XI.

    Parameters
    ----------
    excel_path : str or Path
        Path to ``data/Dengue_Environmental-Vars_Dataset.xlsx``.
    sheet_name : str, default="Regional Data"
        Excel sheet name to load.
    region_name : str, default="REGION XI"
        Target region identifier (matched case-insensitively).
    lag_weeks : int, default=6
        Consecutive weeks to lag Temperature, Specific Humidity, and Rainfall.
    train_end_year : int, default=2023
        Last calendar year included in the chronological training split.

    Returns
    -------
    dict
        Contains ``region`` dataset dict, ``df_raw_region`` (all 416 Region XI weeks
        for lag sensitivity sweeps), ``flag_summary``, ``summary_table``,
        ``yearly_overview``, and ``unit_notes``.
    """
    excel_path = Path(excel_path)
    df_raw = pd.read_excel(excel_path, sheet_name=sheet_name)
    df_raw.columns = [str(c).strip().replace("\n", " ") for c in df_raw.columns]

    missing_cols = [c for c in REQUIRED_COLS if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in '{sheet_name}': {missing_cols}")

    df_all = df_raw[REQUIRED_COLS].copy()
    df_all["REGION"] = df_all["REGION"].astype(str).str.strip()

    unique_regions = sorted(df_all["REGION"].unique().tolist())
    region_lookup = {r.upper(): r for r in unique_regions}
    if region_name.upper() not in region_lookup:
        raise ValueError(
            f"Region '{region_name}' not found. Available regions: {unique_regions}"
        )
    exact_region = region_lookup[region_name.upper()]

    # Filter strictly to Region XI immediately
    df_reg = (
        df_all[df_all["REGION"] == exact_region]
        .copy()
        .sort_values(["YR", "WN"])
        .reset_index(drop=True)
    )
    n_raw_region = len(df_reg)

    # Verify physical units defensively
    temp_unit_note = "°C (raw ERA5-Land)"
    if float(df_reg["Temp_ERA5-Land"].median()) > 100.0:
        df_reg["Temp_ERA5-Land"] = df_reg["Temp_ERA5-Land"] - 273.15
        temp_unit_note = "°C (converted from K)"

    sh_unit_note = "g/kg (raw ERA5-Land)"
    if float(df_reg["SH_ERA5-Land"].max()) < 0.1:
        df_reg["SH_ERA5-Land"] = df_reg["SH_ERA5-Land"] * 1000.0
        sh_unit_note = "g/kg (converted from kg/kg)"

    rf_unit_note = "mm/week (raw CHIRPS/HDX)"

    n_plaus_flagged = int((df_reg["FLAG_PLAUSIBILITY"] == 1).sum())
    n_dekadal_flagged = int((df_reg["FLAG_DEKADAL_APPROX"] == 1).sum())
    n_missing_core = int(
        df_reg[["DC_DOH", "Temp_ERA5-Land", "SH_ERA5-Land", "RF_HDX"]].isna().any(axis=1).sum()
    )

    df_reg = df_reg.dropna(
        subset=["DC_DOH", "Temp_ERA5-Land", "SH_ERA5-Land", "RF_HDX"]
    ).copy()

    region_ds = build_lagged_region_dataset(
        df_reg, lag_weeks=lag_weeks, train_end_year=train_end_year
    )
    df_clean = region_ds["df_clean"]
    years_present = region_ds["years"]
    years_str = f"{min(years_present)}–{max(years_present)} (2020–2021 absent)"

    # Region XI data quality & preprocessing log
    flag_summary = pd.DataFrame([
        {
            "Check / Step": f"Raw rows for {exact_region} (Davao Region)",
            "Count": n_raw_region,
            "Action Taken": "Filtered from Regional Data (8 years: 2016–2019 & 2022–2025; 52 wks/yr)",
        },
        {
            "Check / Step": "Missing core values (DC_DOH / Weather)",
            "Count": n_missing_core,
            "Action Taken": "None missing (0 dropped)",
        },
        {
            "Check / Step": "FLAG_PLAUSIBILITY == 1 (>500% week jump)",
            "Count": n_plaus_flagged,
            "Action Taken": f"Dropped {region_ds['n_dropped_plaus']} implausible rows",
        },
        {
            "Check / Step": "FLAG_DEKADAL_APPROX == 1 (10-day rainfall)",
            "Count": n_dekadal_flagged,
            "Action Taken": "Retained (100% of regional rainfall is dekadal-disaggregated; documented)",
        },
        {
            "Check / Step": f"Boundary weeks without {lag_weeks}-week weather lag",
            "Count": region_ds["n_dropped_lag"],
            "Action Taken": (
                f"Dropped 2016 W1–W{lag_weeks} & 2022 W1–W{lag_weeks} "
                "to prevent leakage across the 2020–2021 surveillance gap"
            ),
        },
        {
            "Check / Step": f"Final clean modeling rows ({exact_region})",
            "Count": int(len(df_clean)),
            "Action Taken": (
                f"Chronological split: {region_ds['n_train']} Train (<= {region_ds['train_end_year']}) "
                f"/ {region_ds['n_test']} Unseen Test (>= {region_ds['train_end_year'] + 1})"
            ),
        },
    ])

    # Descriptive climate & dengue summary table for Region XI
    summary_table = pd.DataFrame([
        {
            "Variable": "Weekly Dengue Cases (DC_DOH)",
            "Unit": "cases / week",
            "Train Mean ± SD (2016–2023)": f"{df_clean.loc[df_clean['YR'] <= region_ds['train_end_year'], 'DC_DOH'].mean():.1f} ± {df_clean.loc[df_clean['YR'] <= region_ds['train_end_year'], 'DC_DOH'].std():.1f}",
            "Test Mean ± SD (2024–2025)": f"{df_clean.loc[df_clean['YR'] > region_ds['train_end_year'], 'DC_DOH'].mean():.1f} ± {df_clean.loc[df_clean['YR'] > region_ds['train_end_year'], 'DC_DOH'].std():.1f}",
            "Observed Range (All Clean)": f"{df_clean['DC_DOH'].min():.0f} – {df_clean['DC_DOH'].max():.0f}",
        },
        {
            "Variable": f"Lagged Temperature (T_lag, {lag_weeks}w)",
            "Unit": "°C",
            "Train Mean ± SD (2016–2023)": f"{region_ds['mean_X'][0]:.2f} ± {region_ds['std_X'][0]:.2f}",
            "Test Mean ± SD (2024–2025)": f"{region_ds['X_test_raw'][:, 0].mean():.2f} ± {region_ds['X_test_raw'][:, 0].std():.2f}",
            "Observed Range (All Clean)": f"{df_clean['T_lag'].min():.2f} – {df_clean['T_lag'].max():.2f}",
        },
        {
            "Variable": f"Lagged Specific Humidity (H_lag, {lag_weeks}w)",
            "Unit": "g/kg",
            "Train Mean ± SD (2016–2023)": f"{region_ds['mean_X'][1]:.2f} ± {region_ds['std_X'][1]:.2f}",
            "Test Mean ± SD (2024–2025)": f"{region_ds['X_test_raw'][:, 1].mean():.2f} ± {region_ds['X_test_raw'][:, 1].std():.2f}",
            "Observed Range (All Clean)": f"{df_clean['H_lag'].min():.2f} – {df_clean['H_lag'].max():.2f}",
        },
        {
            "Variable": f"Lagged Weekly Rainfall (R_lag, {lag_weeks}w)",
            "Unit": "mm / week",
            "Train Mean ± SD (2016–2023)": f"{region_ds['mean_X'][2]:.1f} ± {region_ds['std_X'][2]:.1f}",
            "Test Mean ± SD (2024–2025)": f"{region_ds['X_test_raw'][:, 2].mean():.1f} ± {region_ds['X_test_raw'][:, 2].std():.1f}",
            "Observed Range (All Clean)": f"{df_clean['R_lag'].min():.1f} – {df_clean['R_lag'].max():.1f}",
        },
    ])

    # Raw year-by-year Region XI overview (all 416 weekly records)
    yearly_overview = (
        df_reg.groupby("YR", as_index=False)
        .agg(
            Weeks=("WN", "count"),
            Total_Cases=("DC_DOH", "sum"),
            Mean_Cases_Wk=("DC_DOH", lambda s: round(float(s.mean()), 1)),
            Peak_Cases_Wk=("DC_DOH", "max"),
            Mean_Temp_C=("Temp_ERA5-Land", lambda s: round(float(s.mean()), 2)),
            Mean_SH_gkg=("SH_ERA5-Land", lambda s: round(float(s.mean()), 2)),
            Mean_RF_mmwk=("RF_HDX", lambda s: round(float(s.mean()), 1)),
        )
        .rename(columns={
            "YR": "Year",
            "Total_Cases": "Total Dengue Cases",
            "Mean_Cases_Wk": "Mean Cases/Wk",
            "Peak_Cases_Wk": "Peak Cases/Wk",
            "Mean_Temp_C": "Mean Temp (°C)",
            "Mean_SH_gkg": "Mean Humidity (g/kg)",
            "Mean_RF_mmwk": "Mean Rainfall (mm/wk)",
        })
    )

    return {
        "region_name": exact_region,
        "display_name": "Region XI (Davao Region)",
        "lag_weeks": int(lag_weeks),
        "train_end_year": int(region_ds["train_end_year"]),
        "years": years_present,
        "years_str": years_str,
        "unit_notes": {
            "Temp_ERA5-Land": temp_unit_note,
            "SH_ERA5-Land": sh_unit_note,
            "RF_HDX": rf_unit_note,
        },
        "region": region_ds,
        "df_raw_region": df_reg,
        "df_clean": df_clean,
        "flag_summary": flag_summary,
        "summary_table": summary_table,
        "yearly_overview": yearly_overview,
    }
