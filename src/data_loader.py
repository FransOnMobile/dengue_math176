"""Data loading, chronological indexing, scaling, and summary helpers."""

from pathlib import Path
import numpy as np
import pandas as pd

MONTH_TO_NUM = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


def load_dengue_data(csv_path, region_name="Region XI"):
    """Load DOH dengue CSV and build scaled Nationwide and single-region series.

    Parameters
    ----------
    csv_path : str or Path
        Path to ``data/dengue.csv``.
    region_name : str, default="Region XI"
        Exact region name in the ``Region`` column.

    Returns
    -------
    dict
        Dictionary containing time index ``t``, calendar dates, raw and scaled
        case arrays for Nationwide and the selected region, scale factors, and
        a pandas ``summary_table``.
    """
    csv_path = Path(csv_path)
    df_raw = pd.read_csv(csv_path)

    df = df_raw.copy()
    df["Month_Num"] = df["Month"].map(MONTH_TO_NUM)
    if df["Month_Num"].isna().any():
        raise ValueError("Unrecognized month name in CSV.")

    start_year = int(df["Year"].min())
    df["t"] = (df["Year"] - start_year) * 12 + (df["Month_Num"] - 1)

    available_regions = sorted(df["Region"].unique().tolist())
    if region_name not in available_regions:
        raise ValueError(
            f"Region '{region_name}' not found. Available regions: {available_regions}"
        )

    nat_series = df.groupby("t", as_index=True)["Dengue_Cases"].sum().sort_index()
    reg_series = (
        df[df["Region"] == region_name]
        .set_index("t")["Dengue_Cases"]
        .sort_index()
    )

    t = np.arange(len(nat_series), dtype=float)
    dates = pd.date_range(f"{start_year}-01-01", periods=len(t), freq="MS")

    y_nat_raw = nat_series.to_numpy(dtype=float)
    y_reg_raw = reg_series.to_numpy(dtype=float)

    scale_nat = float(np.max(y_nat_raw))
    scale_reg = float(np.max(y_reg_raw))

    y_nat_scaled = y_nat_raw / scale_nat
    y_reg_scaled = y_reg_raw / scale_reg

    date_range = f"{dates[0].strftime('%Y-%m')} to {dates[-1].strftime('%Y-%m')}"
    summary_table = pd.DataFrame([
        {
            "Dataset": "Raw CSV (all 17 regions)",
            "Rows": int(len(df_raw)),
            "Missing Values": int(df_raw.isna().sum().sum()),
            "Date Range": date_range,
            "Min Cases": int(df_raw["Dengue_Cases"].min()),
            "Max Cases": int(df_raw["Dengue_Cases"].max()),
        },
        {
            "Dataset": "Nationwide (monthly total)",
            "Rows": int(len(y_nat_raw)),
            "Missing Values": int(np.isnan(y_nat_raw).sum()),
            "Date Range": date_range,
            "Min Cases": int(y_nat_raw.min()),
            "Max Cases": int(y_nat_raw.max()),
        },
        {
            "Dataset": f"{region_name} (monthly)",
            "Rows": int(len(y_reg_raw)),
            "Missing Values": int(np.isnan(y_reg_raw).sum()),
            "Date Range": date_range,
            "Min Cases": int(y_reg_raw.min()),
            "Max Cases": int(y_reg_raw.max()),
        },
    ])

    return {
        "t": t,
        "dates": dates,
        "region_name": region_name,
        "nationwide": {
            "name": "Nationwide",
            "t": t,
            "y_raw": y_nat_raw,
            "y_scaled": y_nat_scaled,
            "scale": scale_nat,
        },
        "region": {
            "name": region_name,
            "t": t,
            "y_raw": y_reg_raw,
            "y_scaled": y_reg_scaled,
            "scale": scale_reg,
        },
        "summary_table": summary_table,
    }
