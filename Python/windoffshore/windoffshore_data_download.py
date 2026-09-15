import os
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd
from entsoe import EntsoePandasClient


# ============================================================
# 1. SETTINGS
# ============================================================

COUNTRY_CODE = "NL"
PSR_TYPE = "B18"  # Wind Offshore
YEAR = 2025
TIMEZONE = "Europe/Amsterdam"

# This script is located at:
# energy_thesis/Python/windoffshore/windoffshore_data_download.py
#
# parents[2] therefore points to the energy_thesis project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "Data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "Data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "Figures"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = RAW_DIR / f"entsoe_nl_offshore_wind_{YEAR}_raw.parquet"
PROCESSED_FILE = (
    PROCESSED_DIR / f"nl_offshore_wind_{YEAR}_processed.parquet"
)
FIGURE_FILE = FIGURES_DIR / f"nl_offshore_wind_daily_{YEAR}.png"


# ============================================================
# 2. CHECK THE API KEY
# ============================================================

API_KEY = os.getenv("ENTSOE_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "The ENTSOE_API_KEY environment variable has not been set.\n"
        "First run the following command in the terminal:\n"
        'export ENTSOE_API_KEY="your_api_key"'
    )


# ============================================================
# 3. DOWNLOAD ENTSO-E DATA
# ============================================================

client = EntsoePandasClient(api_key=API_KEY)

start = pd.Timestamp(
    f"{YEAR}-01-01 00:00",
    tz=TIMEZONE
)

end = pd.Timestamp(
    f"{YEAR + 1}-01-01 00:00",
    tz=TIMEZONE
)

print(f"Downloading ENTSO-E offshore wind data for {YEAR}...")

offshore_raw = client.query_generation(
    country_code=COUNTRY_CODE,
    start=start,
    end=end,
    psr_type=PSR_TYPE
)

if offshore_raw is None or offshore_raw.empty:
    raise ValueError(
        f"ENTSO-E returned no offshore wind data for {YEAR}."
    )

# Keep only observations that fall within the requested calendar year.
offshore_raw = offshore_raw.loc[
    (offshore_raw.index >= start)
    & (offshore_raw.index < end)
].sort_index()

print("\nFirst rows of the downloaded data:")
print(offshore_raw.head())

print("\nOriginal columns:")
print(offshore_raw.columns)


# ============================================================
# 4. SAVE THE RAW DATA AS PARQUET
# ============================================================

# Parquet and DuckDB work more conveniently with normal column
# names than with Pandas MultiIndex columns.
#
# Only the column names are flattened. The downloaded values
# themselves are not changed.

raw_to_save = offshore_raw.copy()

if isinstance(raw_to_save, pd.Series):
    raw_to_save = raw_to_save.to_frame(
        name="Wind Offshore_Actual Aggregated"
    )

elif isinstance(raw_to_save.columns, pd.MultiIndex):
    raw_to_save.columns = [
        "_".join(
            str(part).strip()
            for part in column
            if str(part).strip()
        )
        for column in raw_to_save.columns
    ]

else:
    raw_to_save.columns = [
        str(column).strip()
        for column in raw_to_save.columns
    ]

raw_to_save.index.name = "timestamp"

# Store timestamp as a normal column so that DuckDB can read it
# easily.
raw_to_save.reset_index().to_parquet(
    RAW_FILE,
    index=False,
    engine="pyarrow"
)

print(f"\nRaw data saved to:\n{RAW_FILE}")


# ============================================================
# 5. SELECT ACTUAL AGGREGATED GENERATION
# ============================================================

if isinstance(offshore_raw, pd.Series):
    offshore_mw = offshore_raw.copy()

elif isinstance(offshore_raw.columns, pd.MultiIndex):
    matching_columns = [
        column
        for column in offshore_raw.columns
        if "Wind Offshore" in str(column)
        and "Actual Aggregated" in str(column)
    ]

    if not matching_columns:
        raise KeyError(
            "The 'Wind Offshore - Actual Aggregated' column "
            f"was not found. Available columns:\n"
            f"{offshore_raw.columns}"
        )

    offshore_mw = offshore_raw[matching_columns[0]].copy()

else:
    matching_columns = [
        column
        for column in offshore_raw.columns
        if "Actual Aggregated" in str(column)
        or str(column) == "Wind Offshore"
    ]

    if not matching_columns:
        raise KeyError(
            "No offshore wind generation column was found. "
            f"Available columns:\n{offshore_raw.columns}"
        )

    offshore_mw = offshore_raw[matching_columns[0]].copy()

offshore_mw = pd.to_numeric(offshore_mw, errors="coerce")
offshore_mw.name = "offshore_wind_mw"


# ============================================================
# 6. CHECK DATA QUALITY
# ============================================================

duplicate_count = offshore_mw.index.duplicated().sum()

if duplicate_count > 0:
    print(
        f"\nWarning: {duplicate_count} duplicate timestamps found."
    )

    # Average any duplicate observations.
    offshore_mw = offshore_mw.groupby(level=0).mean()

missing_value_count = offshore_mw.isna().sum()
negative_value_count = (offshore_mw.dropna() < 0).sum()

time_differences = (
    offshore_mw.index.to_series()
    .sort_values()
    .diff()
    .dropna()
)

if time_differences.empty:
    raise ValueError(
        "There are not enough observations to determine "
        "the time resolution."
    )

most_common_interval = time_differences.mode().iloc[0]
interval_hours = most_common_interval.total_seconds() / 3600

if interval_hours <= 0:
    raise ValueError(
        f"An invalid time interval was found: {most_common_interval}"
    )

# Create the expected timestamp index to identify missing timestamps.
expected_index = pd.date_range(
    start=start,
    end=end,
    freq=most_common_interval,
    inclusive="left"
)

missing_timestamps = expected_index.difference(offshore_mw.index)
unexpected_timestamps = offshore_mw.index.difference(expected_index)

print("\nData quality report")
print("-------------------")
print(f"Observed time resolution: {most_common_interval}")
print(f"Expected observations: {len(expected_index):,}")
print(f"Available observations: {len(offshore_mw):,}")
print(f"Missing timestamps: {len(missing_timestamps):,}")
print(f"Unexpected timestamps: {len(unexpected_timestamps):,}")
print(f"Missing values (NaN): {missing_value_count:,}")
print(f"Negative values: {negative_value_count:,}")
print(f"Duplicate timestamps: {duplicate_count:,}")

if len(missing_timestamps) > 0:
    print("\nFirst missing timestamps:")
    print(missing_timestamps[:10])


# ============================================================
# 7. CONVERT MW TO MWh
# ============================================================

# MW measures average power during an interval.
#
# Energy (MWh) = power (MW) × interval duration (hours)
#
# For 15-minute data, interval_hours equals 0.25.
offshore_mwh = offshore_mw * interval_hours
offshore_mwh.name = "offshore_wind_mwh"

processed_data = pd.DataFrame(
    {
        "offshore_wind_mw": offshore_mw,
        "offshore_wind_mwh": offshore_mwh,
    }
)

processed_data.index.name = "timestamp"

# Missing values are deliberately not replaced with zero.
# Missing data is not the same as zero generation.

valid_energy_mwh = processed_data["offshore_wind_mwh"].sum(
    min_count=1
)

total_offshore_twh = valid_energy_mwh / 1_000_000

average_offshore_mw = processed_data["offshore_wind_mw"].mean()
maximum_offshore_mw = processed_data["offshore_wind_mw"].max()
maximum_timestamp = processed_data["offshore_wind_mw"].idxmax()

print("\nResults")
print("-------")
print(
    f"Total offshore wind generation in {YEAR}: "
    f"{total_offshore_twh:.3f} TWh"
)
print(
    f"Average offshore wind power: "
    f"{average_offshore_mw:.1f} MW"
)
print(
    f"Highest observed generation: "
    f"{maximum_offshore_mw:.1f} MW"
)
print(f"Timestamp of maximum generation: {maximum_timestamp}")


# ============================================================
# 8. SAVE THE PROCESSED DATA AS PARQUET
# ============================================================

processed_data.reset_index().to_parquet(
    PROCESSED_FILE,
    index=False,
    engine="pyarrow"
)

print(f"\nProcessed data saved to:\n{PROCESSED_FILE}")


# ============================================================
# 9. VERIFY THE RESULT WITH DUCKDB
# ============================================================

duckdb_result = duckdb.sql(
    f"""
    SELECT
        COUNT(*) AS number_of_rows,
        COUNT(offshore_wind_mw) AS valid_mw_values,
        ROUND(
            SUM(offshore_wind_mwh) / 1000000,
            3
        ) AS total_offshore_twh,
        ROUND(
            AVG(offshore_wind_mw),
            1
        ) AS average_offshore_mw,
        ROUND(
            MAX(offshore_wind_mw),
            1
        ) AS maximum_offshore_mw
    FROM read_parquet('{PROCESSED_FILE.as_posix()}')
    """
).df()

print("\nVerification using DuckDB:")
print(duckdb_result.to_string(index=False))


# ============================================================
# 10. VISUALISE DAILY OFFSHORE WIND GENERATION
# ============================================================

daily_offshore_gwh = (
    processed_data["offshore_wind_mwh"]
    .resample("D")
    .sum(min_count=1)
    .div(1000)
)

fig, ax = plt.subplots(figsize=(13, 5))

daily_offshore_gwh.plot(
    ax=ax,
    color="#168AAD",
    linewidth=1
)

ax.set_title(
    f"Dutch offshore wind generation per day, {YEAR}"
)
ax.set_xlabel("")
ax.set_ylabel("Offshore wind generation (GWh per day)")
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    FIGURE_FILE,
    dpi=300,
    bbox_inches="tight"
)

print(f"\nFigure saved to:\n{FIGURE_FILE}")

plt.show()

print("\nFinished successfully.")