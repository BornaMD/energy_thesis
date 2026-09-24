import os
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import pandas as pd
from entsoe import EntsoePandasClient


COUNTRY_CODE = "NL"
PSR_TYPE = "B18"  # Wind Offshore
TIMEZONE = "Europe/Amsterdam"
YEARS = range(2020, 2026)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "Data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "Data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "Figures"


def _select_offshore_generation(data: pd.DataFrame | pd.Series) -> pd.Series:
    """Select and normalize the offshore actual-aggregated generation series."""
    if isinstance(data, pd.Series):
        offshore_mw = data.copy()
    elif isinstance(data.columns, pd.MultiIndex):
        matching_columns = [
            column
            for column in data.columns
            if "Wind Offshore" in str(column)
            and "Actual Aggregated" in str(column)
        ]
        if not matching_columns:
            raise KeyError(
                "The 'Wind Offshore - Actual Aggregated' column was not found. "
                f"Available columns: {data.columns}"
            )
        offshore_mw = data[matching_columns[0]].copy()
    else:
        matching_columns = [
            column
            for column in data.columns
            if "Actual Aggregated" in str(column)
            or str(column) == "Wind Offshore"
        ]
        if not matching_columns:
            raise KeyError(
                "No offshore wind generation column was found. "
                f"Available columns: {data.columns}"
            )
        offshore_mw = data[matching_columns[0]].copy()

    offshore_mw = pd.to_numeric(offshore_mw, errors="coerce")
    offshore_mw.name = "offshore_wind_mw"
    offshore_mw.index.name = "timestamp"
    return offshore_mw


def _flatten_columns(data: pd.DataFrame | pd.Series) -> pd.DataFrame:
    """Return API data with regular column names and a timestamp column."""
    data_to_save = data.copy()

    if isinstance(data_to_save, pd.Series):
        data_to_save = data_to_save.to_frame(
            name="Wind Offshore_Actual Aggregated"
        )
    elif isinstance(data_to_save.columns, pd.MultiIndex):
        data_to_save.columns = [
            "_".join(
                str(part).strip()
                for part in column
                if str(part).strip()
            )
            for column in data_to_save.columns
        ]
    else:
        data_to_save.columns = [
            str(column).strip() for column in data_to_save.columns
        ]

    data_to_save.index.name = "timestamp"
    return data_to_save.reset_index()


def download_offshore_wind_year(
    year: int,
    client: EntsoePandasClient,
    *,
    country_code: str = COUNTRY_CODE,
    psr_type: str = PSR_TYPE,
    timezone: str = TIMEZONE,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    figures_dir: Path | None = FIGURES_DIR,
) -> Path:
    """Download, validate, process, and save one year's offshore wind data."""
    start = pd.Timestamp(f"{year}-01-01 00:00", tz=timezone)
    end = pd.Timestamp(f"{year + 1}-01-01 00:00", tz=timezone)

    print(f"Downloading ENTSO-E offshore wind data for {year}...")
    offshore_raw = client.query_generation(
        country_code=country_code,
        start=start,
        end=end,
        psr_type=psr_type,
    )

    if offshore_raw is None or offshore_raw.empty:
        raise ValueError(f"ENTSO-E returned no offshore wind data for {year}.")

    offshore_raw = offshore_raw.loc[
        (offshore_raw.index >= start) & (offshore_raw.index < end)
    ].sort_index()

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)

    raw_file = raw_dir / f"entsoe_nl_offshore_wind_{year}_raw.parquet"
    processed_file = processed_dir / f"nl_offshore_wind_{year}_processed.parquet"

    _flatten_columns(offshore_raw).to_parquet(
        raw_file, index=False, engine="pyarrow"
    )

    offshore_mw = _select_offshore_generation(offshore_raw)
    duplicate_count = int(offshore_mw.index.duplicated().sum())
    if duplicate_count:
        print(f"Warning: {duplicate_count} duplicate timestamps found.")
        offshore_mw = offshore_mw.groupby(level=0).mean()

    time_differences = offshore_mw.index.to_series().diff().dropna()
    if time_differences.empty:
        raise ValueError(
            f"There are not enough observations to determine the time "
            f"resolution for {year}."
        )

    most_common_interval = time_differences.mode().iloc[0]
    interval_hours = most_common_interval.total_seconds() / 3600
    if interval_hours <= 0:
        raise ValueError(
            f"An invalid time interval was found for {year}: "
            f"{most_common_interval}"
        )

    expected_index = pd.date_range(
        start=start,
        end=end,
        freq=most_common_interval,
        inclusive="left",
    )
    missing_timestamps = expected_index.difference(offshore_mw.index)
    unexpected_timestamps = offshore_mw.index.difference(expected_index)

    processed_data = pd.DataFrame(
        {
            "offshore_wind_mw": offshore_mw,
            "offshore_wind_mwh": offshore_mw * interval_hours,
        }
    )
    processed_data.index.name = "timestamp"
    processed_data.reset_index().to_parquet(
        processed_file, index=False, engine="pyarrow"
    )

    print(
        f"{year}: interval={most_common_interval}, "
        f"rows={len(processed_data):,}, "
        f"missing timestamps={len(missing_timestamps):,}, "
        f"unexpected timestamps={len(unexpected_timestamps):,}"
    )
    print(f"Saved raw data to {raw_file}")
    print(f"Saved processed data to {processed_file}")

    if figures_dir is not None:
        daily_offshore_gwh = (
            processed_data["offshore_wind_mwh"]
            .resample("D")
            .sum(min_count=1)
            .div(1000)
        )
        fig, ax = plt.subplots(figsize=(13, 5))
        daily_offshore_gwh.plot(ax=ax, color="#168AAD", linewidth=1)
        ax.set_title(f"Dutch offshore wind generation per day, {year}")
        ax.set_xlabel("")
        ax.set_ylabel("Offshore wind generation (GWh per day)")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            figures_dir / f"nl_offshore_wind_daily_{year}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    verification = duckdb.sql(
        f"""
        SELECT
            COUNT(*) AS number_of_rows,
            COUNT(offshore_wind_mw) AS valid_mw_values,
            ROUND(SUM(offshore_wind_mwh) / 1000000, 3)
                AS total_offshore_twh,
            ROUND(AVG(offshore_wind_mw), 1) AS average_offshore_mw,
            ROUND(MAX(offshore_wind_mw), 1) AS maximum_offshore_mw
        FROM read_parquet('{processed_file.as_posix()}')
        """
    ).df()
    print(verification.to_string(index=False))

    return processed_file


def main() -> None:
    api_key = os.getenv("ENTSOE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "The ENTSOE_API_KEY environment variable has not been set."
        )

    client = EntsoePandasClient(api_key=api_key)
    for year in YEARS:
        download_offshore_wind_year(year, client)


if __name__ == "__main__":
    main()
