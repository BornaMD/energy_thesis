"""Download and prepare Dutch 2025 day-ahead prices from ENTSO-E.

Install once (inside your thesis virtual environment):
    python -m pip install entsoe-py pandas pyarrow

Set ENTSOE_API_KEY in your environment, then run:
    python download_nl_day_ahead_prices_2025.py

Optional: --output-dir data/processed

Creates two Parquet files. Both use a timezone-aware UTC DatetimeIndex named
timestamp_utc, representing the START of the electricity delivery interval.
The hourly file is designed to join to an hourly mean of your existing offshore
wind generation in MW, also indexed by UTC interval start.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd


ZONE = "Europe/Amsterdam"
START_LOCAL = pd.Timestamp("2025-01-01", tz=ZONE)
SWITCH_LOCAL = pd.Timestamp("2025-10-01", tz=ZONE)
END_LOCAL = pd.Timestamp("2026-01-01", tz=ZONE)


def download_prices(api_key: str) -> pd.Series:
    from entsoe import EntsoePandasClient

    client = EntsoePandasClient(api_key=api_key)

    prices = client.query_day_ahead_prices(
        "NL", start=START_LOCAL, end=END_LOCAL
    ).tz_convert("UTC")

    boundary = client.query_day_ahead_prices(
        "NL",
        start=pd.Timestamp("2025-12-30", tz=ZONE),
        end=pd.Timestamp("2026-01-02", tz=ZONE),
    ).tz_convert("UTC")

    missing_time = pd.Timestamp("2025-12-31 00:00", tz=ZONE).tz_convert("UTC")
    if missing_time not in boundary.index:
        raise ValueError(
            f"The separate boundary request also lacks {missing_time}. "
            "Inspect the source data before filling this price."
        )

    prices.loc[missing_time] = boundary.loc[missing_time]

    # The original response also contains one interval outside local 2025.
    start_utc = START_LOCAL.tz_convert("UTC")
    end_utc = END_LOCAL.tz_convert("UTC")
    prices = prices.loc[
        (prices.index >= start_utc) & (prices.index < end_utc)
    ]

    return prices.sort_index()


def prepare_prices(prices: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate intervals, preserve native prices, and calculate hourly means."""
    if not isinstance(prices, pd.Series) or not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("Expected a pandas Series with a DatetimeIndex from ENTSO-E")
    if prices.index.tz is None:
        raise ValueError("Price timestamps must include a timezone")

    series = pd.to_numeric(prices, errors="raise").copy()
    series.index = series.index.tz_convert("UTC")
    series = series.sort_index()
    if series.index.has_duplicates:
        raise ValueError("The API returned duplicate delivery timestamps; inspect the source")
    if series.isna().any():
        raise ValueError(f"The API returned {series.isna().sum()} missing prices")

    # Day-ahead prices were hourly until 30 September and quarter-hourly from
    # 1 October 2025. Date boundaries refer to Dutch local delivery time.
    start = START_LOCAL.tz_convert("UTC")
    switch = SWITCH_LOCAL.tz_convert("UTC")
    end = END_LOCAL.tz_convert("UTC")
    before = pd.date_range(start, switch, freq="h", inclusive="left")
    after = pd.date_range(switch, end, freq="15min", inclusive="left")
    expected = before.append(after)
    missing = expected.difference(series.index)
    unexpected = series.index.difference(expected)
    if len(missing) or len(unexpected):
        raise ValueError(
            f"2025 price intervals are incomplete or have unexpected resolution: "
            f"{len(missing)} missing, {len(unexpected)} unexpected. "
            f"First missing: {list(missing[:3])}; first unexpected: {list(unexpected[:3])}. "
            "Nothing has been saved. Inspect the API response before using the data."
        )

    native = pd.DataFrame({"price_eur_mwh": series.reindex(expected)})
    native.index.name = "timestamp_utc"
    native["interval_minutes"] = [60] * len(before) + [15] * len(after)

    # Equal 15-minute intervals in an hour receive equal weight. Every hour
    # must contain its expected 1 or 4 prices (validated above).
    hourly = native[["price_eur_mwh"]].resample("h").mean()
    expected_hours = pd.date_range(start, end, freq="h", inclusive="left")
    if not hourly.index.equals(expected_hours) or hourly.price_eur_mwh.isna().any():
        raise ValueError("Could not construct a complete hourly price series")
    hourly.index.name = "timestamp_utc"
    return native, hourly


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    api_key = "d4dc9690-39e1-4c5e-af58-5c15bd26784a"
    if not api_key:
        parser.error("ENTSOE_API_KEY is missing. Set it in your environment first.")

    print("Downloading 2025 NL day-ahead prices from ENTSO-E...")
    native, hourly = prepare_prices(download_prices(api_key))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    native_path = args.output_dir / "entsoe_nl_day_ahead_prices_2025_native.parquet"
    hourly_path = args.output_dir / "entsoe_nl_day_ahead_prices_2025_hourly.parquet"
    native.to_parquet(native_path)
    hourly.to_parquet(hourly_path)

    print(f"Native intervals: {len(native):,} | {native_path}")
    print(f"Complete hours:   {len(hourly):,} | {hourly_path}")
    print("Columns: price_eur_mwh (both files), interval_minutes (native file)")
    print("Index: timestamp_utc (timezone-aware UTC delivery interval start)")


if __name__ == "__main__":
    main()
