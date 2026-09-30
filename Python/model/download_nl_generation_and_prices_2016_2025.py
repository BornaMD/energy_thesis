"""Download Dutch generation by production type and day-ahead prices, 2016–2025.

Install in your thesis environment:
    python -m pip install entsoe-py pandas pyarrow

Set your own ENTSO-E key in the environment (do not put it in this file):
    export ENTSOE_API_KEY='your-key'  # Linux / WSL / macOS
    # PowerShell: $env:ENTSOE_API_KEY = 'your-key'

Run:
    python download_nl_generation_and_prices_2016_2025.py

For a shorter first run:
    python download_nl_generation_and_prices_2016_2025.py --start-year 2024 --end-year 2024

Output (five Parquet files; years in names follow the chosen CLI range):
    data/raw/entsoe_nl_generation_by_type_2016_2025_raw.parquet
    data/raw/entsoe_nl_day_ahead_prices_2016_2025_raw.parquet
    data/processed/entsoe_nl_generation_by_type_2016_2025_native.parquet
    data/processed/entsoe_nl_day_ahead_prices_2016_2025_native.parquet
    data/processed/entsoe_nl_day_ahead_prices_2016_2025_hourly.parquet

The two raw Parquet files contain the API client's parsed responses (not XML).
The generation raw file retains its (production type, measure) MultiIndex.
The processed generation file contains each 'Actual Aggregated' production type
in MW; 'Actual Consumption' (e.g. pumped storage) is excluded, not subtracted.
The production types reported by ENTSO-E can change across the years. Missing
values are kept as missing, never interpreted as zero. All outputs use a UTC,
timezone-aware index named timestamp_utc at the start of the delivery interval.

Monthly endpoint responses are cached under data/raw/.entsoe_month_cache/ to
allow a long download to resume. Use --refresh to query every month again.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd


ZONE = "Europe/Amsterdam"
PRICE_SWITCH_LOCAL = pd.Timestamp("2025-10-01", tz=ZONE)


def local_year_bounds(first_year: int, last_year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    if first_year < 2016 or last_year > 2025 or first_year > last_year:
        raise ValueError("Choose a range within 2016–2025, with start <= end")
    return (pd.Timestamp(f"{first_year}-01-01", tz=ZONE),
            pd.Timestamp(f"{last_year + 1}-01-01", tz=ZONE))


def month_bounds(start: pd.Timestamp, end: pd.Timestamp):
    current = start
    while current < end:
        following = current + pd.DateOffset(months=1)
        yield current, min(following, end)
        current = following


def to_utc_frame(result: pd.Series | pd.DataFrame, start: pd.Timestamp,
                 end: pd.Timestamp) -> pd.DataFrame:
    frame = result.to_frame(name="value") if isinstance(result, pd.Series) else result.copy()
    if frame.empty or not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"No timezone-aware data returned for {start:%Y-%m}")
    frame.index = frame.index.tz_convert("UTC")
    frame = frame.loc[(frame.index >= start.tz_convert("UTC")) &
                      (frame.index < end.tz_convert("UTC"))].sort_index()
    if frame.empty or frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError(f"Empty or duplicated API response for {start:%Y-%m}")
    frame.index.name = "timestamp_utc"
    return frame


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        frame.to_parquet(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download_month(client, endpoint: str, start: pd.Timestamp,
                   end: pd.Timestamp) -> pd.DataFrame:
    # An extra day at both ends avoids an entsoe-py boundary omission observed
    # for 2025 prices. Clip back to Dutch calendar-month delivery timestamps.
    query_start = start - pd.Timedelta(days=1)
    query_end = end + pd.Timedelta(days=1)
    if endpoint == "generation":
        response = client.query_generation("NL", start=query_start, end=query_end)
    else:
        response = client.query_day_ahead_prices("NL", start=query_start, end=query_end)
    return to_utc_frame(response, start, end)


def load_endpoint(client, endpoint: str, start: pd.Timestamp,
                  end: pd.Timestamp, cache_dir: Path, refresh: bool) -> pd.DataFrame:
    chunks = []
    for month_start, month_end in month_bounds(start, end):
        cache_path = cache_dir / endpoint / f"{month_start:%Y-%m}.parquet"
        if cache_path.exists() and not refresh:
            chunk = pd.read_parquet(cache_path)
            chunk = to_utc_frame(chunk, month_start, month_end)
            print(f"  {endpoint:10s} {month_start:%Y-%m}: cache ({len(chunk):,} rows)", flush=True)
        else:
            print(f"  {endpoint:10s} {month_start:%Y-%m}: downloading...", flush=True)
            chunk = download_month(client, endpoint, month_start, month_end)
            atomic_parquet(chunk, cache_path)
            print(f"  {endpoint:10s} {month_start:%Y-%m}: {len(chunk):,} rows", flush=True)
        chunks.append(chunk)
    combined = pd.concat(chunks, axis=0).sort_index()
    if combined.index.has_duplicates:
        raise ValueError(f"Duplicate {endpoint} timestamps across monthly chunks")
    combined.index.name = "timestamp_utc"
    return combined


def prepare_generation(raw: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(raw.columns, pd.MultiIndex) or raw.columns.nlevels != 2:
        raise ValueError("Expected generation columns (production type, measure); inspect raw data")
    selected = [col for col in raw.columns if col[1] == "Actual Aggregated"]
    if not selected:
        raise ValueError("No 'Actual Aggregated' generation columns found")
    result = raw.loc[:, selected].apply(pd.to_numeric, errors="raise")
    result.columns = [re.sub(r"[^a-z0-9]+", "_", str(col[0]).lower()).strip("_") + "_mw"
                      for col in selected]
    if result.columns.has_duplicates:
        raise ValueError("Production type names collide after column normalization")
    if result.notna().sum().sum() == 0:
        raise ValueError("All reported generation values are missing")
    return result.sort_index()


def report_generation_coverage(frame: pd.DataFrame, start: pd.Timestamp,
                               end: pd.Timestamp) -> None:
    """Report missing clock hours without inventing missing production values."""
    expected_hours = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"),
                                   freq="h", inclusive="left")
    represented_hours = frame.index.floor("h").unique()
    missing_hours = expected_hours.difference(represented_hours)
    if len(missing_hours):
        print(f"WARNING: generation has no observations in {len(missing_hours):,} "
              f"clock hours; first: {list(missing_hours[:5])}")
    print("Generation coverage varies by type; NaNs mean unreported, not zero.")


def expected_price_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    switch = PRICE_SWITCH_LOCAL
    parts = []
    if start < switch:
        parts.append(pd.date_range(start.tz_convert("UTC"), min(end, switch).tz_convert("UTC"),
                                   freq="h", inclusive="left"))
    if end > switch:
        parts.append(pd.date_range(max(start, switch).tz_convert("UTC"), end.tz_convert("UTC"),
                                   freq="15min", inclusive="left"))
    return parts[0].append(parts[1]) if len(parts) == 2 else parts[0]


def prepare_prices(raw: pd.DataFrame, start: pd.Timestamp,
                   end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    if list(raw.columns) != ["value"]:
        raise ValueError(f"Unexpected price columns: {list(raw.columns)}")
    expected = expected_price_index(start, end)
    missing = expected.difference(raw.index)
    extra = raw.index.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(
            f"Price data incomplete or at unexpected resolution: "
            f"{len(missing)} missing, {len(extra)} unexpected. "
            f"First missing: {list(missing[:3])}; first unexpected: {list(extra[:3])}. "
            "Raw and cached files remain available for inspection."
        )
    prices = pd.to_numeric(raw["value"], errors="raise").reindex(expected)
    if prices.isna().any():
        raise ValueError(f"{prices.isna().sum()} price values are missing; inspect raw data")
    native = pd.DataFrame({"price_eur_mwh": prices}, index=expected)
    native.index.name = "timestamp_utc"
    native["interval_minutes"] = 60
    native.loc[native.index >= PRICE_SWITCH_LOCAL.tz_convert("UTC"), "interval_minutes"] = 15

    # Prices before the switch have one quote/hour, after it four quotes/hour.
    hourly = native["price_eur_mwh"].resample("h").mean().to_frame()
    expected_hours = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"),
                                   freq="h", inclusive="left", name="timestamp_utc")
    if not hourly.index.equals(expected_hours) or hourly.isna().any().any():
        raise ValueError("Could not construct a complete hourly price series")
    return native, hourly


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-year", type=int, default=2016)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--refresh", action="store_true", help="Ignore cached monthly responses")
    args = parser.parse_args()
    try:
        start, end = local_year_bounds(args.start_year, args.end_year)
    except ValueError as exc:
        parser.error(str(exc))
    api_key = "d4dc9690-39e1-4c5e-af58-5c15bd26784a"
    if not api_key:
        parser.error("Set ENTSOE_API_KEY in your environment before running this script")

    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=api_key)
    period = f"{args.start_year}_{args.end_year}"
    cache_dir = args.raw_dir / ".entsoe_month_cache"

    # Write each endpoint's complete parsed response before processing it.
    for endpoint in ("generation", "prices"):
        raw = load_endpoint(client, endpoint, start, end, cache_dir, args.refresh)
        stem = (f"entsoe_nl_generation_by_type_{period}" if endpoint == "generation"
                else f"entsoe_nl_day_ahead_prices_{period}")
        raw_path = args.raw_dir / f"{stem}_raw.parquet"
        atomic_parquet(raw, raw_path)
        print(f"Raw {endpoint}: {len(raw):,} intervals -> {raw_path}")

        if endpoint == "generation":
            processed = prepare_generation(raw)
            report_generation_coverage(processed, start, end)
            processed_path = args.processed_dir / f"{stem}_native.parquet"
            atomic_parquet(processed, processed_path)
            print(f"Generation types: {len(processed.columns)} -> {processed_path}")
            print("Types: " + ", ".join(processed.columns))
        else:
            native, hourly = prepare_prices(raw, start, end)
            native_path = args.processed_dir / f"{stem}_native.parquet"
            hourly_path = args.processed_dir / f"{stem}_hourly.parquet"
            atomic_parquet(native, native_path)
            atomic_parquet(hourly, hourly_path)
            print(f"Native prices: {len(native):,} -> {native_path}")
            print(f"Hourly prices: {len(hourly):,} -> {hourly_path}")


if __name__ == "__main__":
    main()
