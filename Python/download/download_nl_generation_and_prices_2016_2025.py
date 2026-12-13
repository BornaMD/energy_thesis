"""Download Dutch generation by production type and day-ahead prices, 2016–2025.

Install in your thesis environment:
    python -m pip install entsoe-py pandas pyarrow

Enter your existing key in the API_KEY string below.

Run:
    python download_nl_generation_and_prices_2016_2025.py

For a shorter first run:
    python download_nl_generation_and_prices_2016_2025.py --start-year 2024 --end-year 2024

Output (five Parquet files; years in names follow the chosen CLI range):
    data/raw/entsoe/entsoe_nl_generation_by_type_2016_2025_raw.parquet
    data/raw/entsoe/entsoe_nl_day_ahead_prices_2016_2025_raw.parquet
    data/processed/entsoe_nl_generation_by_type_2016_2025_native.parquet
    data/processed/entsoe_nl_day_ahead_prices_2016_2025_native.parquet
    data/processed/entsoe_nl_day_ahead_prices_2016_2025_hourly.parquet

The two raw Parquet files contain the API client's parsed responses (not XML).
The generation raw file retains its (production type, measure) MultiIndex.
The processed generation file contains each 'Actual Aggregated' production type
in MW, plus the sum of the available technology values; 'Actual Consumption' (e.g. pumped storage) is excluded, not subtracted.
The production types reported by ENTSO-E can change across the years. Missing
values are kept as missing, never interpreted as zero. All outputs use a UTC,
timezone-aware index named timestamp_utc at the start of the delivery interval.

Monthly endpoint responses are cached under data/raw/entsoe/.entsoe_month_cache/ to
allow a long download to resume. Use --refresh to query every month again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow direct execution from any working directory.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Python.download.authentication import load_api_key
from Python.preprocessing.prepare_entsoe import (
    generation_price_stems,
    local_year_bounds,
    prepare_price_and_generation,
    write_new_parquet,
)
from Python.thesis_paths import ENTSOE_RAW, PROCESSED, repo_path

API_KEY = "d4dc9690-39e1-4c5e-af58-5c15bd26784a"  # Paste your existing ENTSO-E key between the quotes.

def month_bounds(start: pd.Timestamp, end: pd.Timestamp):
    """Yield half-open calendar-month windows in the timezone of the input bounds."""
    current = start
    while current < end:
        following = current + pd.DateOffset(months=1)
        yield current, min(following, end)
        current = following


def to_utc_frame(result: pd.Series | pd.DataFrame, start: pd.Timestamp,
                 end: pd.Timestamp) -> pd.DataFrame:
    """Clip a parsed response to [start, end) and index it by UTC interval start.

    Return a sorted frame and raise ValueError for empty responses, duplicate
    labels or timestamps with no timezone.
    """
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
    """Replace a monthly cache file only after the new Parquet has been written."""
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
    """Query Dutch generation or prices with a day of padding on each side.

    Clip the padded response to the requested delivery window before it is cached.
    """
    query_start = start - pd.Timedelta(days=1)
    query_end = end + pd.Timedelta(days=1)
    if endpoint == "generation":
        response = client.query_generation("NL", start=query_start, end=query_end)
    else:
        response = client.query_day_ahead_prices("NL", start=query_start, end=query_end)
    return to_utc_frame(response, start, end)


def load_endpoint(client, endpoint: str, start: pd.Timestamp,
                  end: pd.Timestamp, cache_dir: Path, refresh: bool) -> pd.DataFrame:
    """Combine cached or newly fetched monthly responses into one UTC series.

    With refresh enabled, fetch every window again. Reject empty chunks and
    duplicate timestamps. The price preprocessor checks the full expected grid.
    """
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


def main() -> None:
    """Read the download options and save Dutch generation and day-ahead prices."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-year", type=int, default=2016)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--raw-dir", type=repo_path, default=ENTSOE_RAW)
    parser.add_argument("--processed-dir", type=repo_path, default=PROCESSED)
    parser.add_argument("--refresh", action="store_true", help="Ignore cached monthly responses")
    args = parser.parse_args()
    try:
        start, end = local_year_bounds(args.start_year, args.end_year)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        api_key = load_api_key("ENTSOE_API_KEY", API_KEY)
    except ValueError as exc:
        parser.error(str(exc))

    period = f"{args.start_year}_{args.end_year}"
    stems = generation_price_stems(period)
    destinations = [args.raw_dir / f"{stem}_raw.parquet" for stem in stems.values()]
    destinations += [args.processed_dir / f"{stem}_native.parquet" for stem in stems.values()]
    destinations += [args.processed_dir / f"{stem}_hourly.parquet" for stem in stems.values()]
    if any(path.exists() for path in destinations):
        parser.error("Output files already exist. Choose new --raw-dir and --processed-dir locations.")

    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=api_key)
    cache_dir = args.raw_dir / ".entsoe_month_cache"

    # Write each endpoint's complete parsed response before processing it.
    for endpoint, stem in stems.items():
        raw = load_endpoint(client, endpoint, start, end, cache_dir, args.refresh)
        raw_path = args.raw_dir / f"{stem}_raw.parquet"
        write_new_parquet(raw, raw_path)
        print(f"Raw {endpoint}: {len(raw):,} intervals -> {raw_path}")
        for suffix, frame in prepare_price_and_generation(raw, endpoint, start, end).items():
            path = args.processed_dir / f"{stem}_{suffix}.parquet"
            write_new_parquet(frame, path)
            print(f"Saved {len(frame):,} rows to {path}")


if __name__ == "__main__":
    main()
