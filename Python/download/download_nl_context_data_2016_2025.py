"""Download extra ENTSO-E data for Dutch wind/price analysis, 2016–2025.

Based on download_nl_generation_and_prices_2016_2025.py. This script does not
redownload Dutch actual generation or Dutch day-ahead prices.

Install: python -m pip install entsoe-py pandas pyarrow
Enter your existing key in the API_KEY string below, then run:
    python download_nl_context_data_2016_2025.py

Smaller first run:
    python download_nl_context_data_2016_2025.py --start-year 2025 --end-year 2025 --groups core

Choose groups with --groups core foreign flows forecasts (default: core).
Choose foreign areas with --foreign-areas BE DE (default: both).

Each endpoint AND area (and each border direction) gets its own raw and
processed Parquet file in data/raw/entsoe and data/processed. For example:
    entsoe_nl_installed_capacity_by_type_2016_2025_raw.parquet
    entsoe_nl_installed_capacity_by_type_2016_2025_processed.parquet
    entsoe_be_actual_solar_2016_2025_raw.parquet
    entsoe_be_actual_solar_2016_2025_processed.parquet
    entsoe_nl_to_be_physical_flow_2016_2025_processed.parquet

Core: NL installed capacity by type (annual MW); NL actual total load (MW).
Foreign: BE/DE actual solar generation and actual load (MW).
Flows: physical cross-border flows AND day-ahead scheduled exchanges, in both
directions, between NL and each foreign area (MW). Keep these distinct.
Forecasts: NL/BE/DE day-ahead load and wind/solar generation forecasts (MW).

For DE, 'foreign area' means the historical German trading zone: DE_AT_LU
until 2018-10-01, then DE_LU. The earlier zone includes Austria and Luxembourg;
do not label its series German national data. BE is a single area throughout.
All time-series indices are UTC delivery-interval starts. Annual capacity rows
retain the API client timestamps in UTC and an explicit Dutch-local year label.
Missing source data remain missing; no values are filled or converted to zero.
Monthly downloads (annual for capacity) are cached in data/raw/entsoe/.entsoe_context_cache
so an interrupted run can resume. --refresh ignores the cache.

Actual generation and actual load describe realised conditions. For a forecast
before delivery, use forecast data available at that time; do not use actuals.
Annual capacity does not capture commissioning changes within the year.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Allow direct execution from any working directory.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Python.download.authentication import load_api_key
from Python.preprocessing.prepare_entsoe import prepare_context, write_new_parquet
from Python.thesis_paths import ENTSOE_RAW, PROCESSED, repo_path

API_KEY = "d4dc9690-39e1-4c5e-af58-5c15bd26784a"  # Paste your existing ENTSO-E key between the quotes.

LOCAL_TZ = "Europe/Amsterdam"
GERMAN_ZONE_SWITCH = pd.Timestamp("2018-10-01", tz=LOCAL_TZ)
GROUPS = ("core", "foreign", "flows", "forecasts")


@dataclass(frozen=True)
class Dataset:
    """Define an ENTSO-E series by its output name, endpoint, group and bidding zones."""
    name: str
    endpoint: str
    group: str
    area: str = "NL"
    other_area: str | None = None


def dataset_specs(groups: list[str], foreign_areas: list[str]) -> list[Dataset]:
    """Expand the selected groups into named datasets.

    The core group supplies Dutch actual load and annual installed capacity.
    Cross-border flows and scheduled exchanges are separate directional series.
    """
    specs: list[Dataset] = []
    if "core" in groups:
        specs += [Dataset("nl_installed_capacity_by_type", "capacity", "core"),
                  Dataset("nl_actual_load", "actual_load", "core")]
    if "foreign" in groups:
        for area in foreign_areas:
            prefix = "be" if area == "BE" else "de_bidding_zone"
            specs += [Dataset(f"{prefix}_actual_solar", "actual_solar", "foreign", area),
                      Dataset(f"{prefix}_actual_load", "actual_load", "foreign", area)]
    if "flows" in groups:
        for area in foreign_areas:
            label = "be" if area == "BE" else "de_bidding_zone"
            for endpoint in ("physical_flow", "day_ahead_exchange"):
                specs += [Dataset(f"nl_to_{label}_{endpoint}", endpoint, "flows", "NL", area),
                          Dataset(f"{label}_to_nl_{endpoint}", endpoint, "flows", area, "NL")]
    if "forecasts" in groups:
        for area in ["NL", *foreign_areas]:
            prefix = {"NL": "nl", "BE": "be", "DE": "de_bidding_zone"}[area]
            specs += [Dataset(f"{prefix}_day_ahead_load_forecast", "load_forecast",
                             "forecasts", area),
                      Dataset(f"{prefix}_day_ahead_wind_solar_forecast", "renewables_forecast",
                             "forecasts", area)]
    return specs


def year_bounds(start_year: int, end_year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Convert the inclusive start and end years to Dutch-local timestamp bounds.

    The first timestamp is the start of `start_year`. The exclusive end is the
    first hour of the year after `end_year`. Both years must be in 2016–2025.
    """
    if not 2016 <= start_year <= end_year <= 2025:
        raise ValueError("Choose years inside 2016–2025, with start <= end")
    return pd.Timestamp(f"{start_year}-01-01", tz=LOCAL_TZ), pd.Timestamp(
        f"{end_year + 1}-01-01", tz=LOCAL_TZ)


def area_code(area: str, timestamp: pd.Timestamp) -> str:
    """Resolve the German bidding zone for the delivery date and pass other zones through."""
    if area == "DE":
        return "DE_AT_LU" if timestamp < GERMAN_ZONE_SWITCH else "DE_LU"
    return area


def windows(spec: Dataset, start: pd.Timestamp, end: pd.Timestamp):
    """Yield annual capacity requests, otherwise months split at the German zone change."""
    current = start
    while current < end:
        next_date = current + pd.DateOffset(years=1 if spec.endpoint == "capacity" else 0,
                                            months=0 if spec.endpoint == "capacity" else 1)
        stop = min(next_date, end)
        if (spec.area == "DE" or spec.other_area == "DE") and current < GERMAN_ZONE_SWITCH < stop:
            yield current, GERMAN_ZONE_SWITCH
            current = GERMAN_ZONE_SWITCH
        else:
            yield current, stop
            current = stop


def normalize_frame(response, start: pd.Timestamp, end: pd.Timestamp,
                    *, capacity: bool = False) -> pd.DataFrame:
    """Clip a parsed response to [start, end) on a sorted UTC interval-start index.

    Capacity requests require exactly one row in the requested Dutch calendar
    year. Other responses require a nonempty frame and unique labels.
    """
    frame = response.to_frame(name="value") if isinstance(response, pd.Series) else response.copy()
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Expected an ENTSO-E Series/DataFrame with a DatetimeIndex")
    if frame.index.tz is None:
        raise ValueError("ENTSO-E timestamps lack a timezone")
    frame.index = frame.index.tz_convert("UTC")
    left, right = start.tz_convert("UTC"), end.tz_convert("UTC")
    frame = frame.loc[(frame.index >= left) & (frame.index < right)].sort_index()
    if frame.empty or frame.index.has_duplicates or frame.columns.has_duplicates:
        raise ValueError(f"Empty or duplicated response for {start} to {end}")
    if capacity:
        requested_year = start.year
        if (len(frame) != 1 or frame.index.tz_convert(LOCAL_TZ)[0].year != requested_year):
            raise ValueError(f"Capacity request for {requested_year} did not return exactly one row")
    frame.index.name = "timestamp_utc"
    return frame


def download_window(client, spec: Dataset, start: pd.Timestamp,
                    end: pd.Timestamp) -> pd.DataFrame:
    """Query one dataset window and return the response clipped in UTC.

    Capacity is queried by year. Other endpoints use a day of padding on
    either side where the window permits it within the same bidding zone.
    """
    area = area_code(spec.area, start)
    other = area_code(spec.other_area, start) if spec.other_area else None
    if spec.endpoint == "capacity":
        response = client.query_installed_generation_capacity(area, start=start, end=end)
        return normalize_frame(response, start, end, capacity=True)

    # One day on each side helps avoid client boundary omissions; the result is
    # clipped to the requested delivery period. Do not pad over the DE zone split.
    pad_before = pd.Timedelta(0) if start == GERMAN_ZONE_SWITCH and (spec.area == "DE" or spec.other_area == "DE") else pd.Timedelta(days=1)
    pad_after = pd.Timedelta(0) if end == GERMAN_ZONE_SWITCH and (spec.area == "DE" or spec.other_area == "DE") else pd.Timedelta(days=1)
    query_start, query_end = start - pad_before, end + pad_after

    if spec.endpoint == "actual_load":
        response = client.query_load(area, start=query_start, end=query_end)
    elif spec.endpoint == "actual_solar":
        response = client.query_generation(area, start=query_start, end=query_end,
                                           psr_type="B16")
    elif spec.endpoint == "load_forecast":
        response = client.query_load_forecast(area, start=query_start, end=query_end)
    elif spec.endpoint == "renewables_forecast":
        response = client.query_wind_and_solar_forecast(area, start=query_start,
                                                         end=query_end)
    elif spec.endpoint == "physical_flow":
        response = client.query_crossborder_flows(area, other, start=query_start,
                                                   end=query_end)
    elif spec.endpoint == "day_ahead_exchange":
        response = client.query_scheduled_exchanges(area, other, start=query_start,
                                                     end=query_end, dayahead=True)
    else:
        raise ValueError(f"Unknown endpoint {spec.endpoint}")
    return normalize_frame(response, start, end)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Replace a cached series window only after the new Parquet has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        frame.to_parquet(part)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def standardize_columns(frame: pd.DataFrame, spec: Dataset) -> pd.DataFrame:
    """Give monthly responses one flat column schema before concatenating.

    ENTSO-E may return a MultiIndex in one month and a simple Index in
    another (including when older cached Parquet files are read back).
    """
    frame = frame.copy()
    columns = [" | ".join(str(part) for part in col if part is not None)
               if isinstance(col, tuple) else str(col) for col in frame.columns]
    if spec.endpoint == "actual_solar":
        columns = ["Solar | Actual Aggregated" if col == "Solar" else col
                   for col in columns]
    elif spec.endpoint in ("actual_load", "load_forecast", "physical_flow",
                           "day_ahead_exchange"):
        if len(columns) != 1:
            raise ValueError(f"Expected one column for {spec.name}, got {columns}")
        columns = ["value"]
    if len(columns) != len(set(columns)):
        raise ValueError(f"Duplicate columns after normalizing {spec.name}: {columns}")
    frame.columns = columns
    return frame


def retrieve(client, spec: Dataset, start: pd.Timestamp, end: pd.Timestamp,
             cache_dir: Path, refresh: bool, no_matching_data) -> pd.DataFrame | None:
    """Join cached or fetched monthly or annual windows for one dataset.

    A no-data response leaves a marker on disk and a gap in the series.
    Refresh retries those windows and replaces cached responses. Return None
    when every window has no data and reject duplicate timestamps on joining.
    """
    chunks = []
    missing = []
    for left, right in windows(spec, start, end):
        stamp = f"{left:%Y-%m-%d}_{right:%Y-%m-%d}"
        parquet = cache_dir / spec.name / f"{stamp}.parquet"
        no_data = parquet.with_suffix(".nodata")
        if parquet.exists() and not refresh:
            chunk = standardize_columns(
                normalize_frame(pd.read_parquet(parquet), left, right,
                                capacity=spec.endpoint == "capacity"), spec)
            print(f"  {spec.name} {stamp}: cached {len(chunk):,}", flush=True)
        elif no_data.exists() and not refresh:
            missing.append(stamp)
            continue
        else:
            print(f"  {spec.name} {stamp}: requesting...", flush=True)
            try:
                chunk = standardize_columns(download_window(client, spec, left, right), spec)
            except no_matching_data:
                no_data.parent.mkdir(parents=True, exist_ok=True)
                no_data.touch()
                missing.append(stamp)
                print(f"  {spec.name} {stamp}: no matching data", flush=True)
                continue
            atomic_parquet(chunk, parquet)
            no_data.unlink(missing_ok=True)
        chunks.append(chunk)

    if missing:
        print(f"WARNING: {spec.name}: {len(missing)} periods have no matching data; "
              f"first: {missing[:5]}")
    if not chunks:
        print(f"WARNING: {spec.name}: no data returned, no files written")
        return None
    combined = pd.concat(chunks).sort_index()
    if combined.index.has_duplicates:
        raise ValueError(f"Duplicate timestamps when joining {spec.name} windows")
    combined.index.name = "timestamp_utc"
    return combined


def main() -> None:
    """Read the download options and save the selected ENTSO-E context datasets."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start-year", type=int, default=2016)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=["core"])
    parser.add_argument("--foreign-areas", nargs="+", choices=("BE", "DE"),
                        default=["BE", "DE"])
    parser.add_argument("--raw-dir", type=repo_path, default=ENTSOE_RAW)
    parser.add_argument("--processed-dir", type=repo_path, default=PROCESSED)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    try:
        start, end = year_bounds(args.start_year, args.end_year)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        api_key = load_api_key("ENTSOE_API_KEY", API_KEY)
    except ValueError as exc:
        parser.error(str(exc))

    from entsoe import EntsoePandasClient
    from entsoe.exceptions import NoMatchingDataError

    specs = dataset_specs(args.groups, list(dict.fromkeys(args.foreign_areas)))
    print(f"Downloading {len(specs)} separate datasets for {args.start_year}–{args.end_year}.")
    period = f"{args.start_year}_{args.end_year}"
    cache_dir = args.raw_dir / ".entsoe_context_cache"
    for spec in specs:
        stem = f"entsoe_{spec.name}_{period}"
        if ((args.raw_dir / f"{stem}_raw.parquet").exists()
                or (args.processed_dir / f"{stem}_processed.parquet").exists()):
            parser.error(f"Outputs for {stem} already exist. Choose fresh output locations.")

    client = EntsoePandasClient(api_key=api_key)
    for number, spec in enumerate(specs, start=1):
        print(f"[{number}/{len(specs)}] {spec.name}", flush=True)
        raw = retrieve(client, spec, start, end, cache_dir, args.refresh, NoMatchingDataError)
        if raw is None:
            continue
        stem = f"entsoe_{spec.name}_{period}"
        raw_path = args.raw_dir / f"{stem}_raw.parquet"
        write_new_parquet(raw, raw_path)
        processed = prepare_context(raw, spec.endpoint, spec.name)
        processed_path = args.processed_dir / f"{stem}_processed.parquet"
        write_new_parquet(processed, processed_path)
        print(f"  saved {len(raw):,} rows: {raw_path} | {processed_path}", flush=True)


if __name__ == "__main__":
    main()
