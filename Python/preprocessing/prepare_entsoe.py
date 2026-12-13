"""Prepare the thesis ENTSO-E datasets from saved, parsed Parquet snapshots."""

import argparse
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

# Allow direct execution from any working directory.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Python.thesis_paths import ENTSOE_RAW, PROCESSED, repo_path

ZONE = "Europe/Amsterdam"
PRICE_SWITCH_LOCAL = pd.Timestamp("2025-10-01", tz=ZONE)


def local_year_bounds(first_year: int, last_year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return Dutch-local bounds covering whole years in the supported 2016–2025 range."""
    if first_year < 2016 or last_year > 2025 or first_year > last_year:
        raise ValueError("Choose a range within 2016–2025, with start <= end")
    return (pd.Timestamp(f"{first_year}-01-01", tz=ZONE),
            pd.Timestamp(f"{last_year + 1}-01-01", tz=ZONE))


def prepare_generation(raw: pd.DataFrame) -> pd.DataFrame:
    """Return native-resolution actual generation by technology in MW.

    The input has two column levels for production type and measure. Select
    Actual Aggregated columns and preserve missing values. The reported total
    sums the available technologies and stays missing if all are missing.
    """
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
    result["total_generation_mw"] = result.sum(axis=1, min_count=1)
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


def hourly_generation(native: pd.DataFrame, start: pd.Timestamp,
                      end: pd.Timestamp) -> pd.DataFrame:
    """Reconstruct the supporting hourly table from complete quarter-hours in UTC."""
    index = native.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or not index.is_unique:
        raise ValueError("Generation requires unique, timezone-aware interval starts")
    expected = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), unit=index.unit,
                             freq="15min", inclusive="left", name="timestamp_utc")
    if not index.isin(expected).all():
        raise ValueError("Generation timestamps fall outside the expected UTC quarter-hour grid")
    blocks = native.reindex(expected).resample("h", label="left", closed="left")
    complete = blocks.count().eq(4).all(axis=1)
    if not complete.any():
        raise ValueError("No complete four-quarter generation hours")
    if not complete.all():
        print(f"Hourly generation omits {(~complete).sum():,} incomplete hours across technologies.")
    return blocks.mean().loc[complete].rename_axis("timestamp_utc")


def expected_price_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Build the half-open UTC price grid for timezone-aware delivery bounds.

    Use hourly intervals before 1 October 2025 in Europe/Amsterdam and
    quarter-hour intervals from that date onward.
    """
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
    """Return native and hourly Dutch day-ahead prices in EUR/MWh.

    The parsed value column must cover every expected UTC interval start.
    Raise ValueError for missing quotes or off-grid timestamps. Average the
    quotes in each hour and preserve negative prices.
    """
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


def slug(label: object) -> str:
    """Convert `label` to a lowercase column name with underscores."""
    return re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_")


def prepare_context(raw: pd.DataFrame, endpoint: str, name: str) -> pd.DataFrame:
    """Convert parsed context data to endpoint-specific numeric MW columns.

    Keep the native index and missing values. For annual installed capacity,
    derive capacity_year_local from the timestamp in Europe/Amsterdam.
    """
    if endpoint == "actual_solar":
        selected = [col for col in raw.columns if col == "Solar | Actual Aggregated"]
        if len(selected) != 1:
            raise ValueError(f"Expected one Solar / Actual Aggregated column: {list(raw.columns)}")
        output = raw.loc[:, [selected[0]]].copy()
        output.columns = ["solar_mw"]
    elif endpoint == "capacity":
        output = raw.copy()
        output.columns = [f"{slug(col)}_capacity_mw" for col in raw.columns]
        output.insert(0, "capacity_year_local", output.index.tz_convert(ZONE).year)
    elif endpoint == "renewables_forecast":
        output = raw.copy()
        output.columns = [f"{slug(col)}_forecast_mw" for col in raw.columns]
    else:
        if len(raw.columns) != 1:
            raise ValueError(f"Expected one {endpoint} series, got {list(raw.columns)}")
        new_name = {
            "actual_load": "actual_load_mw",
            "load_forecast": "day_ahead_load_forecast_mw",
            "physical_flow": "physical_flow_mw",
            "day_ahead_exchange": "day_ahead_scheduled_exchange_mw",
        }[endpoint]
        output = raw.copy()
        output.columns = [new_name]
    if output.columns.has_duplicates:
        raise ValueError(f"Duplicate processed column names for {name}")
    numeric = output.drop(columns="capacity_year_local", errors="ignore")
    output[numeric.columns] = numeric.apply(pd.to_numeric, errors="raise")
    return output


def write_new_parquet(frame: pd.DataFrame, path: Path, *, index: bool = True) -> None:
    """Write `frame` to a new Parquet at `path`, keeping its index if requested.

    Stage the write in the destination directory. Publish it with rename on
    Windows or a hard link on POSIX. Both fail if the destination already exists.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch) / path.name
        frame.to_parquet(temporary, index=index)
        if os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)


def prepare_price_and_generation(raw: pd.DataFrame, endpoint: str,
                                 start: pd.Timestamp, end: pd.Timestamp):
    """Return processed frames keyed by output suffix for generation or prices."""
    if endpoint == "generation":
        generation = prepare_generation(raw)
        report_generation_coverage(generation, start, end)
        return {"native": generation, "hourly": hourly_generation(generation, start, end)}
    native, hourly = prepare_prices(raw, start, end)
    return {"native": native, "hourly": hourly}


def generation_price_stems(period: str) -> dict[str, str]:
    """Return the generation and price filename stems for the supplied `period` label."""
    return {
        "generation": f"entsoe_nl_generation_by_type_{period}",
        "prices": f"entsoe_nl_day_ahead_prices_{period}",
    }


def main() -> None:
    """Reconstruct the retained ENTSO-E datasets from raw Parquet snapshots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=repo_path, default=ENTSOE_RAW)
    parser.add_argument("--output-dir", type=repo_path, default=PROCESSED)
    args = parser.parse_args()
    start, end = local_year_bounds(2016, 2025)
    period = "2016_2025"
    output = {}
    for endpoint, stem in generation_price_stems(period).items():
        raw = pd.read_parquet(args.raw_dir / f"{stem}_raw.parquet")
        for suffix, frame in prepare_price_and_generation(raw, endpoint, start, end).items():
            output[f"{stem}_{suffix}.parquet"] = frame
    for name, endpoint in (("nl_actual_load", "actual_load"),
                           ("nl_installed_capacity_by_type", "capacity")):
        stem = f"entsoe_{name}_{period}"
        raw = pd.read_parquet(args.raw_dir / f"{stem}_raw.parquet")
        output[f"{stem}_processed.parquet"] = prepare_context(raw, endpoint, name)

    existing = [filename for filename in output if (args.output_dir / filename).exists()]
    if existing:
        parser.error("Choose an output directory without existing datasets: " + ", ".join(existing))
    for filename, frame in output.items():
        path = args.output_dir / filename
        write_new_parquet(frame, path)
        print(f"Saved {len(frame):,} rows to {path}")


if __name__ == "__main__":
    main()
