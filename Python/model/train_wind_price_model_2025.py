"""Fit a first descriptive 2025 Dutch offshore wind / day-ahead price model.

Usage:
  python train_wind_price_model_2025.py \
      --wind-2025 data/processed/YOUR_2025_WIND.parquet \
      --prices-2025 data/processed/entsoe_nl_day_ahead_prices_2025_hourly.parquet

Install: python -m pip install pandas pyarrow numpy
Both time series must describe the START of each delivery interval.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def utc_index(frame: pd.DataFrame, *, timezone: str | None, label: str) -> pd.DataFrame:
    if not isinstance(frame.index, pd.DatetimeIndex):
        for name in ("timestamp_utc", "timestamp", "datetime"):
            if name in frame.columns:
                frame = frame.set_index(name)
                break
        else:
            raise ValueError(f"{label}: expected a DatetimeIndex or timestamp column")
    idx = pd.to_datetime(frame.index, errors="raise")
    if idx.tz is None:
        if timezone is None:
            raise ValueError(f"{label}: timestamps lack a timezone; pass --wind-timezone")
        idx = idx.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    frame = frame.copy()
    frame.index = idx.tz_convert("UTC")
    if frame.index.has_duplicates:
        raise ValueError(f"{label}: duplicate interval start timestamps")
    return frame.sort_index()


def load_wind_hourly(
    path: Path, *, year: int, column: str | None = None, timezone: str | None = None
) -> pd.Series:
    frame = pd.read_parquet(path)
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    frame = utc_index(frame, timezone=timezone, label="Wind")
    candidates = [("Wind Offshore", "Actual Aggregated"), "offshore_wind_mw", "wind_offshore_mw"]
    if column is not None:
        matches = [c for c in frame.columns if str(c) == column or c == column]
    else:
        matches = [c for c in candidates if c in frame.columns]
    if len(matches) != 1:
        raise ValueError(f"Choose the wind MW column with --wind-column. Available: {list(frame.columns)}")
    wind = pd.to_numeric(frame[matches[0]], errors="raise")
    local = wind.index.tz_convert("Europe/Amsterdam")
    wind = wind.loc[local.year == year]
    if wind.empty:
        raise ValueError(f"Wind file contains no Dutch-local {year} delivery intervals")
    if (wind.dropna() < 0).any() or not np.isfinite(wind.dropna().to_numpy()).all():
        raise ValueError("Wind generation contains negative or non-finite MW values")

    # Infer whether the source is quarter-hourly or hourly, then exclude
    # partially observed hours rather than treating their mean as complete.
    gaps_minutes = wind.index.to_series().diff().dropna().dt.total_seconds() / 60
    interval = int(gaps_minutes.mode().iloc[0]) if len(gaps_minutes) else 60
    if interval not in (15, 60):
        raise ValueError(f"Expected 15- or 60-minute wind observations, found {interval} minutes")
    counts = wind.resample("h").count()
    hourly = wind.resample("h").mean().where(counts == 60 // interval)
    missing_hours = int(hourly.isna().sum())
    print(f"Wind source interval: {interval} min; incomplete/missing hours: {missing_hours}")
    hourly.name = "offshore_wind_mw"
    return hourly


def fit(frame: pd.DataFrame) -> tuple[float, float]:
    x = frame.offshore_wind_mw.to_numpy(dtype=float) / 1000  # GW
    y = frame.price_eur_mwh.to_numpy(dtype=float)
    if len(frame) < 2 or np.std(x) == 0:
        raise ValueError("Insufficient wind variation for linear regression")
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(intercept), float(slope)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    sst = float(np.sum((actual - np.mean(actual)) ** 2))
    sse = float(np.sum((actual - predicted) ** 2))
    return {
        "mae_eur_mwh": float(np.mean(np.abs(actual - predicted))),
        "rmse_eur_mwh": float(np.sqrt(np.mean((actual - predicted) ** 2))),
        "r2": float(1 - sse / sst) if sst else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wind-2025", type=Path, required=True)
    parser.add_argument("--prices-2025", type=Path, default=Path("data/processed/entsoe_nl_day_ahead_prices_2025_hourly.parquet"))
    parser.add_argument("--wind-column", help="Wind power column if automatic detection fails")
    parser.add_argument("--wind-timezone", help="Timezone if wind timestamps are naive, e.g. Europe/Amsterdam")
    parser.add_argument("--output-dir", type=Path, default=Path("data/model"))
    args = parser.parse_args()

    wind = load_wind_hourly(args.wind_2025, year=2025, column=args.wind_column, timezone=args.wind_timezone)
    prices = pd.read_parquet(args.prices_2025)
    prices = utc_index(prices, timezone=None, label="Prices")
    if "price_eur_mwh" not in prices.columns:
        raise ValueError("Hourly price Parquet must contain price_eur_mwh")
    merged = pd.concat([wind, pd.to_numeric(prices.price_eur_mwh, errors="raise")], axis=1)
    # Only use the Dutch local 2025 delivery year; never invent missing prices.
    merged = merged.loc[merged.index.tz_convert("Europe/Amsterdam").year == 2025]
    merged = merged.dropna().sort_index()
    if len(merged) < 7000:
        raise ValueError(f"Only {len(merged)} paired hours; review wind coverage and timezones")
    if not np.isfinite(merged.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values in the paired data")

    split = int(len(merged) * 0.8)
    train, test = merged.iloc[:split], merged.iloc[split:]
    intercept_test, slope_test = fit(train)
    predicted = intercept_test + slope_test * test.offshore_wind_mw.to_numpy() / 1000
    actual = test.price_eur_mwh.to_numpy()
    baseline = np.full(len(test), train.price_eur_mwh.mean())
    intercept, slope = fit(merged)  # Final model uses all available 2025 hours.

    model = {
        "model": "linear_regression_observed_wind_vs_day_ahead_price",
        "year": 2025,
        "equation": "price_eur_mwh = intercept_eur_mwh + slope_eur_mwh_per_gw * offshore_wind_mw / 1000",
        "intercept_eur_mwh": intercept,
        "slope_eur_mwh_per_gw": slope,
        "wind_min_mw": float(merged.offshore_wind_mw.min()),
        "wind_max_mw": float(merged.offshore_wind_mw.max()),
        "paired_hours": len(merged),
        "training_hours_for_evaluation": len(train),
        "evaluation_hours": len(test),
        "first_evaluation_hour_utc": str(test.index[0]),
        "pearson_r_2025": float(merged.offshore_wind_mw.corr(merged.price_eur_mwh)),
        "holdout_linear_model": metrics(actual, predicted),
        "holdout_train_mean_baseline": metrics(actual, baseline),
        "limitation": "Descriptive 2025 association. Actual wind was unavailable when day-ahead prices were set; future capacity, demand and generation mix may change the relationship.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.output_dir / "wind_price_hourly_2025.parquet"
    model_path = args.output_dir / "wind_price_model_2025.json"
    merged.to_parquet(data_path)
    model_path.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Paired hours: {len(merged)}; 2025 correlation: {model['pearson_r_2025']:.3f}")
    print(f"Price = {intercept:.2f} + ({slope:.2f} × offshore wind in GW) €/MWh")
    print(f"Later-period MAE: {model['holdout_linear_model']['mae_eur_mwh']:.2f} €/MWh")
    print(f"Saved {data_path} and {model_path}")


if __name__ == "__main__":
    main()
