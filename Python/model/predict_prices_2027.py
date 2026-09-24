"""Apply the fitted 2025 wind/price relationship to a 2027 wind scenario.

Keep this file next to train_wind_price_model_2025.py.

If you already have 2027 offshore wind generation in MW (CSV is not supported):
  python predict_prices_2027.py --wind-2027 data/processed/wind_2027.parquet

If you only have a planned 2027 installed capacity in MW, replay the 2025
hourly wind pattern scaled by 2027 capacity / 2025 capacity:
  python predict_prices_2027.py --capacity-2027-mw 5507.5

The capacity option is a scenario, not a weather forecast. Neither option
estimates the causal price effect of building additional wind capacity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from train_wind_price_model_2025 import load_wind_hourly, utc_index


ZONE = "Europe/Amsterdam"


def replay_2025_wind_as_2027(source: Path, capacity_2027: float, capacity_2025: float) -> pd.Series:
    paired = pd.read_parquet(source)
    paired = utc_index(paired, timezone=None, label="Paired 2025 training data")
    if "offshore_wind_mw" not in paired.columns:
        raise ValueError(f"{source} lacks the offshore_wind_mw column")
    hours_2025 = pd.date_range("2025-01-01", "2026-01-01", tz=ZONE, freq="h", inclusive="left").tz_convert("UTC")
    hours_2027 = pd.date_range("2027-01-01", "2028-01-01", tz=ZONE, freq="h", inclusive="left").tz_convert("UTC")
    if len(hours_2025) != len(hours_2027):
        raise ValueError("These years have different numbers of hours; replay needs a different calendar rule")
    # Map by the ordinal delivery hour of the local calendar year; missing
    # observed 2025 hours remain missing in the 2027 scenario.
    past = paired.offshore_wind_mw.reindex(hours_2025).to_numpy()
    wind = pd.Series(past * capacity_2027 / capacity_2025, index=hours_2027, name="offshore_wind_mw")
    wind.index.name = "timestamp_utc"
    return wind.dropna()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("data/model/wind_price_model_2025.json"))
    alternatives = parser.add_mutually_exclusive_group(required=True)
    alternatives.add_argument("--wind-2027", type=Path, help="2027 offshore wind generation in MW, hourly or quarter-hourly Parquet")
    alternatives.add_argument("--capacity-2027-mw", type=float, help="Planned installed offshore wind capacity in 2027, MW")
    parser.add_argument("--wind-column", help="2027 wind MW column if automatic detection fails")
    parser.add_argument("--wind-timezone", help="Timezone of naive timestamps in a 2027 wind file")
    parser.add_argument("--paired-2025", type=Path, help="2025 paired Parquet; defaults to the folder containing --model")
    parser.add_argument("--capacity-2025-mw", type=float, default=4747.5,
                        help="Observed installed 2025 offshore capacity for the scaling scenario (default: 4747.5 MW)")
    parser.add_argument("--output-dir", type=Path, default=Path("data/model"))
    args = parser.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    if model.get("model") != "linear_regression_observed_wind_vs_day_ahead_price":
        raise ValueError("Unexpected model JSON; fit train_wind_price_model_2025.py first")
    if args.wind_2027:
        wind = load_wind_hourly(args.wind_2027, year=2027, column=args.wind_column, timezone=args.wind_timezone)
        mode = "provided_2027_generation"
    else:
        if args.capacity_2027_mw <= 0 or args.capacity_2025_mw <= 0:
            parser.error("2025 and 2027 capacities must both be positive MW values")
        paired_path = args.paired_2025 or args.model.with_name("wind_price_hourly_2025.parquet")
        wind = replay_2025_wind_as_2027(paired_path, args.capacity_2027_mw, args.capacity_2025_mw)
        mode = "scaled_2025_pattern_capacity_scenario"

    wind = wind.dropna()
    if len(wind) < 24:
        raise ValueError(f"Only {len(wind)} valid 2027 hourly wind intervals")
    output = wind.to_frame()
    output["predicted_price_eur_mwh"] = (
        float(model["intercept_eur_mwh"])
        + float(model["slope_eur_mwh_per_gw"]) * output.offshore_wind_mw / 1000
    )
    output["outside_2025_wind_range"] = (
        (output.offshore_wind_mw < model["wind_min_mw"])
        | (output.offshore_wind_mw > model["wind_max_mw"])
    )
    output.index.name = "timestamp_utc"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "wind_price_scenario_2027.parquet"
    report_path = args.output_dir / "wind_price_scenario_2027_summary.json"
    output.to_parquet(path)
    summary = {
        "mode": mode,
        "hours": len(output),
        "hours_outside_2025_wind_range": int(output.outside_2025_wind_range.sum()),
        "mean_predicted_price_eur_mwh": float(output.predicted_price_eur_mwh.mean()),
        "min_predicted_price_eur_mwh": float(output.predicted_price_eur_mwh.min()),
        "max_predicted_price_eur_mwh": float(output.predicted_price_eur_mwh.max()),
        "capacity_2027_mw": args.capacity_2027_mw,
        "capacity_2025_mw": args.capacity_2025_mw if args.capacity_2027_mw is not None else None,
        "limitation": "Illustrative extrapolation of a 2025 association. Demand, other generation, transmission, policy and market responses are held implicit; these are not validated 2027 prices.",
    }
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(output)} hourly scenario values to {path}")
    print(f"Wind outside 2025 observed range: {summary['hours_outside_2025_wind_range']} hours")
    print(f"Mean scenario price: {summary['mean_predicted_price_eur_mwh']:.2f} €/MWh")
    print(f"Summary: {report_path}")


if __name__ == "__main__":
    main()
