"""Rebuild the quarterly capacity Parquets from the supplied scenario CSVs."""

import argparse
import sys
from pathlib import Path

import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Python.preprocessing.prepare_entsoe import write_new_parquet
from Python.thesis_paths import SCENARIOS, repo_path

CAPACITY_DIR = SCENARIOS / "offshore_capacity_scenarios"


def main() -> None:
    """Write quarterly pathway CSVs to new Parquets and verify their round trip.

    Keep each row at its UTC quarter-start timestamp with capacities in MW.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=repo_path, default=CAPACITY_DIR)
    parser.add_argument("--output-dir", type=repo_path, required=True)
    args = parser.parse_args()
    files = sorted(args.source_dir.glob("offshore_wind_capacity_*.csv"))
    if not files:
        parser.error(f"No quarterly pathway CSVs in {args.source_dir}")
    files.append(args.source_dir / "all_capacity_scenarios.csv")
    if any((args.output_dir / file.with_suffix(".parquet").name).exists() for file in files):
        parser.error("Choose an output directory without existing scenario Parquets.")
    for file in files:
        dtype = dict.fromkeys(
            ("capacity_mw", "existing_capacity_mw", "added_capacity_mw", "nameplate_capacity_mw"),
            "float64",
        )
        frame = pd.read_csv(file, dtype={**dtype, "year": "int32", "quarter": "int32"})
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).astype("datetime64[ns, UTC]")
        target = args.output_dir / file.with_suffix(".parquet").name
        write_new_parquet(frame, target, index=False)
        pd.testing.assert_frame_equal(frame, pd.read_parquet(target))
        print(f"Validated {target.name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
