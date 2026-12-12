"""Canonical paths shared by the thesis command-line workflows."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ENTSOE_RAW = DATA / "raw" / "entsoe"
PROCESSED = DATA / "processed"
SCENARIOS = DATA / "scenarios"


def repo_path(value: str) -> Path:
    """Resolve relative CLI paths against the repository root."""
    return ROOT / Path(value).expanduser()
