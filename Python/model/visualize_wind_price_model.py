"""Create thesis figures from the fitted 2025 regression and 2027 scenario.

Run after train_wind_price_model_2025.py and predict_prices_2027.py:
    python -m pip install pandas pyarrow numpy matplotlib
    python visualize_wind_price_model.py

Default inputs are the earlier scripts' outputs in data/model/. Use --help
to override paths or save both PNG and vector PDF versions.
"""

from __future__ import annotations

import argparse
import calendar
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Works in WSL/servers without a display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ZONE = "Europe/Amsterdam"
COLOR_ACTUAL = "#146C94"
COLOR_FIT = "#E07A2F"
COLOR_SCENARIO = "#5A3D9A"


def load_frame(path: Path, needed: set[str], year: int) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{path} needs a timezone-aware DatetimeIndex")
    missing = needed.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    frame = frame.copy()
    frame.index = frame.index.tz_convert("UTC")
    if frame.index.has_duplicates:
        raise ValueError(f"{path} contains duplicate delivery hours")
    frame = frame.sort_index()
    frame = frame.loc[frame.index.tz_convert(ZONE).year == year]
    if frame.empty:
        raise ValueError(f"No Dutch-local {year} hours in {path}")
    for name in needed:
        if frame[name].isna().any():
            raise ValueError(f"Missing values in {path}: {name}")
    return frame


def save_figure(fig: plt.Figure, out: Path, name: str, fmt: str) -> None:
    suffixes = ("png", "pdf") if fmt == "both" else (fmt,)
    for suffix in suffixes:
        path = out / f"{name}.{suffix}"
        fig.savefig(path, dpi=250 if suffix == "png" else None,
                    facecolor="white", bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def model_line(model: dict, wind_mw: np.ndarray | pd.Series) -> np.ndarray:
    return model["intercept_eur_mwh"] + model["slope_eur_mwh_per_gw"] * np.asarray(wind_mw) / 1000


def figure_relationship(hist: pd.DataFrame, future: pd.DataFrame, model: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    ax.set_facecolor("#F8FAFC")
    density = ax.hexbin(hist.offshore_wind_mw / 1000, hist.price_eur_mwh,
                        gridsize=55, mincnt=1, bins="log", cmap="Blues", linewidths=0)
    fig.colorbar(density, ax=ax, label="2025 hours per hexagon (log colour scale)")
    lo, hi = model["wind_min_mw"], model["wind_max_mw"]
    within = np.linspace(lo, hi, 200)
    ax.plot(within / 1000, model_line(model, within), color=COLOR_FIT, lw=2.5,
            label="2025 fitted relationship")
    future_lo, future_hi = future.offshore_wind_mw.min(), future.offshore_wind_mw.max()
    if future_lo < lo:
        x = np.linspace(future_lo, lo, 50)
        ax.plot(x / 1000, model_line(model, x), ls="--", lw=2, color=COLOR_SCENARIO,
                label="2027 extrapolation")
    if future_hi > hi:
        x = np.linspace(hi, future_hi, 50)
        ax.plot(x / 1000, model_line(model, x), ls="--", lw=2, color=COLOR_SCENARIO,
                label="2027 extrapolation" if future_lo >= lo else None)
    ax.set(title="Observed 2025 wind and Dutch day-ahead prices",
           xlabel="Actual offshore wind generation (GW)", ylabel="Price (€/MWh)")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def monthly_means(frame: pd.DataFrame, fields: list[str], year: int) -> pd.DataFrame:
    local_month = frame.index.tz_convert(ZONE).month
    means = frame[fields].groupby(local_month).mean().reindex(range(1, 13))
    counts = frame[fields[0]].groupby(local_month).count().reindex(range(1, 13), fill_value=0)
    for month in range(1, 13):
        next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
        start = pd.Timestamp(year=year, month=month, day=1, tz=ZONE)
        end = pd.Timestamp(year=next_year, month=next_month, day=1, tz=ZONE)
        expected = int((end.tz_convert("UTC") - start.tz_convert("UTC")) / pd.Timedelta(hours=1))
        if counts.loc[month] < expected * 0.9:
            means.loc[month] = np.nan
            print(f"Excluded {calendar.month_abbr[month]} {year} monthly mean: "
                  f"only {counts.loc[month]}/{expected} hours")
    return means


def figure_monthly(hist: pd.DataFrame, future: pd.DataFrame, model: dict) -> plt.Figure:
    history = hist.copy()
    history["fitted_2025"] = model_line(model, history.offshore_wind_mw)
    old = monthly_means(history, ["price_eur_mwh", "fitted_2025"], 2025)
    new = monthly_means(future, ["predicted_price_eur_mwh"], 2027)
    if old.price_eur_mwh.notna().sum() == 0 or new.predicted_price_eur_mwh.notna().sum() == 0:
        raise ValueError("No months have enough data for a fair monthly comparison")
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    months = np.arange(1, 13)
    ax.plot(months, old.price_eur_mwh, "o-", lw=2.2, color=COLOR_ACTUAL,
            label="2025 observed price")
    ax.plot(months, old.fitted_2025, "o--", lw=1.8, color=COLOR_FIT,
            label="2025 regression fitted value")
    ax.plot(months, new.predicted_price_eur_mwh, "o-", lw=2.2, color=COLOR_SCENARIO,
            label="2027 scenario price")
    ax.set(xlim=(0.7, 12.3), xticks=months,
           xticklabels=[calendar.month_abbr[m] for m in months],
           xlabel="Dutch delivery month", ylabel="Mean price (€/MWh)",
           title="Monthly prices: observed 2025 and modelled 2027")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def figure_2027_timeline(future: pd.DataFrame) -> plt.Figure:
    local = future.copy()
    local.index = local.index.tz_convert(ZONE)
    daily = local.resample("D").agg(
        mean_price=("predicted_price_eur_mwh", "mean"),
        fraction_extrapolated=("outside_2025_wind_range", "mean"),
        hours=("predicted_price_eur_mwh", "count"),
    )
    daily = daily.loc[daily.hours >= 18]
    if daily.empty:
        raise ValueError("No days with at least 18 predicted hours")
    fig, (ax, below) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                    gridspec_kw={"height_ratios": [2.4, 1]})
    ax.plot(daily.index, daily.mean_price, lw=1.15, color=COLOR_SCENARIO)
    ax.set(ylabel="Mean price (€/MWh)", title="2027 scenario across the year")
    ax.grid(axis="y", alpha=0.25)
    below.fill_between(daily.index, 100 * daily.fraction_extrapolated,
                       color=COLOR_FIT, alpha=0.75)
    below.set(ylabel="Outside 2025\nwind range (%)", xlabel="Dutch delivery date", ylim=(0, 100))
    below.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def figure_residuals(hist: pd.DataFrame, model: dict) -> plt.Figure:
    work = hist.copy()
    work["wind_gw"] = work.offshore_wind_mw / 1000
    work["residual"] = work.price_eur_mwh - model_line(model, work.offshore_wind_mw)
    # Equal-frequency bins show where the line systematically misses prices.
    work["bin"] = pd.qcut(work.wind_gw, q=18, duplicates="drop")
    by_bin = work.groupby("bin", observed=True).agg(
        wind_gw=("wind_gw", "mean"), mean_residual=("residual", "mean"),
        p10=("residual", lambda x: x.quantile(0.10)),
        p90=("residual", lambda x: x.quantile(0.90)),
    )
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.axhline(0, color="#334155", lw=1)
    ax.fill_between(by_bin.wind_gw, by_bin.p10, by_bin.p90,
                    color=COLOR_ACTUAL, alpha=0.15, label="10th–90th percentile")
    ax.plot(by_bin.wind_gw, by_bin.mean_residual, "o-", color=COLOR_ACTUAL,
            label="Mean model error")
    ax.set(title="Where the 2025 linear model misses observed prices",
           xlabel="Actual offshore wind generation (GW)",
           ylabel="Observed minus fitted price (€/MWh)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--historical", type=Path, default=Path("data/model/wind_price_hourly_2025.parquet"))
    parser.add_argument("--model", type=Path, default=Path("data/model/wind_price_model_2025.json"))
    parser.add_argument("--scenario", type=Path, default=Path("data/model/wind_price_scenario_2027.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/model/figures"))
    parser.add_argument("--format", choices=("png", "pdf", "both"), default="png")
    args = parser.parse_args()

    historical = load_frame(args.historical, {"offshore_wind_mw", "price_eur_mwh"}, 2025)
    scenario = load_frame(args.scenario,
                          {"offshore_wind_mw", "predicted_price_eur_mwh", "outside_2025_wind_range"}, 2027)
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if model.get("model") != "linear_regression_observed_wind_vs_day_ahead_price":
        raise ValueError("Expected the JSON output from train_wind_price_model_2025.py")
    if not np.allclose(model_line(model, scenario.offshore_wind_mw),
                       scenario.predicted_price_eur_mwh.to_numpy(), rtol=1e-8, atol=1e-6):
        raise ValueError("2027 scenario does not match the supplied regression model")
    expected_outside = ((scenario.offshore_wind_mw < model["wind_min_mw"])
                        | (scenario.offshore_wind_mw > model["wind_max_mw"]))
    if not np.array_equal(expected_outside.to_numpy(), scenario.outside_2025_wind_range.to_numpy()):
        raise ValueError("2027 extrapolation flags do not match the supplied model")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_figure(figure_relationship(historical, scenario, model), args.output_dir,
                "01_2025_wind_price_relationship", args.format)
    save_figure(figure_monthly(historical, scenario, model), args.output_dir,
                "02_monthly_2025_observed_vs_2027_scenario", args.format)
    save_figure(figure_2027_timeline(scenario), args.output_dir,
                "03_2027_scenario_and_extrapolation", args.format)
    save_figure(figure_residuals(historical, model), args.output_dir,
                "04_2025_model_errors", args.format)
    print("2027 prices are illustrative outputs of the 2025 relationship, not observed market prices.")


if __name__ == "__main__":
    main()
