from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# This assumes that this script is located at:
# energy_thesis/Python/windoffshore/your_script_name.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]

GENERATION_2025_FILE = (
    PROJECT_ROOT
    / "Data"
    / "processed"
    / "nl_offshore_wind_2025_processed.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "Data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD THE PROCESSED 2025 GENERATION DATA
# ============================================================

if not GENERATION_2025_FILE.exists():
    raise FileNotFoundError(
        "The processed 2025 offshore-wind file was not found:\n"
        f"{GENERATION_2025_FILE}\n\n"
        "Run windoffshore_data_download.py first."
    )

generation = pd.read_parquet(
    GENERATION_2025_FILE
)


# ============================================================
# 3. VALIDATE AND PREPARE THE DATA
# ============================================================

required_columns = {
    "timestamp",
    "offshore_wind_mw",
    "offshore_wind_mwh",
}

missing_columns = required_columns.difference(
    generation.columns
)

if missing_columns:
    raise KeyError(
        "The processed generation file is missing these columns: "
        f"{sorted(missing_columns)}"
    )

# Convert timestamps to timezone-aware Dutch timestamps.
generation["timestamp"] = pd.to_datetime(
    generation["timestamp"],
    utc=True,
).dt.tz_convert("Europe/Amsterdam")

generation["offshore_wind_mw"] = pd.to_numeric(
    generation["offshore_wind_mw"],
    errors="coerce",
)

generation["offshore_wind_mwh"] = pd.to_numeric(
    generation["offshore_wind_mwh"],
    errors="coerce",
)

generation = (
    generation
    .sort_values("timestamp")
    .set_index("timestamp")
)

if generation.index.duplicated().any():
    duplicate_count = generation.index.duplicated().sum()

    raise ValueError(
        f"The dataset contains {duplicate_count} duplicate timestamps."
    )

if generation.empty:
    raise ValueError(
        "The processed 2025 generation dataset is empty."
    )

print("Processed 2025 offshore-wind data loaded successfully.")
print(f"Number of observations: {len(generation):,}")
print(f"First timestamp: {generation.index.min()}")
print(f"Last timestamp: {generation.index.max()}")
print()


# ============================================================
# 9. CREATE 2027 PRODUCTION SCENARIOS
# ============================================================

CURRENT_CAPACITY_MW = 4_747.5

ECOWENDE_CAPACITY_MW = 760
ORANJEWIND_CAPACITY_MW = 760

CAPACITY_2027_ECOWENDE_ONLY_MW = (
    CURRENT_CAPACITY_MW
    + ECOWENDE_CAPACITY_MW
)

CAPACITY_2027_ALL_HKW_MW = (
    CURRENT_CAPACITY_MW
    + ECOWENDE_CAPACITY_MW
    + ORANJEWIND_CAPACITY_MW
)


# ------------------------------------------------------------
# 4 Create a normalized production profile from 2025
# ------------------------------------------------------------

production_profile_2025 = generation.copy()

production_profile_2025["capacity_factor_proxy"] = (
    production_profile_2025["offshore_wind_mw"]
    / CURRENT_CAPACITY_MW
)

negative_count = (
    production_profile_2025["capacity_factor_proxy"] < 0
).sum()

above_one_count = (
    production_profile_2025["capacity_factor_proxy"] > 1
).sum()

print("\nCapacity-factor profile checks")
print("------------------------------")
print(f"Negative observations: {negative_count}")
print(f"Observations above 1.0: {above_one_count}")
print(
    "Maximum observed capacity-factor proxy: "
    f"{production_profile_2025['capacity_factor_proxy'].max():.3f}"
)

if negative_count > 0:
    raise ValueError(
        "Negative offshore-wind production observations found."
    )

if above_one_count > 0:
    print(
        "Warning: some production values exceed the recorded "
        "4,747.5 MW capacity. Check the capacity definition "
        "before continuing."
    )


# ------------------------------------------------------------
# 5 Determine the time interval
# ------------------------------------------------------------

time_differences = (
    production_profile_2025.index.to_series()
    .sort_values()
    .diff()
    .dropna()
)

interval = time_differences.mode().iloc[0]
interval_hours = interval.total_seconds() / 3600

print(f"Time interval: {interval}")
print(f"Interval length in hours: {interval_hours}")


# ------------------------------------------------------------
# 6 Create a synthetic 2027 timestamp index
# ------------------------------------------------------------

timestamps_2027 = pd.date_range(
    start="2027-01-01 00:00",
    end="2028-01-01 00:00",
    freq=interval,
    inclusive="left",
    tz="Europe/Amsterdam",
)

if len(timestamps_2027) != len(production_profile_2025):
    raise ValueError(
        "The 2025 production profile and 2027 timestamp "
        "index do not contain the same number of observations."
    )

scenarios_2027 = pd.DataFrame(
    index=timestamps_2027
)

scenarios_2027.index.name = "timestamp"

# Copy the normalized 2025 pattern by position.
scenarios_2027["capacity_factor_proxy_2025"] = (
    production_profile_2025[
        "capacity_factor_proxy"
    ].to_numpy()
)


# ------------------------------------------------------------
# 7 Estimate production from the existing fleet
# ------------------------------------------------------------

scenarios_2027["existing_fleet_mw"] = (
    scenarios_2027["capacity_factor_proxy_2025"]
    * CURRENT_CAPACITY_MW
)

scenarios_2027["existing_fleet_mwh"] = (
    scenarios_2027["existing_fleet_mw"]
    * interval_hours
)


# ------------------------------------------------------------
# 8 Estimate Ecowende production
# ------------------------------------------------------------

scenarios_2027["ecowende_mw"] = (
    scenarios_2027["capacity_factor_proxy_2025"]
    * ECOWENDE_CAPACITY_MW
)

scenarios_2027["ecowende_mwh"] = (
    scenarios_2027["ecowende_mw"]
    * interval_hours
)


# ------------------------------------------------------------
# 9 Estimate hypothetical OranjeWind production
# ------------------------------------------------------------

scenarios_2027["oranjewind_mw"] = (
    scenarios_2027["capacity_factor_proxy_2025"]
    * ORANJEWIND_CAPACITY_MW
)

scenarios_2027["oranjewind_mwh"] = (
    scenarios_2027["oranjewind_mw"]
    * interval_hours
)


# ------------------------------------------------------------
# 10 Calculate total national offshore production scenarios
# ------------------------------------------------------------

# Scenario 1:
# Existing fleet plus Ecowende.
scenarios_2027["national_ecowende_scenario_mw"] = (
    scenarios_2027["existing_fleet_mw"]
    + scenarios_2027["ecowende_mw"]
)

scenarios_2027["national_ecowende_scenario_mwh"] = (
    scenarios_2027["national_ecowende_scenario_mw"]
    * interval_hours
)

# Scenario 2:
# Existing fleet plus both Hollandse Kust West parks.
scenarios_2027["national_all_hkw_scenario_mw"] = (
    scenarios_2027["existing_fleet_mw"]
    + scenarios_2027["ecowende_mw"]
    + scenarios_2027["oranjewind_mw"]
)

scenarios_2027["national_all_hkw_scenario_mwh"] = (
    scenarios_2027["national_all_hkw_scenario_mw"]
    * interval_hours
)


# ------------------------------------------------------------
# 11 Calculate annual generation
# ------------------------------------------------------------

scenario_summary = pd.DataFrame(
    [
        {
            "scenario": "Actual Dutch offshore 2025",
            "capacity_mw": CURRENT_CAPACITY_MW,
            "estimated_generation_twh": (
                production_profile_2025[
                    "offshore_wind_mwh"
                ].sum()
                / 1_000_000
            ),
        },
        {
            "scenario": "Ecowende alone in 2027",
            "capacity_mw": ECOWENDE_CAPACITY_MW,
            "estimated_generation_twh": (
                scenarios_2027["ecowende_mwh"].sum()
                / 1_000_000
            ),
        },
        {
            "scenario": "Existing fleet + Ecowende in 2027",
            "capacity_mw": CAPACITY_2027_ECOWENDE_ONLY_MW,
            "estimated_generation_twh": (
                scenarios_2027[
                    "national_ecowende_scenario_mwh"
                ].sum()
                / 1_000_000
            ),
        },
        {
            "scenario": "Ecowende + OranjeWind alone",
            "capacity_mw": (
                ECOWENDE_CAPACITY_MW
                + ORANJEWIND_CAPACITY_MW
            ),
            "estimated_generation_twh": (
                scenarios_2027["ecowende_mwh"].sum()
                + scenarios_2027["oranjewind_mwh"].sum()
            )
            / 1_000_000,
        },
        {
            "scenario": "Existing fleet + all HKW in 2027",
            "capacity_mw": CAPACITY_2027_ALL_HKW_MW,
            "estimated_generation_twh": (
                scenarios_2027[
                    "national_all_hkw_scenario_mwh"
                ].sum()
                / 1_000_000
            ),
        },
    ]
)

scenario_summary["estimated_generation_twh"] = (
    scenario_summary["estimated_generation_twh"].round(3)
)

print("\n2027 production scenarios")
print("-------------------------")
print(scenario_summary.to_string(index=False))


# ------------------------------------------------------------
# 9.9 Save the results
# ------------------------------------------------------------

TIMESERIES_2027_FILE = (
    PROJECT_ROOT
    / "Data"
    / "processed"
    / "offshore_wind_scenarios_2027.parquet"
)

SUMMARY_2027_FILE = (
    PROJECT_ROOT
    / "Data"
    / "processed"
    / "offshore_wind_scenario_summary_2027.parquet"
)

scenarios_2027.reset_index().to_parquet(
    TIMESERIES_2027_FILE,
    index=False,
)

scenario_summary.to_parquet(
    SUMMARY_2027_FILE,
    index=False,
)

print(f"\n2027 time series saved to:\n{TIMESERIES_2027_FILE}")
print(f"\n2027 summary saved to:\n{SUMMARY_2027_FILE}")

#Visualisations
# ============================================================
# 12. VISUALISE THE 2027 PRODUCTION SCENARIOS
# ============================================================

FIGURES_DIR = PROJECT_ROOT / "Figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SCENARIO_FIGURE_FILE = (
    FIGURES_DIR
    / "offshore_wind_production_scenarios_2027.png"
)


# ------------------------------------------------------------
# 12.1 Convert quarter-hourly energy to daily GWh
# ------------------------------------------------------------

daily_scenarios_gwh = (
    scenarios_2027[
        [
            "existing_fleet_mwh",
            "national_ecowende_scenario_mwh",
            "national_all_hkw_scenario_mwh",
        ]
    ]
    .resample("D")
    .sum(min_count=1)
    .div(1_000)
)

daily_scenarios_gwh = daily_scenarios_gwh.rename(
    columns={
        "existing_fleet_mwh": (
            "Existing fleet (4,747.5 MW)"
        ),
        "national_ecowende_scenario_mwh": (
            "Existing fleet + Ecowende (5,507.5 MW)"
        ),
        "national_all_hkw_scenario_mwh": (
            "Existing fleet + all HKW (6,267.5 MW)"
        ),
    }
)


# ------------------------------------------------------------
# 12.2 Calculate annual scenario totals
# ------------------------------------------------------------

annual_scenarios_twh = pd.Series(
    {
        "Existing fleet": (
            scenarios_2027["existing_fleet_mwh"].sum()
            / 1_000_000
        ),
        "Existing + Ecowende": (
            scenarios_2027[
                "national_ecowende_scenario_mwh"
            ].sum()
            / 1_000_000
        ),
        "Existing + all HKW": (
            scenarios_2027[
                "national_all_hkw_scenario_mwh"
            ].sum()
            / 1_000_000
        ),
    }
)


# ------------------------------------------------------------
# 12.3 Create the figure
# ------------------------------------------------------------

fig, axes = plt.subplots(
    nrows=2,
    ncols=1,
    figsize=(14, 11),
    gridspec_kw={
        "height_ratios": [2, 1],
    },
)


# ------------------------------------------------------------
# 12.4 Daily generation line chart
# ------------------------------------------------------------

daily_scenarios_gwh.plot(
    ax=axes[0],
    linewidth=1,
    color=[
        "#6C757D",
        "#168AAD",
        "#0B4F6C",
    ],
)

axes[0].set_title(
    "Estimated daily Dutch offshore-wind production in 2027"
)

axes[0].set_ylabel(
    "Daily generation (GWh)"
)

axes[0].set_xlabel("")

axes[0].grid(
    axis="both",
    alpha=0.25,
)

axes[0].legend(
    title="Capacity scenario",
    loc="upper right",
)


# ------------------------------------------------------------
# 12.5 Annual production bar chart
# ------------------------------------------------------------

bars = axes[1].bar(
    annual_scenarios_twh.index,
    annual_scenarios_twh.values,
    color=[
        "#6C757D",
        "#168AAD",
        "#0B4F6C",
    ],
)

axes[1].set_title(
    "Estimated annual offshore-wind production by scenario"
)

axes[1].set_ylabel(
    "Annual generation (TWh)"
)

axes[1].set_xlabel("")

axes[1].grid(
    axis="y",
    alpha=0.25,
)

# Start the vertical axis at zero for an honest comparison.
axes[1].set_ylim(
    bottom=0,
    top=annual_scenarios_twh.max() * 1.18,
)

# Place the exact TWh value above each bar.
for bar, value in zip(
    bars,
    annual_scenarios_twh.values,
):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f} TWh",
        ha="center",
        va="bottom",
        fontsize=10,
    )


# ------------------------------------------------------------
# 12.6 Add a methodological note
# ------------------------------------------------------------

fig.text(
    0.5,
    0.01,
    (
        "Scenario estimates use the observed 2025 Dutch "
        "offshore-wind production profile as a proxy for "
        "2027 wind conditions."
    ),
    ha="center",
    fontsize=9,
    color="#555555",
)

fig.tight_layout(
    rect=[0, 0.035, 1, 1]
)

fig.savefig(
    SCENARIO_FIGURE_FILE,
    dpi=300,
    bbox_inches="tight",
)

print(
    "\n2027 scenario visualisation saved to:"
    f"\n{SCENARIO_FIGURE_FILE}"
)

plt.show()