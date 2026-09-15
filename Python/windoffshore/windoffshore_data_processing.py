from pathlib import Path

import pandas as pd

'''The limitation is important: the calculation assumes every Dutch offshore park experiences the same normalized wind-production profile. That is acceptable as your first capacity-scaled baseline, but it is not yet a location-specific prediction. The later improvement is to use offshore wind-speed data and the relevant turbine power curve.'''


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REFERENCE_FILE = (
    PROJECT_ROOT
    / "Data"
    / "reference"
    / "wind_parks.csv"
)

GENERATION_FILE = (
    PROJECT_ROOT
    / "Data"
    / "processed"
    / "nl_offshore_wind_2025_processed.parquet"
)

WIND_PARKS_PARQUET = (
    PROJECT_ROOT
    / "Data"
    / "processed"
    / "wind_parks.parquet"
)

SCENARIO_FILE = (
    PROJECT_ROOT
    / "Data"
    / "processed"
    / "wind_park_scenarios.parquet"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

wind_parks = pd.read_csv(
    REFERENCE_FILE,
    parse_dates=[
        "operational_from",
        "full_operation_expected",
    ],
)

generation = pd.read_parquet(GENERATION_FILE)

generation["timestamp"] = pd.to_datetime(
    generation["timestamp"],
    utc=True,
).dt.tz_convert("Europe/Amsterdam")

generation = (
    generation
    .sort_values("timestamp")
    .set_index("timestamp")
)


# ============================================================
# 3. VALIDATE THE REFERENCE DATA
# ============================================================

existing_parks = wind_parks.loc[
    wind_parks["status"] == "operational"
].copy()

existing_capacity_mw = (
    existing_parks["grid_capacity_mw"].sum()
)

expected_existing_capacity_mw = 4_747.5

if not abs(
    existing_capacity_mw - expected_existing_capacity_mw
) < 0.01:
    raise ValueError(
        "Existing wind-farm capacity does not equal "
        f"{expected_existing_capacity_mw:,.1f} MW. "
        f"Calculated value: {existing_capacity_mw:,.1f} MW."
    )

if generation["offshore_wind_mwh"].isna().any():
    missing_count = (
        generation["offshore_wind_mwh"].isna().sum()
    )

    raise ValueError(
        f"The generation data contains {missing_count} "
        "missing energy observations."
    )

wind_parks.to_parquet(
    WIND_PARKS_PARQUET,
    index=False,
)


# ============================================================
# 4. CALCULATE THE OBSERVED NATIONAL PRODUCTION PROFILE
# ============================================================

total_nl_offshore_2025_mwh = (
    generation["offshore_wind_mwh"].sum()
)

total_nl_offshore_2025_twh = (
    total_nl_offshore_2025_mwh / 1_000_000
)

# Estimate the generation produced per MW of existing capacity
# during each 15-minute interval.
generation["generation_per_installed_mw_mwh"] = (
    generation["offshore_wind_mwh"]
    / existing_capacity_mw
)

# National offshore capacity-factor proxy.
generation["offshore_capacity_factor_proxy"] = (
    generation["offshore_wind_mw"]
    / existing_capacity_mw
)

print(
    f"Existing offshore capacity: "
    f"{existing_capacity_mw:,.1f} MW"
)

print(
    f"Actual Dutch offshore-wind generation in 2025: "
    f"{total_nl_offshore_2025_twh:.3f} TWh"
)

print(
    f"Maximum national capacity-factor proxy: "
    f"{generation['offshore_capacity_factor_proxy'].max():.3f}"
)


# ============================================================
# 5. FUNCTION FOR ESTIMATING PARK PRODUCTION
# ============================================================

def estimate_park_generation(
    park_id: str,
    active_from_month_day: str | None = None,
) -> pd.DataFrame:
    """
    Estimate the production of a wind park using the observed
    2025 Dutch offshore-wind production profile.

    Parameters
    ----------
    park_id:
        Park identifier from wind_parks.csv.

    active_from_month_day:
        Optional starting month and day in MM-DD format.
        For example, "07-06" means that the park is assumed
        to operate from 6 July onward.

    Returns
    -------
    pandas.DataFrame
        Estimated 15-minute generation for the selected park.
    """

    park_rows = wind_parks.loc[
        wind_parks["park_id"] == park_id
    ]

    if park_rows.empty:
        raise KeyError(
            f"Park '{park_id}' was not found."
        )

    park = park_rows.iloc[0]
    grid_capacity_mw = park["grid_capacity_mw"]

    if pd.isna(grid_capacity_mw):
        raise ValueError(
            f"No grid capacity is available for {park_id}."
        )

    scenario = generation[
        [
            "generation_per_installed_mw_mwh",
            "offshore_capacity_factor_proxy",
        ]
    ].copy()

    scenario["park_id"] = park_id
    scenario["park_name"] = park["park_name"]
    scenario["grid_capacity_mw"] = grid_capacity_mw

    scenario["estimated_generation_mwh"] = (
        scenario["generation_per_installed_mw_mwh"]
        * grid_capacity_mw
    )

    scenario["estimated_power_mw"] = (
        scenario["offshore_capacity_factor_proxy"]
        * grid_capacity_mw
    )

    if active_from_month_day is not None:
        start_month, start_day = map(
            int,
            active_from_month_day.split("-"),
        )

        active_from = pd.Timestamp(
            year=2025,
            month=start_month,
            day=start_day,
            tz="Europe/Amsterdam",
        )

        inactive_mask = scenario.index < active_from

        scenario.loc[
            inactive_mask,
            [
                "estimated_generation_mwh",
                "estimated_power_mw",
            ],
        ] = 0.0

    return scenario.reset_index()


# ============================================================
# 6. ESTIMATE HOLLANDSE KUST NOORD IN 2025
# ============================================================

hkn_scenario = estimate_park_generation(
    park_id="hollandse_kust_noord"
)

hkn_2025_mwh = (
    hkn_scenario["estimated_generation_mwh"].sum()
)

hkn_2025_twh = hkn_2025_mwh / 1_000_000

hkn_share_pct = (
    hkn_2025_mwh
    / total_nl_offshore_2025_mwh
    * 100
)

print("\nHollandse Kust Noord estimate")
print("----------------------------")
print(f"Estimated 2025 generation: {hkn_2025_twh:.3f} TWh")
print(f"Estimated share of Dutch offshore generation: {hkn_share_pct:.2f}%")


# ============================================================
# 7. ESTIMATE ECOWENDE SCENARIOS
# ============================================================

# Scenario A: Ecowende operates for the entire year.
ecowende_full_year = estimate_park_generation(
    park_id="ecowende"
)

# Scenario B: Ecowende operates from 6 July onward.
#
# The 2025 weather and generation profile is used as a proxy
# for the equivalent period in 2026.
ecowende_partial_year = estimate_park_generation(
    park_id="ecowende",
    active_from_month_day="07-06",
)

ecowende_full_year_twh = (
    ecowende_full_year["estimated_generation_mwh"].sum()
    / 1_000_000
)

ecowende_partial_year_twh = (
    ecowende_partial_year["estimated_generation_mwh"].sum()
    / 1_000_000
)

print("\nEcowende estimates")
print("------------------")
print(
    f"Estimated full-year production: "
    f"{ecowende_full_year_twh:.3f} TWh"
)
print(
    f"Estimated production from 6 July onward: "
    f"{ecowende_partial_year_twh:.3f} TWh"
)


# ============================================================
# 8. SAVE THE SCENARIO DATA
# ============================================================

hkn_scenario["scenario"] = "HKN estimated 2025"
ecowende_full_year["scenario"] = "Ecowende full year"
ecowende_partial_year["scenario"] = "Ecowende from 6 July"

scenario_results = pd.concat(
    [
        hkn_scenario,
        ecowende_full_year,
        ecowende_partial_year,
    ],
    ignore_index=True,
)

scenario_results.to_parquet(
    SCENARIO_FILE,
    index=False,
)

print(f"\nScenario time series saved to:\n{SCENARIO_FILE}")