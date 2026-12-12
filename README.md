# A Light Breeze

This repository investigates how Dutch offshore wind expansion and electricity demand growth affect hourly relative day-ahead prices and the domestic electricity generation balance. It combines historical model evaluation with conditional scenarios for 2026–2033.

The primary analysis compares Ridge regression, Random Forest and XGBoost using hourly observations from 2020–2025. It selects model specifications using 2024, evaluates them on 2025, and refits through 2025 for forward scenarios. The relative-price target divides each price by a strictly preceding 720-hour reference price and subtracts one. The primary specification uses an exponentially weighted reference and estimates the overlap between reported Other generation and NED solar within each fitting period.

Scenarios combine quarterly offshore capacity pathways with annual demand growth assumptions. A domestic generation accounting rule applies coal retirement, nuclear availability profiles and reverse merit-order reductions, then assigns residual demand to gas. Outputs include relative-price distributions, offshore-generation-weighted prices, simulated renewable curtailment and gas capacity exceedances. The supplementary analysis estimates conditional price quantiles and low-price probabilities using the corresponding primary dispatch exports.

## Layout

```text
data/
├── raw/
│   ├── entsoe/                 Parsed ENTSO-E snapshots and request caches
│   └── ned/solar_exports/      Annual NED portal files retained as supplied
├── processed/                 Canonical historical inputs and NED diagnostics
└── scenarios/                 Quarterly capacity pathways and 2028 benchmark
Python/
├── download/                  ENTSO-E acquisition
├── preprocessing/             Offline historical and scenario preparation
├── model/                     Primary and supplementary notebooks
│   └── results/               Documented thesis runs and model caches
└── thesis_paths.py            Shared command-line paths
```

## Setup

On Linux, WSL or macOS, run this from the repository root:

```sh
bash setup.sh
```

The script uses the exact Python version in `.python-version` (3.11.8). It reuses an existing compatible `.ethesis`, creates it from a matching local Python, or uses uv to install the pinned interpreter if needed. If uv is also missing, the script uses `curl` to bootstrap it in a temporary directory. The script installs [requirements.txt](requirements.txt) with pip and registers the **Energy thesis (Python 3.11.8)** Jupyter kernel inside `.ethesis`.

If you already created `.ethesis` with that Python version, you can also install the packages directly with `.ethesis/bin/python -m pip install -r requirements.txt`. Launch JupyterLab with `.ethesis/bin/python -m jupyterlab`, or select the `.ethesis/bin/python` interpreter in VS Code. Supply the datasets and credentials described below separately.

The shell examples below start in the repository root. Script defaults use the script location to find the repository. Relative CLI path overrides resolve relative to the repository root. Notebook kernels find the root from their working directory or the `ENERGY_THESIS_ROOT` environment variable.

## Inputs and acquisition

The notebooks read these five files from `data/processed/`:

- `entsoe_nl_day_ahead_prices_2016_2025_hourly.parquet`
- `entsoe_nl_generation_by_type_2016_2025_native.parquet`
- `entsoe_nl_actual_load_2016_2025_processed.parquet`
- `entsoe_nl_installed_capacity_by_type_2016_2025_processed.parquet`
- `ned_nl_actual_solar_2017_2025_processed.parquet`

All historical inputs use timezone-aware UTC interval-start timestamps. Calendar features and historical year boundaries use Europe/Amsterdam time.

| Input | Schema and units |
| --- | --- |
| Day-ahead prices | Hourly `price_eur_mwh` in EUR/MWh. Negative prices are retained. The native companion file includes `interval_minutes`. |
| Generation by type | Native technology columns such as `wind_offshore_mw`, `fossil_gas_mw` and `other_mw` in MW, plus `total_generation_mw`. |
| Actual load | Native `actual_load_mw` in MW. |
| Installed capacity | Annual `capacity_year_local` and technology columns ending in `_capacity_mw`. |
| NED solar | Hourly `solar_mw` in MW, indexed by `timestamp`. The source files report generation in kW and interval energy in kWh. |

The modelling notebooks align the inputs to hourly UTC timestamps and replace the ENTSO-E solar feature with NED solar. The final generation preparation retains partial hours with available observations and leaves entirely missing hours missing. Generation features are divided by demand.

Capacity assumptions are supplied under `data/scenarios/`. The quarterly pathways come from the combined table or the individual pathway files in `offshore_capacity_scenarios/`. The separate `offshore_wind_capacity_2028_summary.parquet` supplies the 2028 benchmark. Preserve the CSVs, park-event ledger and accompanying source notes.

Quarterly pathway tables identify `scenario`, `year`, `quarter` and a UTC quarter-start `timestamp`, with usable capacity in `capacity_mw` and nameplate capacity in `nameplate_capacity_mw`. The models apply usable capacity as an hourly step function. The benchmark supplies a separate fixed 2028 capacity.

ENTSO-E acquisition uses the Transparency Platform for Dutch day-ahead prices, actual generation by production type, actual total load and annual installed generation capacity. The downloaders request 2016–2025 by default. [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)

The retained snapshots are the starting point for reproducing the thesis. To acquire a fresh ENTSO-E snapshot, enter your existing key in the `API_KEY = ""` line in each ENTSO-E downloader you use. Keep any script containing a key private. If the inline string is empty, the downloaders try `ENTSOE_API_KEY` in `.env.downloads` and then the environment variable of the same name.

The two download scripts write the same Parquet filenames and schema as the preprocessing workflow. Use fresh directories to keep historical snapshots intact. The context script defaults to the two required Dutch series.

```sh
.ethesis/bin/python Python/download/download_nl_generation_and_prices_2016_2025.py \
  --raw-dir data/staging/entsoe --processed-dir data/staging/processed
.ethesis/bin/python Python/download/download_nl_context_data_2016_2025.py \
  --groups core --raw-dir data/staging/entsoe --processed-dir data/staging/processed
```

The thesis uses annual hourly solar files downloaded manually from the Nationaal Energie Dashboard portal. The retained exports are in `data/raw/ned/solar_exports/`. The preprocessing notebook builds the 2017–2025 model input from these files and uses the partial 2026 export for coverage diagnostics. [NED solar portal](https://ned.nl/nl/dataportaal/energie-productie/elektriciteit/zonne-energie)

## Offline preprocessing

To regenerate the processed inputs from the retained raw snapshots into a fresh directory, run:

```sh
.ethesis/bin/python Python/preprocessing/prepare_entsoe.py \
  --output-dir data/staging/rebuilt/processed
.ethesis/bin/python Python/preprocessing/rebuild_capacity.py \
  --output-dir data/staging/rebuilt/scenarios
```

Open [the solar preprocessing notebook](Python/preprocessing/ned_solar_inspection_and_entsoe_format.ipynb) and run its cells with the annual portal exports selected. To rebuild separately, set `ENERGY_THESIS_PREPROCESS_OUTPUT=data/staging/rebuilt/processed` before starting the kernel. By default the notebook checks and reuses matching existing Parquets and writes missing outputs under `data/processed/`. The diagnostics are under `ned_diagnostics/`. ENTSO-E preprocessing uses the parsed raw snapshots, preserves the native generation grid, and aggregates the prices to hourly delivery intervals. The optional hourly generation file supports the primary notebook’s exploratory source diagnostics.

The modelling notebooks load the canonical `data/processed/` and `data/scenarios/` paths. The staging commands create separate files for validation. To reproduce from rebuilt inputs in a separate workspace, place the validated historical Parquets under `data/processed/`, the quarterly tables under `data/scenarios/offshore_capacity_scenarios/` and the supplied 2028 benchmark under `data/scenarios/`.

## Analysis execution order

1. Open [the primary notebook](Python/model/electricity_price_model_thesis_2033_debugged.ipynb). Run Sections 1–20 in order with `SAVE_PREDICTIONS=True` to fit the historical and scenario models and save the matched hourly exports. Sections 21–27 are exploratory.
2. Open [the supplementary notebook](Python/model/electricity_price_model_probabilistic_comparison_2033.ipynb). Its default `BASELINE_RUN_DIR` points to the thesis run below. To analyse a newly reproduced primary run, set it to that run’s final `merit_order_nuclear_profiles/<timestamp>` directory and run all supplementary sections. The notebook verifies the matching historical directory and scenario exports before fitting.
3. Compare the newly timestamped outputs with the saved thesis results and inspect the associated manifests before interpreting differences.

Documented results remain under `Python/model/results/`. The primary run is `price_model_comparison/20261211T184321Z`, quarterly run `20261211T184353_235149Z`, and final merit-order run `20261211T184608_547351Z`. The supplementary run is `probabilistic_price_comparison/20261211T192057Z`. Saved tables, figures, models and manifests remain together.

The analysis requires the datasets listed above. The supplementary notebook also requires the selected primary run's historical predictions, annual tables, manifest and hourly dispatch exports. Model seeds and direct package versions are fixed, while execution hardware and resolved indirect dependencies can affect numerical reproducibility. Fresh provider downloads can contain revisions, so retain the input snapshots and the manifests associated with each reported run.
