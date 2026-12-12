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
│   ├── model_io.py            Local input reading and timestamp/file validation
│   ├── model_runtime.py       Backend selection and exact-fit estimator caches
│   ├── model_storage.py       Model and hourly-output persistence
│   ├── model_plotting.py      Reusable rendering and diagnostic plots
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

1. Open [the primary notebook](Python/model/electricity_price_model_thesis_2033_debugged.ipynb). Set `OUTPUT_STORAGE_MODE = 'standard'` in the computational settings cell and run Sections 1–20 in order to fit the historical and scenario models and save the comparison inputs. Sections 21–27 are exploratory.
2. Open [the supplementary notebook](Python/model/electricity_price_model_probabilistic_comparison_2033.ipynb) and run all sections from a fresh kernel. The default `BASELINE_RUN_DIR = None` selects the latest complete compatible primary run, ordered by final manifest modification time. It prints the selected primary and matched historical directories, and reports newer candidates rejected as incomplete or incompatible. To select a run manually, set `BASELINE_RUN_DIR = Path('Python/model/results/price_model_comparison/<run>/quarterly_scenarios_2033/<run>/merit_order_nuclear_profiles/<run>')`. The notebook validates the manifest, feature specification, matching historical predictions and all required scenario exports before fitting.
3. Compare the newly timestamped outputs with the saved thesis results and inspect the associated manifests before interpreting differences.

Documented results remain under `Python/model/results/`. The primary run is `price_model_comparison/20261211T184321Z`, quarterly run `20261211T184353_235149Z`, and final merit-order run `20261211T184608_547351Z`. The supplementary run is `probabilistic_price_comparison/20261211T192057Z`. Saved tables, figures, models and manifests remain together.

The analysis requires the datasets listed above. The supplementary notebook also requires the selected primary run's historical predictions, annual tables, manifest and hourly dispatch exports. Model seeds and direct package versions are fixed, while execution hardware and resolved indirect dependencies can affect numerical reproducibility. Fresh provider downloads can contain revisions, so retain the input snapshots and the manifests associated with each reported run.

## Notebook configuration and supporting modules

The notebooks remain the interface for the complete research. Select the existing `.ethesis` kernel, then use **Restart Kernel and Run All** in VS Code or Jupyter. Both notebooks find their modules when launched from the repository root or `Python/model/`; `ENERGY_THESIS_ROOT` can identify the repository from another location. Keep the four supporting `.py` files alongside the notebooks. Importing them does not start a research run, fit models, read the research datasets, create result directories or draw figures. No external Python file needs to be edited or executed manually.

All research settings remain in the notebooks. Initial cells expose `N_JOBS`, `BLAS_THREADS`, `RANDOM_STATE = 42`, `ALLOW_GPU`, `LOW_MEMORY_MODE`, `FEATURE_DTYPE`, `CACHE_RESULTS`, `OUTPUT_STORAGE_MODE`, figure display/closing, DPI and `FIGURE_FORMATS`. `EXPLORATORY_PLOT_SETTINGS` keeps the extracted diagnostic figure sizes, histogram/density settings, trace length, autocorrelation lags and calibration-bin options visible in the primary notebook. `StudyConfig` retains the historical years, target choices, denominator floor and exploratory model options. Later sections retain the relevant model specifications and hyperparameters, scenario/reference years, capacity pathways, demand-growth rates, coal/nuclear rules, dispatch assumptions, bootstrap settings and significance calculations next to their use. Change those visible settings before running the relevant analysis; the imported helpers receive configuration values explicitly.

In the primary notebook, `RUN_EXPLORATORY_ANALYSES = True` runs Sections 21–27, including earlier regressions, neural-network comparisons and quantile/probability diagnostics. Set it to `False` to skip those sections while retaining their code and the primary analysis. Existing options such as `run_random_forest`, `run_linear_quantiles`, `fast_mode` and `RUN_SHAP` remain in the notebook. Standard storage does not disable calculations or exploratory analyses.

| Module | Responsibility |
| --- | --- |
| `model_io.py` | Schema aliases supplied by the notebook, CSV/Parquet reading, UTC index coercion, source alignment, the technical `ThesisDataLoader` and `PreparedData` container, additional-generation loading, and saved-export reading. Hourly aggregation and target preparation remain fully defined in each notebook and are passed to the loader. |
| `model_runtime.py` | Repository discovery, package-version reporting, CUDA checks, CPU fallback, and exact-fit cache handling. The caller supplies estimator types, workers, dtype, device flag, cache location/namespace and storage policy. |
| `model_storage.py` | Fitted-model saving, historical/scenario export projections, and streamed or buffered annual Parquet writing with compressed CSV fallback. Primary and supplementary exports retain their distinct projection behaviour. |
| `model_plotting.py` | Label formatting and reusable diagnostic rendering. Labels, configuration and figure-finalisation callbacks come from the notebook. |

Methodological implementations remain visible in the notebooks: strictly trailing price normalisation, solar-overlap estimation and correction, feature construction, capacity timing, demand growth, nuclear and coal profiles, merit-order dispatch, renewable curtailment, residual gas, generation-weighted prices, evaluation and statistical inference. Exploratory model specifications, fitting chronology, HAC inference and neural-network investigations also remain visible. Technical implementations are shared only where equivalent; the primary regressor-only backend handling and supplementary classifier handling, cache namespaces and output projections remain explicit differences.

Cache keys retain the original library versions, estimator parameters, backend, target, timestamps, feature order and training values. Existing compatible estimator caches and saved models remain usable. The moved classes are input-loading/result containers; research model and feature classes retain their notebook definitions and serialization identities. `FIT_EVENTS` records the estimator type, training dimensions, backend, cache path and whether each helper call reused or fitted a model. Fits outside that helper, including direct OLS and neural-network investigations, retain their original behaviour. Existing cache files are preserved even when they cannot be loaded; such a fit can be recomputed without replacing that file. Keep the notebooks, supporting modules, input snapshots, environment information and matching output manifests together when reproducing a run.

## Output storage

Both modelling notebooks expose `OUTPUT_STORAGE_MODE` in their initial settings cell. Choose a mode before starting a run. Standard is the default.

| Mode | Saved outputs |
| --- | --- |
| `'minimal'` | All calculated figures, summary tables, evaluation metrics, hypothesis tests, model specifications, input audits and reproducibility information. |
| `'standard'` | Minimal plus fitted model files. The primary also saves the historical predictions and dispatched feature inputs required to run the probabilistic comparison in a separate session. |
| `'full'` | Standard plus complete hourly predictions, generation dispatch audits, intermediate diagnostics and new estimator cache files. The supplementary also saves historical hourly predictions and hourly scenario predictions for `HOURLY_EXPORT_YEARS`. |

Every mode runs the same calculations, including the selected exploratory analyses. Storage mode controls persistence. Figures retain PNG and SVG exports and also save vector PDF versions, and summary tables remain CSV files. Hourly datasets use Parquet with a compressed CSV fallback. Existing outputs belong to their original runs, and new runs use timestamped output directories.

In Standard, the primary saves these comparison inputs at the same paths used by Full:

- `thesis_scenario_analysis/<timestamp>/hourly/matched_historical_price_predictions.parquet`, relative to the quarterly run. It contains the estimated-RestOther specification for 2024 validation and 2025 testing, with `specification`, `split`, `model`, `relative_actual` and `relative_prediction` on a UTC timestamp index.
- `merit_order_nuclear_profiles/<timestamp>/hourly/scenario_dispatch_and_prices_ref_<reference_year>_<year>.parquet`. The 17 annual files cover the 2024 and 2025 references. They contain scenario identifiers, fitting cutoff, solar-overlap coefficient, demand, offshore capacity, training-support flag, dispatched MW for the eight generation features and the XGBoost and Random Forest point predictions.
- The historical `final_feature_order.csv` and `model_parameters.csv`, the final `all_annual_relative_price_scenarios.csv` and `thesis_five_primary_hypotheses.csv`, and the final `audit/analysis_manifest.json`. These summaries and metadata are retained in every mode.

Standard writes a single reduced scenario export per reference/year. Full writes the complete export at that path. The probabilistic notebook reads either schema and continues to use the canonical historical input datasets to reconstruct its fitting sample. Minimal primary runs do not supply the hourly comparison inputs.

To compare the latest complete run, leave `BASELINE_RUN_DIR = None`. To choose a specific run, set it to the final `merit_order_nuclear_profiles/<timestamp>` directory printed by primary Section 20. Both Standard and Full primary runs are accepted, as are the existing December 11 exports. The supplementary output mode can be chosen independently. The manifests record the selected mode and comparison schema version.

All modes may read an existing exact-fit estimator cache. Standard and Minimal create no new cache files. Standard and Full save fitted models in their run directories.

## Scientific figure presentation

`PUBLICATION_STYLE` in each notebook controls manuscript-scale typography, semantic colours, line styles, markers and optional generation-technology hatches. Figures use a white background and 11 pt base text. `FIGURE_FORMATS` defaults to PNG, SVG and PDF; PNG export uses `SAVEFIG_DPI = 300`. Change these presentation settings without altering model or scenario settings.

Historical hourly plots show observations and one estimator per panel, using solid curves. The original blue, orange, green and purple scenario palette is restored; dashed and dotted lines are reserved mainly for thresholds, benchmarks and sparse reference comparisons. Generation stacks use solid colour fills by default. Detailed distribution, sensitivity and comprehensive comparison figures remain available for appendix/reference use. Alternative treatments of Other have separate density, importance and ALE figures. Annual scenario figures separate estimators, seasonal scenario figures separate capacity comparisons, and generation plots distinguish annual TWh from mean hourly demand coverage. Focused heatmaps show the full demand-growth interaction. Conditional price intervals are distinct from confidence intervals, and distribution figures retain their complete range.

These figures consume the intermediate results already calculated in the notebooks and use the existing figure-saving functions and run directories. Restart the kernel and run the notebooks in their normal order to display and export the updated figures.
