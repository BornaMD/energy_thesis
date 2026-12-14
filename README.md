# A Light Breeze

This repository accompanies a master’s thesis by **Borná Michaël Djavdan** at the Jheronimus Academy of Data Science (JADS). The MSc in Data Science in Business and Entrepreneurship is a joint degree programme of Tilburg University and Eindhoven University of Technology.

This repository investigates how Dutch offshore wind expansion and electricity demand growth affect hourly relative day-ahead prices and the domestic electricity generation balance. It combines historical model evaluation with conditional scenarios for 2026–2033.

## Quick start

1. Run the setup script for your platform from the repository root.

   - **Linux, macOS, or Windows with WSL:** run `bash setup.sh` in Bash.
   - **Native Windows:** run `.\setup.ps1` in PowerShell.

   Open the repository in VS Code or JupyterLab, select the **Energy thesis (Python 3.11.8)** kernel, and verify the supplied inputs. [Setup](#setup) · [Input verification](#verifying-input-data-against-the-reference-snapshot)

2. Open [`electricity_price_model_thesis_2033.ipynb`](Python/model/electricity_price_model_thesis_2033.ipynb). For a complete Standard run, keep `OUTPUT_STORAGE_MODE = 'standard'` and `RUN_ADDITIONAL_ANALYSES = True`. Leave `ALLOW_GPU = True` in both notebooks. XGBoost falls back to CPU automatically when CUDA is unavailable. Use **Restart Kernel and Run All** and **wait for the primary notebook to finish entirely** before starting the supplementary notebook.
3. Open [`electricity_price_model_probabilistic_comparison_2033.ipynb`](Python/model/electricity_price_model_probabilistic_comparison_2033.ipynb) in a fresh kernel. Leave `BASELINE_RUN_DIR = None` to select the latest compatible primary run automatically. Run all cells and confirm that **Selected primary run** points to your run. The primary must use Standard or Full to save the required inputs. [Selecting a specific run](#finding-and-selecting-results)
4. Save the executed notebooks and check the tables, figures, and manifests under `Python/model/results/`. [Verify scientific results](#verifying-scientific-results)

## Contents

- [Quick start](#quick-start) · [Thesis submission results](#thesis-submission-results) · [Research overview](#research-overview) · [Layout](#layout)
- [Setup](#setup) · [Supplied inputs](#supplied-inputs) · [Verify input data](#verifying-input-data-against-the-reference-snapshot)
- [Notebook configuration](#notebook-configuration-and-supporting-modules) · [Output storage](#output-storage) · [Disk space](#approximate-disk-space)
- [Find and select results](#finding-and-selecting-results) · [Backend and manifests](#computational-backend-and-run-manifests) · [Verify results](#verifying-scientific-results)
- [Scientific figures](#scientific-figure-presentation) · [Regenerate the figures](#regenerate-the-figures)
- [Data acquisition](#inputs-and-acquisition) · [Offline preprocessing](#offline-preprocessing) · [Using a fresh snapshot](#using-a-fresh-data-snapshot)
- [Citation](#citation) · [Licence](#licence)

## Thesis submission results

Open the 32 CSVs in [`reference_results/`](reference_results/) to inspect the main model evaluations, scenario summaries, hypothesis tests and probabilistic results. [Reference manifest](reference_results/manifest.json) · [Verification record](reference_results/verification_review.json)

The complete 13 December 2026 Standard-run outputs are the two original notebook output directories listed below. The thesis portfolio can include those directories, and the same outputs can be shared as `thesis_standard_run_outputs_2026-12-13.zip` under **Assets** on the thesis submission release. The directories contain the saved tables, figures, fitted models, hourly exports and run manifests. Open the CSVs and figures directly to inspect results without rerunning the notebooks. [GitHub Releases](https://github.com/BornaMD/energy_thesis/releases)

```text
price_model_comparison/20261213T174241Z/
probabilistic_price_comparison/20261213T182550Z/
```

To check the saved outputs with `Python/verify_results.py`, keep each run directory's contents and subfolders intact. From the primary directory above, pass `quarterly_scenarios_2033/20261213T174241_037251Z/final_scenario_analysis/20261213T174241_037356Z/` within that run. For the supplementary check, pass the supplementary directory itself. [Verification commands](#verifying-scientific-results)

## Research overview

The primary notebook uses hourly Dutch observations from 2020–2025. Candidate models fit on 2020–2023 and are compared using 2024. The historical test fits on 2020–2024 and evaluates 2025. Forward scenario models refit the fixed specifications through 2025. XGBoost with EWMA normalisation and estimated non-solar Other (RestOther) is the main specification, Random Forest is the principal comparison, and Ridge is the linear benchmark. Solar overlap is estimated within each fitting period.

The target `r = P / m - 1` measures the relative deviation of the hourly day-ahead price `P` from its strictly preceding reference `m`. The EWMA uses a 720-hour span with `adjust=False` and restarts after missing prices. It requires 720 consecutive preceding valid hours. The SMA comparison uses the preceding 720 hours, and both exclude `abs(m) < 5 EUR/MWh`. For a positive reference, `r = 0.20` means 20% above it. The forward scenarios estimate relative deviations without forecasting a future absolute EUR/MWh reference.

The scenarios combine quarterly offshore wind pathways with demand growth through 2033. Their generation balance includes coal retirement, nuclear profiles, reverse merit-order reductions and a residual gas requirement. Outputs include relative-price distributions, offshore-generation-weighted prices, simulated curtailment and gas-capacity exceedances. The supplementary notebook adds conditional price quantiles and low-price probabilities for the same dispatch scenarios.

## Layout

```text
data/
├── raw/entsoe/                Parsed ENTSO-E snapshots
├── raw/ned/solar_exports/     Annual solar exports
├── processed/                Historical model inputs
└── scenarios/                Quarterly pathways and 2028 benchmark
Python/
├── download/                 ENTSO-E acquisition
├── preprocessing/           Historical input and scenario reconstruction
├── model/                    Modelling notebooks and shared modules
│   └── results/              Generated runs and estimator caches
├── verify_input_data.py      Input checksum verification
├── verify_results.py         Scientific result comparison
├── build_reference_results.py
└── thesis_paths.py           Shared paths for command-line scripts
INPUT_DATA_MANIFEST.json
reference_results/
├── manifest.json             Reference table schemas, checksums and provenance
├── verification_review.json  Verification record for the matched source runs
├── primary/                  Primary comparison tables
└── supplementary/            Supplementary comparison tables
```

## Setup

Use **Python 3.11.8**. The setup scripts install `requirements.txt` into `.ethesis` and register the **Energy thesis (Python 3.11.8)** Jupyter kernel. [Python version pin](.python-version)

### Linux, macOS or Windows with WSL

Run the setup script from the repository root in a Bash terminal.

```sh
bash setup.sh
```

The script reuses a compatible `.ethesis` or creates one with Python 3.11.8. If needed, it installs the interpreter with uv.

### Native Windows with PowerShell

Install Windows Python **3.11.8** with the Python launcher, or add that interpreter to your `PATH`. Open PowerShell in the repository root and run [setup.ps1](setup.ps1).

```powershell
.\setup.ps1
```

The script reuses a compatible Windows `.ethesis` or creates one using the installed interpreter. If the local execution policy blocks it, review [setup.ps1](setup.ps1) first. Once you trust the script, run this fallback from the repository root.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

The override applies only to the launched PowerShell process. Windows security settings retain their existing policy after that process exits. The manual setup below is also available. If you switch between WSL and native Windows in the same repository folder, move the existing `.ethesis` aside before creating one for the other platform.

### Manual setup

Run the commands below from the repository root if setup is unavailable. Use an interpreter that reports **Python 3.11.8**, and skip environment creation if you already have a compatible `.ethesis`.

On Linux, WSL or macOS, confirm `python3.11 --version` prints `Python 3.11.8` before creating `.ethesis`.

```sh
# Confirm the Python version, then create the environment.
python3.11 --version
python3.11 -I -m venv .ethesis

# Check pip and repair it if needed.
.ethesis/bin/python -I -m pip --version || .ethesis/bin/python -I -m ensurepip --upgrade

# Install and verify dependencies, then register the notebook kernel.
.ethesis/bin/python -I -m pip --disable-pip-version-check install -r requirements.txt
.ethesis/bin/python -I -m pip check
.ethesis/bin/python -I -m ipykernel install --sys-prefix --name energy-thesis --display-name "Energy thesis (Python 3.11.8)"
```

On native Windows in PowerShell, confirm `py -3.11 --version` prints `Python 3.11.8` before creating `.ethesis`.

```powershell
# Confirm the Python version, then create the environment.
py -3.11 --version
py -3.11 -I -m venv .ethesis

# Check pip and repair it if needed.
.\.ethesis\Scripts\python.exe -I -m pip --version
if ($LASTEXITCODE -ne 0) {
    .\.ethesis\Scripts\python.exe -I -m ensurepip --upgrade
}

# Install and verify dependencies, then register the notebook kernel.
.\.ethesis\Scripts\python.exe -I -m pip --disable-pip-version-check install -r requirements.txt
.\.ethesis\Scripts\python.exe -I -m pip check
.\.ethesis\Scripts\python.exe -I -m ipykernel install --sys-prefix --name energy-thesis --display-name "Energy thesis (Python 3.11.8)"
```

### Run in VS Code

1. Install the Microsoft **Python** and **Jupyter** extensions and open the repository root with **File → Open Folder**. For WSL, install the **WSL** extension, reopen the folder in a WSL window, and install the notebook extensions there. Review and trust the workspace before executing code.
2. Use **Python: Select Interpreter** to select `.ethesis/bin/python` on Linux, macOS or WSL, or `.ethesis\Scripts\python.exe` on native Windows. In each notebook, use **Select Kernel** to choose **Energy thesis (Python 3.11.8)**. If it is missing, select the same interpreter under **Python Environments**.
3. Open a notebook under `Python/model/`. Use the cell Run button for individual cells, or restart the kernel and choose **Run All**. [Quick start](#quick-start)

[VS Code notebooks](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) · [VS Code WSL](https://code.visualstudio.com/docs/remote/wsl)

### Run in JupyterLab

From the repository root, activate the existing environment and start the server.

```sh
source .ethesis/bin/activate
python -m jupyterlab
```

On native Windows in PowerShell, use:

```powershell
.\.ethesis\Scripts\Activate.ps1
python -m jupyterlab
```

If the local execution policy blocks activation, start JupyterLab with the environment interpreter directly.

```powershell
.\.ethesis\Scripts\python.exe -m jupyterlab
```

1. Open the local address printed in the terminal if the browser does not open automatically. Use the file browser to open the two notebooks under `Python/model/`. In each notebook, select **Energy thesis (Python 3.11.8)** from the kernel picker or **Kernel → Change Kernel**.
2. Use **Shift+Enter** for an individual cell, or **Kernel → Restart Kernel and Run All Cells** for a clean run. [Quick start](#quick-start)
3. Save the executed notebooks. Shut down the kernels from the Running panel, then press **Ctrl+C** in the server terminal and confirm shutdown if prompted.

[JupyterLab commands](https://jupyterlab.readthedocs.io/en/stable/user/commands.html), [JupyterLab kernel management](https://jupyterlab.readthedocs.io/en/stable/user/running.html)

### Shared execution checks

Use the same `.ethesis` kernel in either interface. If imports fail, check the interpreter and Python version in a notebook cell.

```python
import sys
print(sys.executable)
print(sys.version)
```

Run setup again if the environment or kernel registration has moved. The notebooks find the repository from the working directory or `ENERGY_THESIS_ROOT`.

Run shell examples from the repository root. In native PowerShell, replace `.ethesis/bin/python` with `.\.ethesis\Scripts\python.exe` and put commands split with Bash backslashes on one line.

## Supplied inputs

To rerun the analysis with the snapshot from the thesis portfolio, place the input files under `data/` at the paths recorded in the input manifest. [Verify the input files](#verifying-input-data-against-the-reference-snapshot)

The notebooks read these five files from `data/processed/`:

- `entsoe_nl_day_ahead_prices_2016_2025_hourly.parquet`
- `entsoe_nl_generation_by_type_2016_2025_native.parquet`
- `entsoe_nl_actual_load_2016_2025_processed.parquet`
- `entsoe_nl_installed_capacity_by_type_2016_2025_processed.parquet`
- `ned_nl_actual_solar_2017_2025_processed.parquet`

The reference snapshot contains 35 files across the raw, processed and scenario directories. The manifest records their paths, sizes and SHA-256 checksums. The partial 2026 solar export is for diagnostics. [Input manifest](INPUT_DATA_MANIFEST.json)

All historical inputs use timezone-aware UTC interval-start timestamps. Calendar features and historical year boundaries use Europe/Amsterdam time.

| Input | Schema and units |
| --- | --- |
| Day-ahead prices | Hourly `price_eur_mwh` in EUR/MWh. Negative prices are retained. The native companion file includes `interval_minutes`. |
| Generation by type | Native technology columns such as `wind_offshore_mw`, `fossil_gas_mw` and `other_mw` in MW, plus `total_generation_mw`. |
| Actual load | Native `actual_load_mw` in MW. |
| Installed capacity | Annual `capacity_year_local` and technology columns ending in `_capacity_mw`. |
| NED solar | Hourly `solar_mw` in MW, indexed by `timestamp`. The source files report generation in kW and interval energy in kWh. |

The modelling notebooks align the inputs to hourly UTC timestamps and replace the ENTSO-E solar feature with NED solar. The final generation preparation retains partial hours with available observations and leaves entirely missing hours missing. Generation features are divided by demand.

The four capacity pathways and the original 2028 benchmark are under `data/scenarios/`. The pathways apply usable capacity at UTC quarter starts and also record nameplate capacity. The 2028 benchmark supplies 6,267.5 MW usable and 6,322.5 MW nameplate for that year. [Combined pathways](data/scenarios/offshore_capacity_scenarios/all_capacity_scenarios.csv) · [Scenario notes](data/scenarios/offshore_capacity_scenarios/README.txt) · [Park-event ledger](data/scenarios/offshore_capacity_scenarios/park_capacity_events_quarterly.csv) · [Annual summary](data/scenarios/offshore_capacity_scenarios/annual_capacity_summary.csv) · [2028 benchmark](data/scenarios/offshore_wind_capacity_2028_summary.parquet)

The adapted delayed-development pathway uses Martien Visser’s 26 November 2026 chart. [Chart](https://x.com/BM_Visser/status/2125838210735464584)

## Verifying input data against the reference snapshot

Run the read-only input verifier from the repository root to check all 35 supplied files against the reference snapshot. It uses the Python standard library. [Input verifier](Python/verify_input_data.py)

```sh
.ethesis/bin/python Python/verify_input_data.py
```

A matching snapshot reports 35 matches and exits with status 0. Use `--verbose` to list matching files and `--group raw-entsoe`, `raw-solar`, `processed` or `scenarios` to check a subset.

To compare a fresh download or rebuild in a different folder without replacing the supplied inputs, combine a group with its candidate directory:

```sh
.ethesis/bin/python Python/verify_input_data.py \
  --group raw-entsoe --directory data/staging/entsoe
.ethesis/bin/python Python/verify_input_data.py \
  --group processed --directory data/staging/processed
```

For `--group scenarios`, point `--directory` at a folder containing the `offshore_capacity_scenarios/` subdirectory. The processed group checks seven inputs, including the native price and hourly generation companion files.

A checksum match establishes byte-for-byte identity. A mismatch can result from data changes, line endings or Parquet metadata. To compare scientific values, check the units and compare the loaded timestamps, columns, missing values and numbers. This example compares the original and rebuilt hourly prices exactly after aligning their timestamp representation.

```python
from pathlib import Path

import pandas as pd

name = "entsoe_nl_day_ahead_prices_2016_2025_hourly.parquet"
original = pd.read_parquet(Path("data/processed") / name)
rebuilt = pd.read_parquet(Path("data/staging/rebuilt/processed") / name)
for frame in (original, rebuilt):
    frame.index = frame.index.tz_convert("UTC").as_unit("ns")
pd.testing.assert_frame_equal(original, rebuilt, check_exact=True)
```

For a precision difference, choose a tolerance in the measurement units and report what changed. Compare the resulting analysis outputs separately. [Scientific result verification](#verifying-scientific-results)

Missing, different or unreadable files produce exit code `1`. Invalid arguments or an invalid manifest produce `2`. Keep the reference manifest fixed while checking another snapshot.

`.gitattributes` preserves line endings in the supplied input files for byte-level checks.

## Notebook configuration and supporting modules

Set the run options in the first code cell.

- `OUTPUT_STORAGE_MODE` controls saved files in both notebooks. [Output storage](#output-storage)
- `RUN_ADDITIONAL_ANALYSES` in the primary runs the supporting experiments, MLP sensitivity and SHAP in Sections 21–28. Switch it off for Sections 1–20 only.
- `ALLOW_GPU` in both notebooks permits CUDA with CPU fallback. Set it to `False` to force CPU.
- `BASELINE_RUN_DIR` in the supplementary selects the primary run. Leave it at `None` for automatic selection.

Later cells set the seed, worker limits, feature precision and figure exports. The defaults use up to four CPU workers, two BLAS threads and `float32` tree-model features. `LOW_MEMORY_MODE` streams hourly exports without reducing the analysis sample.

| Module | Responsibility |
| --- | --- |
| `model_io.py` | Schema aliases supplied by the notebook, CSV/Parquet reading, UTC index coercion, source alignment, the technical `ThesisDataLoader` and `PreparedData` container, additional-generation loading, and saved-export reading. Hourly aggregation and target preparation remain fully defined in each notebook and are passed to the loader. |
| `model_runtime.py` | Repository discovery, package-version reporting, CUDA checks, CPU fallback, and exact-fit cache handling. The caller supplies estimator types, workers, dtype, device flag, cache location/namespace and storage policy. |
| `model_storage.py` | Fitted-model saving, historical/scenario export projections, and streamed or buffered annual Parquet writing with compressed CSV fallback. Primary and supplementary exports retain their distinct projection behaviour. |
| `model_plotting.py` | Label formatting and reusable diagnostic rendering. Labels, configuration and figure-finalisation callbacks come from the notebook. |
| `model_shap.py` | Training-background sampling, TreeSHAP decomposition, numerical checks and historical attribution exports. |
| `model_manifest.py` | Run IDs, completion checkpoints, input provenance, backend and artifact inventories. |

The notebooks define the analysis methods and use shared modules for loading data, fitting with the chosen backend, and writing outputs.

Estimator caches match the input values, timestamps, feature order, model parameters and execution environment. Fit records show the backend and whether a model was fitted or reused.

### Neural-network convergence

The original neural-network comparison uses a cap of 150 iterations. Its iteration count, final loss and convergence warning are saved in `revised_2030/mlp_original_convergence.csv`. A blank warning field means the warning history was unavailable for a cached fit.

Section 25.1 refits the same multilayer perceptron at 500 and 1,000 iterations. It compares convergence and 2024 validation errors using the original chronological splits. The separate results are in `revised_2030/mlp_iteration_sensitivity_2024.csv`.

### Historical SHAP analysis

Section 28 explains the historical RestOther XGBoost and Random Forest models fitted on 2020–2024. The defaults use 300 shared held-out 2025 hours and a background of 100 training hours, set in the runtime and output policy cell. Waterfalls show representative negative, low, typical and high observed-price hours.

Interventional TreeSHAP allocates each model prediction relative to its background baseline in dimensionless relative-price units. The code checks that the contributions and baseline recover the prediction. Correlated features can affect the attribution, so interpreting it as an offshore capacity effect would exceed what the method measures.

Under `thesis_scenario_analysis/` find importance, beeswarm, dependence and waterfall plots, plus contribution, rank, price-group and additivity tables. Full also saves per-hour attributions. The manifest records the sample sizes and check results under `historical_shap`.

## Output storage

Both modelling notebooks expose `OUTPUT_STORAGE_MODE` in their initial settings cell. Choose a mode before starting a run. Standard is the default.

| Mode | Saved outputs |
| --- | --- |
| `'minimal'` | All calculated figures, summary tables, evaluation metrics, hypothesis tests, model specifications, input audits and reproducibility information. |
| `'standard'` | Minimal plus fitted model files. The primary also saves the historical predictions and dispatched feature inputs required to run the probabilistic comparison in a separate session. |
| `'full'` | Standard plus detailed hourly exports. The primary saves generation before and after dispatch, reductions by technology, and SHAP contributions for each explained hour when enabled. The supplementary saves historical hourly quantiles and event probabilities, and hourly scenario predictions for `HOURLY_EXPORT_YEARS` (2025 and 2033 by default). |

Every mode runs the same enabled analyses. Use Standard for the notebook's tables and figures, or Full if you plan to make new analyses from individual hours, such as plotting hourly wind curtailment. Figures default to PNG, SVG and PDF, tables use CSV, and hourly exports use Parquet with a compressed CSV fallback.

### Approximate disk space

Output sizes are estimates per run, rounded up to 10 MB increments in decimal units. Main only uses `RUN_ADDITIONAL_ANALYSES = False`, and complete uses `True`. The combined column uses the same storage mode for both notebooks. A Minimal primary run cannot supply the supplementary notebook.

| Mode | Primary main only | Primary complete | Supplementary | Combined | Recommended free space |
| --- | ---: | ---: | ---: | ---: | --- |
| Minimal | 60 MB | 120 MB | 20 MB | — | 1 GB |
| Standard | 1 GB | 1.2 GB | 50 MB | 1.05–1.25 GB | 2 GB |
| Full | 2.8 GB | 3.2 GB | 200 MB | 3–3.4 GB | 5 GB, or 6 GB with new caches |

The recommended free space includes headroom for temporary files and is in addition to the checkout, inputs, Python environment, and previous runs. For a fresh checkout, environment, and one Full run, budget about **10 GB** total. Figure formats, enabled analyses, hourly exports, and model saving affect size. Repeated runs create separate directories. Full can use about 1 GB more for a new estimator cache.

The supplementary notebook reads these inputs from a Standard or Full primary run.

- `matched_historical_price_predictions.parquet` under the historical run's `hourly/` directory.
- `scenario_dispatch_and_prices_ref_<reference_year>_<year>.parquet` under the final scenario run's `hourly/` directory. The defaults produce 17 annual files for the 2024 and 2025 references.
- The historical feature order and model parameters, the final annual scenario and hypothesis tables, and `audit/analysis_manifest.json`.

Choose the supplementary storage mode independently of the primary run. All modes can reuse a matching estimator cache, and Full can write new entries if `CACHE_RESULTS` is enabled.

## Finding and selecting results

The notebooks print their timestamped result directories.

```text
Python/model/results/
├── price_model_comparison/<primary-run>/
│   ├── revised_2030/
│   └── quarterly_scenarios_2033/<quarterly-run>/
│       ├── thesis_scenario_analysis/<historical-run>/
│       │   ├── figures/
│       │   ├── tables/
│       │   └── hourly/
│       └── final_scenario_analysis/<dispatch-run>/
│           ├── figures/
│           ├── tables/
│           ├── hourly/
│           ├── models/
│           ├── audit/analysis_manifest.json
│           ├── quarterly_alpha_diagnostics/
│           └── additional_analyses/
└── probabilistic_price_comparison/<supplementary-run>/
    ├── figures/
    ├── tables/
    ├── hourly/
    ├── models/
    └── audit/
        ├── analysis_manifest.json
        └── baseline_manifest.json
```

Historical results are under `thesis_scenario_analysis` and final scenarios under `final_scenario_analysis`. Most supporting experiments use its `additional_analyses/` directory. Each supplementary run has its own output directory.

Leave `BASELINE_RUN_DIR = None` to select the latest compatible primary run. The supplementary notebook prints which run it selected and any newer runs it skipped. To use a specific run, set its path in the first settings cell.

```python
BASELINE_RUN_DIR = (
    'Python/model/results/price_model_comparison/<primary-run>/'
    'quarterly_scenarios_2033/<quarterly-run>/'
    'final_scenario_analysis/<dispatch-run>'
)
```

Use a repository-relative or absolute path to the dispatch run shown in primary Section 20. The supplementary notebook checks the source manifest, model conditions and required hourly exports.

The supplementary run stores the selected primary manifest as `audit/baseline_manifest.json` and records its source files in its own manifest.

## Computational backend and run manifests

Set `ALLOW_GPU = False` in either notebook to force CPU execution. With `True`, XGBoost uses CUDA when available and falls back to CPU. CPU and CUDA training can produce different numerical results even with the same seed. The reference tables use CUDA-trained XGBoost, and the verifier flags backend differences.

Each `audit/analysis_manifest.json` records settings, completed sections, input hashes, actual fitting and prediction backends, cache use and output coverage. Successful runs report `complete` or `complete_reduced`. An interrupted run stays `in_progress`, and missing required outputs can give `incomplete`. Check `primary_core_complete` when diagnosing a handoff after Section 20.

## Verifying scientific results

The checkout includes 15 primary and 17 supplementary reference tables from the matched 13 December 2026 Standard runs. They cover model selection, historical performance, scenarios, hypotheses, and probabilistic results. The manifest records the source runs, model settings, software, schemas and checksums. [Reference results manifest](reference_results/manifest.json)

From the repository root, pass the primary final dispatch directory and the supplementary run directory. The verifier reads the reference tables supplied in the checkout. It works with saved or newly generated run outputs.

```sh
.ethesis/bin/python Python/verify_results.py primary "<primary final dispatch directory>"
.ethesis/bin/python Python/verify_results.py supplementary "<supplementary run directory>"
```

In native PowerShell, use `.\.ethesis\Scripts\python.exe` in place of `.ethesis/bin/python`. Add `--json <new-report-path>` for per-column differences or `--against-run <other-run-directory>` to compare two saved runs directly.

The verifier checks table structure and identifiers exactly. For designated floating-point values, it uses `|actual − reference| ≤ atol + rtol × |reference|` with `atol = rtol = 1e-8`. It also reports coverage, missing outputs and configuration differences. CPU runs may differ numerically from the CUDA-trained references.

All three modes produce the reference tables with either value of `RUN_ADDITIONAL_ANALYSES`. Consult the run manifest for hourly outputs, models and additional analyses.

Exit code `0` means the results and coverage checks passed with no known configuration mismatch. Code `1` indicates failed result, coverage or completion checks. Code `2` indicates invalid input or a known configuration mismatch when the results pass.

### Build a reference candidate

To build a candidate, first verify a finished primary run and its matched supplementary run, then record the checks in a review file. The builder writes a catalogue and the selected CSVs to a new directory. [Reference builder](Python/build_reference_results.py)

```sh
.ethesis/bin/python Python/build_reference_results.py \
  --primary-run "<verified primary dispatch directory>" \
  --supplementary-run "<verified supplementary directory>" \
  --reviewed-report "<local verification report>" \
  --output-dir data/staging/reference_candidate
```

Review the candidate and document any scientific differences before replacing the reference tables and manifest together.

## Scientific figure presentation

`Python/model/model_plotting.py` defines the publication palette, fonts, line styles, markers and axis scaling for both notebooks. Figures use a white background and 11 pt base text. Publication exports include 300 DPI PNG, SVG and PDF.

Historical figures show hourly observations and predictions at their original timestamps. Scenario figures compare pathways and matched unchanged-capacity controls. Generation figures distinguish annual energy in TWh from mean hourly demand coverage. Supplementary interval plots report the historical coverage of conditional price intervals.

### Regenerate figures from the saved 13 December 2026 runs

From the repository root, use the existing thesis environment. This plotting-only route reads the saved CSV and Parquet outputs in the two [matched run directories](#thesis-submission-results).

```sh
.ethesis/bin/python Python/model/regenerate_thesis_figures.py
```

In native PowerShell, substitute `.\.ethesis\Scripts\python.exe`. The script prints a new directory under `Python/model/results/publication_figures/`, with `primary/`, `supplementary/` and a `figure_audit.json` listing source files and layout and trajectory checks. Pass `--output-dir <new-directory>` to choose another location, or add `--draft` for 85 DPI PNG previews. To continue an interrupted export, pass the same output directory and settings with `--resume`. The original run directories are read-only to this workflow.

The route covers the final retrospective histogram, matched annual trajectories, the 2033 distribution summary, generation mix, ECDFs, seasonal and hourly primary scenario plots, the new demand-growth comparisons, and the supplementary forward and aggregate historical diagnostics. The Standard exports include only the primary historical treatment's hourly tree predictions. The other historical density panels need the corresponding specification-level holdout predictions. The earlier Section 10 retrospective histogram needs its own hourly simulation. Supplementary conditional trace and precision–recall figures need the hourly quantiles and classifier probabilities from a Full export or from evaluating the same saved models on the matched hourly inputs. The original figures remain available for those diagnostics.

Normal notebook execution produces the revised plots and the new demand-growth figures in the new run's figure directories. Follow the [Quick start](#quick-start) for a complete run and use the [result verifier](#verifying-scientific-results) to compare its results with the reference tables.

## Inputs and acquisition

The supplied historical snapshot is sufficient for thesis reproduction. Fresh provider data can include revisions, so use a separate staging directory when updating an input.

### Acquire ENTSO-E data independently

| Script | Dutch NL bidding-zone data | Raw filename stem for 2016–2025 |
| --- | --- | --- |
| `download_nl_generation_and_prices_2016_2025.py` | Actual generation by production type and day-ahead prices | `entsoe_nl_generation_by_type_2016_2025`, `entsoe_nl_day_ahead_prices_2016_2025` |
| `download_nl_context_data_2016_2025.py --groups core` | Actual total load and installed capacity by production type | `entsoe_nl_actual_load_2016_2025`, `entsoe_nl_installed_capacity_by_type_2016_2025` |

Both scripts default to Dutch local years 2016–2025. Actual generation covers biomass, gas, hard coal, run-of-river hydro, nuclear, Other, solar, waste and onshore and offshore wind. Generation and load use a 15-minute grid in the snapshot. Day-ahead prices in EUR/MWh switch from hourly to quarter-hourly on 1 October 2025 Dutch time. Installed capacity is annual MW. The context downloader also supports optional `foreign`, `flows` and `forecasts` groups. [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)

I recognise that hard-coding credentials is not best practice. I deliberately included a default ENTSO-E token in the download scripts so readers (in particular assessors) can run them and verify the data acquisition workflow without first obtaining their own token. Readers can also use their own token. The supplied data snapshot is sufficient to rerun the thesis analysis.

Request REST API access for your Transparency Platform account and generate a token. The scripts check the inline key, then the repository-root `.env.downloads` TOML entry, then `ENTSOE_API_KEY`. Leave the inline key blank to use either local fallback. [ENTSO-E token documentation](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token)

```sh
.ethesis/bin/python Python/download/download_nl_generation_and_prices_2016_2025.py \
  --raw-dir data/staging/entsoe --processed-dir data/staging/processed
.ethesis/bin/python Python/download/download_nl_context_data_2016_2025.py \
  --groups core --raw-dir data/staging/entsoe --processed-dir data/staging/processed
```

```powershell
.\.ethesis\Scripts\python.exe Python/download/download_nl_generation_and_prices_2016_2025.py --raw-dir data/staging/entsoe --processed-dir data/staging/processed
.\.ethesis\Scripts\python.exe Python/download/download_nl_context_data_2016_2025.py --groups core --raw-dir data/staging/entsoe --processed-dir data/staging/processed
```

Raw snapshots use `<stem>_raw.parquet`. Processed generation and price files use `_native.parquet` and `_hourly.parquet`. Load and installed capacity use `_processed.parquet`. Use `--start-year` and `--end-year` to change the date range within 2016–2025, and `--refresh` to skip cached request windows. Shorter periods change the filenames.

Downloaders check UTC interval boundaries and reject duplicate timestamps and columns. Prices must cover the expected delivery grid, including negative quotes. Missing native generation values are retained. The load stays at provider resolution and capacity is checked by local year.

### Acquire NED solar independently

Sign in to the Nationaal Energie Dashboard and select the national **Zon YYYY (Uur Data)** exports for 2017–2025. The supplied 2026 export is partial. Portal access and the dataset listing were checked. The authenticated export procedure still needs testing. [NED solar datasets](https://ned.nl/nl/dataportaal/energie-productie/elektriciteit/zonne-energie)

Keep the original hourly CSV or TXT as `zon-YYYY-uur-data.csv` or `zon-YYYY-uur-data.txt` under `data/raw/ned/solar_exports/`, or set `RAW_DIR` in the solar notebook. It converts reported kW to MW and checks UTC interval coverage while preserving reported zeros and missing values. Output is `ned_nl_actual_solar_2017_2025_processed.parquet`. The supplied snapshot has 78,888 non-missing hours in 2017–2025 and no 2016 solar export. [Solar preprocessing notebook](Python/preprocessing/ned_solar_inspection_and_entsoe_format.ipynb)

## Offline preprocessing

To regenerate the processed inputs from the retained raw snapshots into a fresh directory, run:

```sh
.ethesis/bin/python Python/preprocessing/prepare_entsoe.py \
  --output-dir data/staging/rebuilt/processed
.ethesis/bin/python Python/preprocessing/rebuild_capacity.py \
  --output-dir data/staging/rebuilt/scenarios
```

On native Windows, run the equivalent commands from the repository root.

```powershell
.\.ethesis\Scripts\python.exe Python/preprocessing/prepare_entsoe.py --output-dir data/staging/rebuilt/processed
.\.ethesis\Scripts\python.exe Python/preprocessing/rebuild_capacity.py --output-dir data/staging/rebuilt/scenarios
```

The capacity command reconstructs the four quarterly offshore wind pathways and their combined Parquet dataset from the supplied CSVs. The separate original 2028 benchmark remains an input.

The ENTSO-E example above reads the retained `data/raw/entsoe/` snapshot. To reprocess the fresh raw files from the acquisition example instead, use a separate output folder:

```sh
.ethesis/bin/python Python/preprocessing/prepare_entsoe.py \
  --raw-dir data/staging/entsoe --output-dir data/staging/rebuilt/processed
```

Use a fresh output directory for each reconstruction. The preprocessor rejects existing files.

To rebuild solar separately, run the solar preprocessing notebook with the annual exports selected. Set `OUTPUT_DIR = PROJECT_DIR / 'data/staging/rebuilt/processed'` or set `ENERGY_THESIS_PREPROCESS_OUTPUT` before starting the kernel. The default uses `data/processed/`. The notebook reuses matching Parquets and writes coverage reports under `ned_diagnostics/`.

The ENTSO-E command rebuilds `entsoe_nl_generation_by_type_2016_2025_hourly.parquet` for the additional source diagnostics. It retains a left-labelled UTC hour when all four quarter-hours contain observations for every retained technology. Hourly power is the mean MW of the four readings. Equivalent energy is their sum multiplied by 0.25 hours. Reported zeros count as observations. The rebuilt snapshot reproduced the 87,669 canonical hours exactly in value. The main notebook reads native generation.

For a rebuilt run, use a separate working copy with validated historical files under `data/processed/`, quarterly files under `data/scenarios/offshore_capacity_scenarios/`, and the supplied 2028 benchmark under `data/scenarios/`.

## Using a fresh data snapshot

1. Download ENTSO-E data to fresh folders using both acquisition commands. They create six processed files and the raw snapshots.
2. Run the solar preprocessing notebook with your `RAW_DIR` and set `OUTPUT_DIR` to the same fresh processed folder, such as `PROJECT_DIR / 'data/staging/processed'`. Use `RAW_DIR = None` to reuse the supplied solar exports.
3. Check that the five main modelling inputs have the expected timestamps, units, columns and coverage. Keep the supplied capacity scenarios to use the same assumptions. [Supplied inputs](#supplied-inputs)
4. In a separate working copy, put the validated snapshot in `data/processed/` and run the notebooks in the documented order. [Quick start](#quick-start)
5. To publish a new reference input snapshot, deliberately update the file records and total byte count in `INPUT_DATA_MANIFEST.json`.

## Citation

Cite the research software and identify the version or revision used. Cite ENTSO-E, NED and other source datasets separately. [Software citation](CITATION.cff)

## Licence

The project software and documentation are available under the MIT Licence. [Licence file](LICENSE)

Third-party datasets and provider materials remain subject to their own terms.
