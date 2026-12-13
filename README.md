# A Light Breeze

This repository investigates how Dutch offshore wind expansion and electricity demand growth affect hourly relative day-ahead prices and the domestic electricity generation balance. It combines historical model evaluation with conditional scenarios for 2026–2033.

## Analysis execution order

These steps run the research using the required historical inputs in `data/processed/` and capacity assumptions in `data/scenarios/`. If those inputs are missing, follow [Inputs and acquisition](#inputs-and-acquisition) and [Offline preprocessing](#offline-preprocessing) after setting up the environment. Fresh API downloads are optional when the input files are already available.

1. Run the setup script for your platform from the repository root.

   - On **Linux, macOS or Windows with WSL**, run `bash setup.sh`.
   - On **native Windows**, run `.\setup.ps1` in PowerShell.

   See [Setup](#setup) for platform prerequisites. If your script fails, follow the [manual setup steps](#manual-setup). Once setup is complete, choose [VS Code](#run-in-vs-code) or [JupyterLab](#run-in-jupyterlab).

2. Open [the primary notebook](Python/model/electricity_price_model_thesis_2033_debugged.ipynb). Keep `OUTPUT_STORAGE_MODE = 'standard'` and use **Restart Kernel and Run All**. The default `RUN_EXPLORATORY_ANALYSES = True` includes the supporting Sections 21–27; set it to `False` for the main analysis only.

3. Confirm that primary Section 20 completes and reports its final `merit_order_nuclear_profiles` directory. Save the executed notebook. The supplementary analysis needs Sections 1–20, but does not require the exploratory sections.

4. Open [the supplementary notebook](Python/model/electricity_price_model_probabilistic_comparison_2033.ipynb) in a fresh kernel and use **Restart Kernel and Run All**. Leave `BASELINE_RUN_DIR = None` to select the latest complete compatible primary run automatically. Check the printed primary and historical paths, then save the executed notebook.

5. Inspect the tables and figures in the new run directories under `Python/model/results/`. See [Finding and selecting results](#finding-and-selecting-results) for locations, manifests and manual run selection.

## Research overview

The primary analysis compares Ridge regression, Random Forest and XGBoost using hourly observations from 2020–2025. Candidate models fit on 2020–2023 and are selected using 2024. The historical test fits on 2020–2024 and evaluates observed 2025; fixed model specifications are then refitted through 2025 for forward scenarios. XGBoost with EWMA normalisation and estimated non-solar Other (RestOther) is the primary price specification, Random Forest is the principal estimator comparison, and Ridge is the linear benchmark. Solar overlap is estimated separately within each fitting period.

In the main analysis, the relative-price target is `r = P / m - 1`, where `P` is the hourly day-ahead price and `m` is a strictly lagged reference price. The primary EWMA uses a 720-hour span, recursive weighting (`adjust=False`), and preceding-hour prices; it restarts after missing prices and requires 720 consecutive valid preceding observations. The SMA comparison uses only the preceding 720 hours. Both exclude unstable references with `abs(m) < 5 EUR/MWh`. Relative prices are dimensionless deviations: for a positive reference, `r = 0.20` means 20% above that reference. Future scenarios estimate relative deviations without forecasting a future absolute EUR/MWh price reference.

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
│   ├── model_shap.py          TreeSHAP for the fitted historical tree models
│   ├── model_manifest.py      Analysis checkpoints, provenance and output coverage
│   └── results/               Timestamped research runs, estimator caches and optional exports
└── thesis_paths.py            Shared command-line paths
```

## Setup

**Required Python version: 3.11.8.** The exact version is pinned in [`.python-version`](.python-version). Install Python 3.11.8 for your operating system before running `setup.ps1` or following the manual steps. On Linux, macOS or WSL, `setup.sh` can install the required interpreter automatically if it is missing.

Setup prepares the `.ethesis` environment and registers the **Energy thesis (Python 3.11.8)** Jupyter kernel. Run the notebooks separately using the [analysis execution order](#analysis-execution-order).

### Linux, macOS or Windows with WSL

On Windows with WSL, open a WSL terminal and change to the repository root. The VS Code WSL terminal also works if you choose that interface. On Linux and macOS, use a Bash terminal in the repository root.

```sh
bash setup.sh
```

The script uses the exact Python version in `.python-version`. It reuses a compatible `.ethesis`, creates one from a matching local Python, or uses uv to install the pinned interpreter. If uv is missing, the script uses `curl` to bootstrap it in a temporary directory.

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

If the setup script fails or is unavailable, run these steps individually from the repository root. Install the exact Python version in `.python-version` (currently **3.11.8**) first. If the suggested command selects a different version, use the full path to the matching interpreter. In PowerShell, invoke a quoted path with `&`, for example `& 'C:\path\to\python.exe' --version`. If you already have a compatible `.ethesis`, skip its creation. Resolve any errors from package installation or `pip check` before registering the kernel.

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

1. Install the **Python** (Microsoft) and **Jupyter** (Microsoft) extensions. For WSL, also install the **WSL** extension and reopen the folder in a WSL window. Check the remote indicator and install Python and Jupyter in that WSL window when prompted. Open the repository root with **File → Open Folder**. Review the repository and trust that workspace if you want to execute its code.
2. Run **Python: Select Interpreter** from the Command Palette. Select `.ethesis/bin/python` on Linux, macOS or WSL, and `.ethesis\Scripts\python.exe` on native Windows. In each open notebook, use **Select Kernel** at the top right to choose **Energy thesis (Python 3.11.8)**. If the registration is not listed, choose the same `.ethesis` interpreter under **Python Environments**. Selecting the editor interpreter and selecting the notebook kernel are separate actions.
3. Open the primary notebook from [Analysis execution order](#analysis-execution-order). Edit the settings in its first configuration cell. The cell Run button executes the selected cell. For a fresh run, restart the kernel, then use **Run All**. Open the supplementary notebook in a separate kernel after the primary manifest reports a complete core. Use the same execution order and inspect the run directories printed in the notebooks.
4. If imports fail or the kernel appears to hang at startup, check `sys.executable` and `sys.version` in the notebook. A WSL kernel should point to a Linux `.ethesis/bin/python`, and a native Windows kernel to `.ethesis\Scripts\python.exe`. Run the platform's setup again if the environment or kernel registration has moved.

The VS Code documentation covers notebook kernels and working in WSL. [VS Code notebooks](https://code.visualstudio.com/docs/datascience/jupyter-notebooks), [VS Code WSL](https://code.visualstudio.com/docs/remote/wsl)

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
2. Set the configuration in the notebook before running. Use **Shift+Enter** for an individual cell, or **Kernel → Restart Kernel and Run All Cells** for a clean execution. Run the primary first, then the supplementary in a separate kernel with the selected primary run. Inspect the printed output directories for figures, tables and manifests.
3. Save an executed copy if you need the displayed outputs. Shut down the kernels from the Running panel, then press **Ctrl+C** in the terminal where you started JupyterLab and confirm the server shutdown if prompted.

[JupyterLab commands](https://jupyterlab.readthedocs.io/en/stable/user/commands.html), [JupyterLab kernel management](https://jupyterlab.readthedocs.io/en/stable/user/running.html)

### Shared execution checks

Use Python **3.11.8** and `requirements.txt` in the same `.ethesis` environment for either interface. Both setup scripts install the dependencies, including the SHAP pin, and register the same kernel. Start from the repository root. The notebooks discover that root from the working directory or `ENERGY_THESIS_ROOT`.

```python
import sys
print(sys.executable)
print(sys.version)
```

Verify the [supplied inputs](#verifying-input-data-against-the-reference-snapshot), then choose the [output mode](#output-storage) and computational backend. Set `ALLOW_GPU = False` in each notebook to force CPU training. Standard or Full primary output is required for the supplementary notebook because it needs the matched historical predictions and all required scenario files. Use the completion messages, `audit/analysis_manifest.json` and [reference verification](#verifying-scientific-results) to check a run.

The remaining shell examples start at the repository root. In native Windows PowerShell, substitute `.\.ethesis\Scripts\python.exe` for `.ethesis/bin/python` and put commands split with Bash backslashes on one line. Relative CLI path overrides resolve from the repository root.

## Inputs and acquisition

The notebooks read these five files from `data/processed/`:

- `entsoe_nl_day_ahead_prices_2016_2025_hourly.parquet`
- `entsoe_nl_generation_by_type_2016_2025_native.parquet`
- `entsoe_nl_actual_load_2016_2025_processed.parquet`
- `entsoe_nl_installed_capacity_by_type_2016_2025_processed.parquet`
- `ned_nl_actual_solar_2017_2025_processed.parquet`

[INPUT_DATA_MANIFEST.json](INPUT_DATA_MANIFEST.json) records the reference input snapshot: 35 files, approximately 61.98 MB, with repository-relative paths, roles, byte sizes and SHA-256 checksums. It includes four parsed raw ENTSO-E snapshots, ten original NED annual solar exports, seven processed historical files and fourteen scenario tables/documentation files. The partial 2026 solar export supports diagnostics, outside the main fitting period. API-response caches, Windows `Zone.Identifier` metadata and generated research results are excluded. This inventory does not grant redistribution rights for provider data. Verification instructions are below.

All historical inputs use timezone-aware UTC interval-start timestamps. Calendar features and historical year boundaries use Europe/Amsterdam time.

| Input | Schema and units |
| --- | --- |
| Day-ahead prices | Hourly `price_eur_mwh` in EUR/MWh. Negative prices are retained. The native companion file includes `interval_minutes`. |
| Generation by type | Native technology columns such as `wind_offshore_mw`, `fossil_gas_mw` and `other_mw` in MW, plus `total_generation_mw`. |
| Actual load | Native `actual_load_mw` in MW. |
| Installed capacity | Annual `capacity_year_local` and technology columns ending in `_capacity_mw`. |
| NED solar | Hourly `solar_mw` in MW, indexed by `timestamp`. The source files report generation in kW and interval energy in kWh. |

The modelling notebooks align the inputs to hourly UTC timestamps and replace the ENTSO-E solar feature with NED solar. The final generation preparation retains partial hours with available observations and leaves entirely missing hours missing. Generation features are divided by demand.

Capacity assumptions are supplied under `data/scenarios/`. The quarterly pathways come from the [combined table](data/scenarios/offshore_capacity_scenarios/all_capacity_scenarios.csv) or the individual pathway files. Consult the [scenario notes](data/scenarios/offshore_capacity_scenarios/README.txt) for the dated sources and assumptions, the [park-event ledger](data/scenarios/offshore_capacity_scenarios/park_capacity_events_quarterly.csv) for individual additions and retirements, and the [annual summary](data/scenarios/offshore_capacity_scenarios/annual_capacity_summary.csv) for hours-weighted annual means and year-end capacities.

The thesis cites [Martien Visser’s 26 November 2026 chart](https://x.com/BM_Visser/status/2125838210735464584) for the adapted delayed-development pathway. The separate [2028 benchmark](data/scenarios/offshore_wind_capacity_2028_summary.parquet) records 6,267.5 MW usable and 6,322.5 MW nameplate capacity.

Quarterly pathway tables identify `scenario`, `year`, `quarter` and a UTC quarter-start `timestamp`, with usable capacity in `capacity_mw` and nameplate capacity in `nameplate_capacity_mw`. The models apply usable capacity as an hourly step function. The benchmark supplies a separate fixed 2028 capacity.

### Acquire ENTSO-E data independently

The supplied historical snapshot is sufficient for thesis reproduction. Fresh provider data can include revisions, so use a separate staging directory when updating an input.

| Script | Dutch NL bidding-zone data | Raw filename stem for 2016–2025 |
| --- | --- | --- |
| `download_nl_generation_and_prices_2016_2025.py` | Actual generation by production type and day-ahead prices | `entsoe_nl_generation_by_type_2016_2025`, `entsoe_nl_day_ahead_prices_2016_2025` |
| `download_nl_context_data_2016_2025.py --groups core` | Actual total load and installed capacity by production type | `entsoe_nl_actual_load_2016_2025`, `entsoe_nl_installed_capacity_by_type_2016_2025` |

Both scripts default to Dutch local years 2016–2025 inclusive. Generation retains the reported **Actual Aggregated** MW series for biomass, gas, hard coal, run-of-river hydro, nuclear, Other, solar, waste and onshore and offshore wind in the supplied snapshot. The generation and load snapshots have a 15-minute grid. Prices in EUR/MWh are hourly until 1 October 2025 Amsterdam time and quarter-hourly thereafter. Installed capacity is an annual series in MW. The context script also provides opt-in `foreign`, `flows` and `forecasts` groups and a `--foreign-areas` setting. These groups are outside the core workflow. [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)

Create a Transparency Platform account, request REST API access and generate a security token in the account settings. The existing scripts accept the inline key, then the repository-root `.env.downloads` TOML entry, then the `ENTSOE_API_KEY` environment variable. Use your own token and leave the inline entry empty if you are using either local fallback. [ENTSO-E token documentation](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token)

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

For the retained project snapshot, parsed raw responses are `<stem>_raw.parquet` under `data/raw/entsoe/`. The staging commands write raw files under `data/staging/entsoe/` and processed files under `data/staging/processed/`. Generation and price outputs use `_native.parquet` and `_hourly.parquet`. Load and installed capacity use `_processed.parquet`. The scripts support `--start-year`, `--end-year` within 2016–2025 and `--refresh` to skip cached request windows. Use fresh destinations for a new snapshot. Shorter periods change filenames and require corresponding changes to the notebook inputs.

Downloader windows are clipped to half-open UTC intervals. Empty datasets, duplicate timestamp or column labels and timezone-naive timestamps fail the relevant validation. The price preprocessor checks every expected interval and retains negative quotes. The native generation output preserves missing values per technology. Native load stays at provider resolution and installed capacity is validated by local calendar year. Use the [input verifier](#verifying-input-data-against-the-reference-snapshot) to compare a retained snapshot byte for byte. For fresh downloads, also check columns, units, timestamps and coverage because provider revisions or Parquet encoding can change checksums.

### Acquire NED solar independently

Register and sign in to the Nationaal Energie Dashboard. On the solar electricity production page, select the annual national **Zon YYYY (Uur Data)** files under the available datasets. Download each year 2017–2025 for the model input. The supplied 2026 file is a partial-year diagnostic snapshot. The public dataset listing and account requirement were verified. The authenticated download was not exercised. [NED solar datasets](https://ned.nl/nl/dataportaal/energie-productie/elektriciteit/zonne-energie)

Keep the downloaded hourly CSV or TXT export in its original format. The supplied files are named `zon-YYYY-uur-data.csv` or `zon-YYYY-uur-data.txt`. Place them in `data/raw/ned/solar_exports/` or point `RAW_DIR` in the [solar notebook](Python/preprocessing/ned_solar_inspection_and_entsoe_format.ipynb) to a fresh directory. The supplied headers identify UTC interval starts and ends, national Solar observations, average output in kW and interval energy in kWh. The notebook converts power to MW, checks interval coverage and retains zeros and missing values independently. It writes `ned_nl_actual_solar_2017_2025_processed.parquet`. The supplied 2017–2025 span has 78,888 non-missing hours. The alignment diagnostic preserves 8,784 missing hours for 2016, for which the retained source has no solar export.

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

Choose one raw snapshot per reconstruction. The preprocessor rejects existing destination datasets, just as the downloaders do. It is an alternative reconstruction step; do not run it into the processed folder already populated by the downloaders.

Open [the solar preprocessing notebook](Python/preprocessing/ned_solar_inspection_and_entsoe_format.ipynb) and run its cells with the annual portal exports selected. Set `OUTPUT_DIR = PROJECT_DIR / 'data/staging/rebuilt/processed'` in the configuration cell for a separate rebuild. You can also set `ENERGY_THESIS_PREPROCESS_OUTPUT` before starting the kernel. By default the notebook checks and reuses matching existing Parquets and writes missing outputs under `data/processed/`. It writes coverage and missing-interval reports under `ned_diagnostics/`.

The ENTSO-E command also rebuilds `entsoe_nl_generation_by_type_2016_2025_hourly.parquet` for the exploratory diagnostics. It retains a left-labelled UTC hour only when all four quarter-hours contain observations for every retained technology. Each hourly MW value is the mean of four equal-duration MW readings. Equivalent hourly energy in MWh is the sum of those readings multiplied by 0.25 hours. Reported zeros count as observations. The supplied snapshot yields 87,669 hours and omits three incomplete hours around the autumn clock change. The rebuilt table matched the canonical values and timestamp dtype exactly. Its Parquet bytes differ because the embedded pandas version and column-index metadata differ. The main notebook continues to use native generation and its own historical alignment rules.

The modelling notebooks load the canonical `data/processed/` and `data/scenarios/` paths. The staging commands create separate files for validation. To reproduce from rebuilt inputs in a separate workspace, place the validated historical Parquets under `data/processed/`, the quarterly tables under `data/scenarios/offshore_capacity_scenarios/` and the supplied 2028 benchmark under `data/scenarios/`.

## Using a fresh data snapshot

Use the supplied processed inputs when reproducing the recorded snapshot. To acquire and analyse a new snapshot while preserving those inputs:

1. Configure your own ENTSO-E key and run both acquisition commands above with fresh raw and processed folders. The first downloads generation and prices; the second downloads installed capacity and actual load. Together they produce six processed ENTSO-E files, including the native-price and hourly-generation companions. They do not download NED solar or reconstruct the offshore scenario assumptions.
2. Open the solar preprocessing notebook with the `.ethesis` kernel. In its initial configuration cell, select your annual NED portal-export folder with `RAW_DIR`. To reproduce the included solar snapshot instead, set `RAW_DIR = None`. Set `OUTPUT_DIR` to the same fresh processed folder as the ENTSO-E outputs. For the acquisition example, the existing configuration variables would be:

   ```python
   RAW_DIR = None  # Use the included solar snapshot; use a Path for your own exports.
   OUTPUT_DIR = PROJECT_DIR / 'data/staging/processed'
   ```

   Run the solar notebook in order. It writes `ned_nl_actual_solar_2017_2025_processed.parquet` and diagnostics. Existing matching solar exports are reused; a differing existing export fails the equality check rather than being silently replaced. The included snapshot reproduces the supplied solar data; obtaining newer provider exports is a separate manual step.
3. Check that the fresh processed folder contains all five main modelling inputs listed above, with the expected columns, units, coverage and timestamps. Keep the supplied scenario files in `data/scenarios/` when using the same scenario assumptions. The capacity-rebuild script converts supplied scenario CSVs to Parquet; it does not obtain new capacity pathways from an API.
4. Preserve the current `data/processed/` directory before adopting the new snapshot. For example, in a separate working copy, rename it to an unused name such as `data/processed_supplied/`, then copy the entire verified fresh processed folder into `data/processed/`. Retain the old folder. Moving the complete snapshot aside prevents old supporting inputs from being mixed with new core inputs. The notebooks do not automatically switch to `data/staging/processed/`; they read the canonical location.
5. Follow [Analysis execution order](#analysis-execution-order): run the primary notebook, then the supplementary notebook. Keep Standard or Full storage for the primary run so the supplementary inputs are saved. Confirm that the supplementary notebook reports the newly completed primary run. Cache validation checks the actual training inputs; changed data can require new fits. Previously saved results remain in their original run directories.
6. If publishing the new input snapshot as the replacement reference, update the affected sizes and checksums in `INPUT_DATA_MANIFEST.json`. The notebooks and downloaders do not read or enforce this manifest. A byte-level checksum difference identifies a different file snapshot; it does not by itself establish that the data values are different or invalid. Fresh API responses can also contain substantive provider revisions, so matching filenames alone do not guarantee reproduction of the recorded results.

## Verifying input data against the reference snapshot

Complete [Setup](#setup) if `.ethesis` has yet to be prepared. Reuse a compatible environment for later verifications. The verifier uses only the Python standard library, while the full research workflow requires the packages in `requirements.txt`.

The manifest provides an optional way to establish whether another checkout or data delivery contains exactly the same files as the reference research inputs. The notebooks and downloaders do not enforce it. [Python/verify_input_data.py](Python/verify_input_data.py) reads files in bounded chunks using only the Python standard library; it does not modify inputs, update checksums, load dataset contents into dataframes or run the analysis.

From the repository root, verify all supplied raw, processed and scenario inputs:

```sh
.ethesis/bin/python Python/verify_input_data.py
```

For a complete matching snapshot, the summary reports 35 matches and exits with status 0. Use `--verbose` to also list each matching file. To check a subset, select `--group raw-entsoe`, `raw-solar`, `processed` or `scenarios`. For example:

```sh
.ethesis/bin/python Python/verify_input_data.py --group raw-entsoe
.ethesis/bin/python Python/verify_input_data.py --group processed
```

To compare a fresh download or rebuild in a different folder without replacing the supplied inputs, combine a group with its candidate directory:

```sh
.ethesis/bin/python Python/verify_input_data.py \
  --group raw-entsoe --directory data/staging/entsoe
.ethesis/bin/python Python/verify_input_data.py \
  --group processed --directory data/staging/processed
```

`--directory` replaces the base folder for that group. For `scenarios`, point it at the directory corresponding to `data/scenarios/`, including its `offshore_capacity_scenarios/` subdirectory. The processed group checks all seven inventoried processed files, including the hourly generation diagnostic. The ENTSO-E workflow produces six of these files and the solar notebook supplies the seventh.

Interpret the results as follows:

- `MATCH`: the file size and SHA-256 checksum match, establishing byte-for-byte identity with the recorded input file.
- `MISSING`: an inventoried file is absent from the selected location. Choose an appropriate group when verifying a partial delivery.
- `DIFFERENT`: the file bytes differ. API revisions, data changes, CSV line endings, or Parquet encoding/metadata can produce this result. It does not by itself mean the data values are different or the file is invalid. If scientific equivalence matters, compare the timestamps, columns, units and values separately, then compare the analytical outputs.
- `UNREADABLE`: the file could not be read. Check access and file availability.

For example, after rebuilding the hourly prices, compare the loaded tables from the repository root. Check the measurement units against the input schema first (EUR/MWh here). Converting both timezone-aware indices to the same UTC precision preserves the delivery timestamps. The assertion checks labels, dtypes, missing values and exact numeric equality.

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

If a source has different numerical precision, justify any tolerance in the measurement units and report what differs. A data-value comparison complements the file checksum and the [scientific result verification](#verifying-scientific-results).

Missing, different or unreadable files produce status 1; invalid arguments or an invalid manifest produce status 2. These statuses apply only to the explicitly invoked verifier and do not block normal notebook execution. Keep the original reference manifest unchanged when checking another dataset: regenerating its checksums first would remove the reference being tested. If adopting a new published reference snapshot, preserve the old manifest and deliberately update the file records and total byte count for the new snapshot.

The repository's `.gitattributes` disables text line-ending conversion under `data/` so the raw CSV/TXT exports and other input files can retain their recorded bytes across platforms. The manifest checks data identity, not software correctness, model reproducibility or permission to redistribute data. All checksums matching is a starting point for reproducing the analysis, rather than a guarantee of identical numerical results on different software or hardware.

## Finding and selecting results

The principal output locations follow this structure. Angle-bracket names are placeholders for actual run-directory names, not values to enter literally.

```text
Python/model/results/
├── price_model_comparison/<primary-run>/
│   ├── revised_2030/
│   └── quarterly_scenarios_2033/<quarterly-run>/
│       ├── thesis_scenario_analysis/<historical-run>/
│       │   ├── figures/
│       │   ├── tables/
│       │   └── hourly/
│       └── merit_order_nuclear_profiles/<dispatch-run>/
│           ├── figures/
│           ├── tables/
│           ├── hourly/
│           ├── models/
│           ├── audit/analysis_manifest.json
│           ├── quarterly_alpha_diagnostics/
│           └── exploratory_analyses/
└── probabilistic_price_comparison/<supplementary-run>/
    ├── figures/
    ├── tables/
    ├── hourly/
    ├── models/
    └── audit/
        ├── analysis_manifest.json
        └── baseline_manifest.json
```

The primary workflow also writes intermediate comparison outputs. Storage mode determines which model and hourly files are populated. Historical performance figures are under `thesis_scenario_analysis`; final scenario figures are under `merit_order_nuclear_profiles`. Supporting exploratory figures and tables are under its `exploratory_analyses` directory. Supplementary figures are saved in that notebook's own run directory. Figures are also displayed in the notebooks when `SHOW_FIGURES = True`.

Each execution writes to timestamped directories. Run identifiers belong to the saved run's provenance; this README does not designate one dated execution as the permanent default. Inspect the new tables, figures, diagnostics and manifests before interpreting differences from another run. Fixed random seeds alone do not guarantee identical results across hardware, backends or dependency changes.

For automatic selection, leave `BASELINE_RUN_DIR = None`. Candidates are ordered by final manifest modification time. The supplementary notebook prints the selected primary and matched historical directories and reports newer incomplete or incompatible runs that it skips. For manual selection, paste the actual final primary directory into the supplementary settings cell:

```python
BASELINE_RUN_DIR = Path(
    'Python/model/results/price_model_comparison/<primary-run>/'
    'quarterly_scenarios_2033/<quarterly-run>/'
    'merit_order_nuclear_profiles/<dispatch-run>'
)
```

Paths relative to the repository root and absolute paths are accepted. Select the final dispatch directory, rather than the top-level primary directory. The supplementary validator checks its manifest, fitting periods, target and dispatch assumptions, matching historical outputs, model/feature specifications and every required scenario export. A compatible source can use Standard, Full or a supported legacy export schema; a Minimal primary run lacks the hourly inputs needed by the supplementary analysis.

To reproduce a particular reported result, use its recorded primary path rather than relying on automatic latest-run selection. The supplementary run's `audit/analysis_manifest.json` records its selected source and configuration, and `audit/baseline_manifest.json` preserves the primary manifest. Keep these records with the exact input snapshots, executed notebooks and supporting module versions.

The supplementary notebook requires the selected primary run's historical predictions, annual tables, manifest and hourly dispatch exports, as well as the original historical inputs. Model seeds and direct package versions are fixed, while execution hardware and resolved indirect dependencies can affect numerical reproducibility. Fresh provider downloads can contain revisions, so retain the input snapshots and the manifests associated with each reported run.

### Download the saved Standard results

On GitHub, open **Releases** and download `thesis-standard-results.zip` from the release assets. The archive contains the completed primary and supplementary Standard runs used for the [reference results](reference_results/README.md), including tables, figures, fitted models, manifests and the primary hourly exports required by the supplementary notebook.

Extract the archive into the repository root so its files land under `Python/model/results/`. To use these results as the primary source, set the following in the supplementary notebook. Use the supplied historical inputs and the installed thesis environment.

```python
BASELINE_RUN_DIR = Path(
    'Python/model/results/price_model_comparison/20261212T160122Z/'
    'quarterly_scenarios_2033/20261212T160135_268335Z/'
    'merit_order_nuclear_profiles/20261212T160347_756169Z'
)
```

Optional `thesis_bundle_<export-id>` directories contain separately prepared result ZIPs and their indexes. Where provided, `BUNDLE_README.md`, `CONTENTS.csv` and `FIGURES.csv` describe the included files, checksums and figure formats. These bundles collect selected completed runs; notebook execution does not create ZIP bundles automatically, and a results bundle need not contain the original input datasets or the complete acquisition workflow.

## Notebook configuration and supporting modules

The notebooks remain the interface for the complete research. Select the existing `.ethesis` kernel, then use **Restart Kernel and Run All** in VS Code or Jupyter. Both notebooks find their modules when launched from the repository root or `Python/model/`; `ENERGY_THESIS_ROOT` can identify the repository from another location. Keep the four supporting `.py` files alongside the notebooks. Importing them does not start a research run, fit models, read the research datasets, create result directories or draw figures. No external Python file needs to be edited or executed manually.

All research settings remain in the notebooks. Initial cells expose `N_JOBS`, `BLAS_THREADS`, `RANDOM_STATE = 42`, `ALLOW_GPU`, `LOW_MEMORY_MODE`, `FEATURE_DTYPE`, `CACHE_RESULTS`, `OUTPUT_STORAGE_MODE`, figure display/closing, DPI and `FIGURE_FORMATS`. `EXPLORATORY_PLOT_SETTINGS` keeps the extracted diagnostic figure sizes, histogram/density settings, trace length, autocorrelation lags and calibration-bin options visible in the primary notebook. `StudyConfig` retains the historical years, target choices, denominator floor and exploratory model options. Later sections retain the relevant model specifications and hyperparameters, scenario/reference years, capacity pathways, demand-growth rates, coal/nuclear rules, dispatch assumptions, bootstrap settings and significance calculations next to their use. Change those visible settings before running the relevant analysis; the imported helpers receive configuration values explicitly.

The resource defaults use up to four available CPU workers, with up to two BLAS threads. `ALLOW_GPU = True` permits supported XGBoost fits to use CUDA after a runtime check; CPU execution and fallback remain available. `LOW_MEMORY_MODE = True` streams hourly scenario exports in batches instead of buffering the complete annual collection in memory. It does not shorten the analytical sample. `FEATURE_DTYPE = 'float32'` separately controls tree-model input precision; retain the recorded dtype when reproducing a run. The primary hypothesis bootstrap retains its separate seed, `48215`, and its settings next to the inference code.

In the primary notebook, `RUN_EXPLORATORY_ANALYSES = True` runs Sections 21–27, including earlier regressions, neural-network comparisons and quantile/probability diagnostics. Set it to `False` to skip those sections while retaining their code and the primary analysis. Options such as `run_random_forest`, `run_linear_quantiles` and `fast_mode` remain in the notebook. Standard storage does not disable calculations or exploratory analyses.

| Module | Responsibility |
| --- | --- |
| `model_io.py` | Schema aliases supplied by the notebook, CSV/Parquet reading, UTC index coercion, source alignment, the technical `ThesisDataLoader` and `PreparedData` container, additional-generation loading, and saved-export reading. Hourly aggregation and target preparation remain fully defined in each notebook and are passed to the loader. |
| `model_runtime.py` | Repository discovery, package-version reporting, CUDA checks, CPU fallback, and exact-fit cache handling. The caller supplies estimator types, workers, dtype, device flag, cache location/namespace and storage policy. |
| `model_storage.py` | Fitted-model saving, historical/scenario export projections, and streamed or buffered annual Parquet writing with compressed CSV fallback. Primary and supplementary exports retain their distinct projection behaviour. |
| `model_plotting.py` | Label formatting and reusable diagnostic rendering. Labels, configuration and figure-finalisation callbacks come from the notebook. |
| `model_shap.py` | Training-background sampling, TreeSHAP decomposition, numerical checks and historical attribution exports. |
| `model_manifest.py` | Run IDs, completion checkpoints, input provenance, backend and artifact inventories. |

Methodological implementations remain visible in the notebooks: strictly trailing price normalisation, solar-overlap estimation and correction, feature construction, capacity timing, demand growth, nuclear and coal profiles, merit-order dispatch, renewable curtailment, residual gas, generation-weighted prices, evaluation and statistical inference. Exploratory model specifications, fitting chronology, HAC inference and neural-network investigations also remain visible. Technical implementations are shared only where equivalent; the primary regressor-only backend handling and supplementary classifier handling, cache namespaces and output projections remain explicit differences.

Cache keys include the software and XGBoost build, runtime numerical libraries, worker settings, actual fitting backend, estimator parameters, target, timestamps, feature order and training values. CUDA entries also include recorded GPU and driver metadata. Existing cache files stay in place. The stronger keys deliberately bypass legacy cache entries and can require a first refit. Existing saved models remain available for their original run. The moved classes are input-loading/result containers; research model and feature classes retain their notebook definitions and serialization identities. `FIT_EVENTS` records the estimator type, training dimensions, backend, cache path and whether each helper call reused or fitted a model. Fits outside that helper, including direct OLS and neural-network investigations, retain their original behaviour. Existing cache files are preserved even when they cannot be loaded; such a fit can be recomputed without replacing that file. Keep the notebooks, supporting modules, input snapshots, environment information and matching output manifests together when reproducing a run.

### Neural-network convergence

The original chronological comparison reports MLP iterations, the iteration cap, final optimizer loss and warning status in `revised_2030/mlp_original_convergence.csv`. An empty warning field indicates a cached fit whose warning history was unavailable. The original model comparison, selection and 2025 evaluation retain the 150-iteration budget.

Set `RUN_MLP_ITERATION_SENSITIVITY` in the initial settings cell to control Section 2.1. It compares caps of 500 and 1,000 using the same model and chronological splits. The separate `revised_2030/mlp_iteration_sensitivity_2024.csv` reports 2024 errors from 2020–2023 fits and optimizer diagnostics from refits through 2024. The sensitivity uses no 2025 scores. Any 150-iteration fit that reached its cap with a warning should be interpreted as the performance achieved under that training budget. It provides limited evidence about how well a longer-trained MLP would compare with the other model families.

### Historical SHAP analysis

Set `RUN_SHAP = True` in the initial settings cell to run Section 7.1 after the final historical tree fits. It reuses the XGBoost and Random Forest models with estimated RestOther, fitted on 2020–2024. Both explain the same reproducible sample of eligible held-out 2025 hours. `SHAP_SAMPLE` defaults to 300 global explanation hours and `SHAP_BACKGROUND_SAMPLE` defaults to 100 training hours. Representative waterfall cases can add up to four held-out hours from observed negative, low, typical and high price regimes. Set `RUN_SHAP = False` to skip interpretation.

Section 7.1 reports interventional TreeSHAP values in dimensionless relative-price units. It checks that each model's baseline equals its background mean prediction and that the baseline plus all contributions reconstruct each explained prediction. The section describes the selected background, the role of feature dependence and the limits of interpreting historical contributions as effects of a capacity change.

Exports use the run's `thesis_scenario_analysis` directory. Figures include global importance, beeswarms, dependence on offshore and onshore wind fractions, solar fraction and demand in GW, offshore dependence coloured by demand or solar fraction, waterfalls and a comparative importance plot. Summary CSVs cover signed and absolute contributions, ranks, normalized importance shares, contribution statistics by price regime, selected timestamps and numerical checks. Full mode also saves per-observation attributions under `hourly/`. Section 20 records the SHAP configuration, sample counts and validation errors under `historical_shap` in the analysis manifest.

## Output storage

Both modelling notebooks expose `OUTPUT_STORAGE_MODE` in their initial settings cell. Choose a mode before starting a run. Standard is the default.

| Mode | Saved outputs |
| --- | --- |
| `'minimal'` | All calculated figures, summary tables, evaluation metrics, hypothesis tests, model specifications, input audits and reproducibility information. |
| `'standard'` | Minimal plus fitted model files. The primary also saves the historical predictions and dispatched feature inputs required to run the probabilistic comparison in a separate session. |
| `'full'` | Standard plus complete hourly predictions, generation dispatch audits and intermediate diagnostics. Compatible new estimator caches can be written when `CACHE_RESULTS = True`. The supplementary also saves historical hourly predictions and hourly scenario predictions for `HOURLY_EXPORT_YEARS`. |

Every mode runs the same calculations, including the selected exploratory analyses. Storage mode controls persistence. Figures retain PNG and SVG exports and also save vector PDF versions, and summary tables remain CSV files. Hourly datasets use Parquet with a compressed CSV fallback. Existing outputs belong to their original runs, and new runs use timestamped output directories.

### Approximate disk space

These are decimal GB for one new run. Main analysis only means `RUN_EXPLORATORY_ANALYSES`, `RUN_SHAP` and `RUN_MLP_ITERATION_SENSITIVITY` are all `False`. Complete means all three are `True`. The combined estimate uses the same mode for both notebooks and gives the range from main-only to complete primary execution.

| Mode | Primary main only (GB) | Primary complete (GB) | Supplementary (GB) | Combined (GB) | Recommended free space |
| --- | ---: | ---: | ---: | ---: | ---: |
| Minimal | 0.06 est. | 0.12 est. | 0.02 est. | — | 1 GB |
| Standard | 1.0 est. | 1.2 est. | 0.05 est. | 1.05–1.25 est. | 2 GB |
| Full | 2.8 est. | 3.2 est. | 0.20 est. | 3.0–3.4 est. | 5 GB without new caches, 6 GB with them |

An earlier complete Standard pair used 0.985 GB for the primary and 0.025 GB for the supplementary. The main analysis tables and figures in a separate Standard run used about 0.06 GB. An older primary run with saved models and detailed hourly outputs used about 2.0 GB. The later SHAP and MLP exports used about 0.01 GB including verification metadata. Supplementary output totalled 0.004 GB for a Minimal run with PNG-only figures at 80 DPI and about 0.17 GB for an older run that exported hourly scenarios for 2025 and 2033. The table gives conservative planning estimates because the saved runs cover different settings. The estimates allow for the current default figure formats and DPI, fitted-model persistence and supplementary Full export years.

The two existing estimator caches occupied about 0.95 GB together. Allow about 1 GB for one set of new Full-mode cache entries if `CACHE_RESULTS` is enabled. Cache use and retained configurations can increase that total. The recommendations add roughly 25% headroom for temporary and intermediate files and run-to-run variation before rounding up to whole GB. This is free space **in addition to** the checkout, its input data, the installed environment and any retained results. The supplied input snapshot is about 0.062 GB within the checkout, and the local `.ethesis` installation occupies about 2 GB. Repeated runs create separate directories and accumulate on disk.

In Standard, the primary saves these comparison inputs at the same paths used by Full:

- `thesis_scenario_analysis/<timestamp>/hourly/matched_historical_price_predictions.parquet`, relative to the quarterly run. It contains the estimated-RestOther specification for 2024 validation and 2025 testing, with `specification`, `split`, `model`, `relative_actual` and `relative_prediction` on a UTC timestamp index.
- `merit_order_nuclear_profiles/<timestamp>/hourly/scenario_dispatch_and_prices_ref_<reference_year>_<year>.parquet`. With the current reference-year and scenario-year defaults, 17 annual files cover the 2024 and 2025 references. They contain scenario identifiers, fitting cutoff, solar-overlap coefficient, demand, offshore capacity, training-support flag, dispatched MW for the eight generation features and the XGBoost and Random Forest point predictions.
- The historical `final_feature_order.csv` and `model_parameters.csv`, the final `all_annual_relative_price_scenarios.csv` and `thesis_five_primary_hypotheses.csv`, and the final `audit/analysis_manifest.json`. These summaries and metadata are retained in every mode.

Standard writes a single reduced scenario export per reference/year. Full writes the complete export at that path. The probabilistic notebook reads either schema and continues to use the canonical historical input datasets to reconstruct its fitting sample. Minimal primary runs do not supply the hourly comparison inputs.

The supplementary output mode can be chosen independently of its primary source's storage mode. For example, a Minimal supplementary run can analyse an existing Standard primary run. Supplementary Standard retains its fitted models and summary outputs, but its own historical quantile/probability arrays and hourly scenario predictions require Full for persistence. The visible `HOURLY_EXPORT_YEARS` setting limits its Full scenario exports; its default is `(2025, 2033)`. The manifests record the selected mode and comparison schema version.

All modes may read an existing exact-fit estimator cache. Standard and Minimal create no new cache files. Standard and Full save fitted models in their run directories.

## Computational backend and run manifests

Set `ALLOW_GPU = False` in either notebook to force CPU execution. With `True`, XGBoost uses CUDA when available and falls back to CPU. CPU and CUDA training can produce different numerical results even with the same seed. The reference tables use CUDA-trained XGBoost, and the verifier flags backend differences.

Open each run's `audit/analysis_manifest.json` for its run ID, settings, completed sections, inputs and hashes, actual fitting and prediction backend, fallback, cache actions, scenario coverage and generated outputs. An interrupted run leaves the status `in_progress` and the last completed checkpoint. A finished run reports `complete` or `complete_reduced` for the configured coverage, or `incomplete` if expected files are missing. The primary core can still supply the supplementary notebook after Section 20 if its required exports are complete. The supplementary manifest fingerprints the specific primary artifacts it reads.

## Verifying scientific results

The [reference results](reference_results/README.md) contain compact scientific CSVs from the verified thesis runs. Use the final primary dispatch directory and the supplementary run directory shown in their completion messages.

```sh
.ethesis/bin/python Python/verify_results.py primary "<final primary dispatch directory>"
.ethesis/bin/python Python/verify_results.py supplementary "<supplementary run directory>"
```

Use the equivalent `.ethesis\Scripts\python.exe` invocation in native PowerShell. Add `--json <new-report-path>` for per-column differences or `--against-run <other-run-directory>` to compare two executions. The current frozen references use CUDA-trained XGBoost. A CPU comparison can quantify differences, while the verifier identifies the backend mismatch. Minimal, Standard and Full all produce the compact reference tables. Consult the run manifest for hourly and fitted-model coverage. References are built separately and stay fixed during notebook execution.

## Scientific figure presentation

`PUBLICATION_STYLE` in each notebook controls manuscript-scale typography, semantic colours, line styles, markers and optional generation-technology hatches. Figures use a white background and 11 pt base text. `FIGURE_FORMATS` defaults to PNG, SVG and PDF; PNG export uses `SAVEFIG_DPI = 300`. Change these presentation settings without altering model or scenario settings.

Historical hourly plots show observations and one estimator per panel, using solid curves. Blue, orange, green and purple identify the four offshore capacity pathways; observations use dark curves. Dashed and dotted lines are reserved mainly for thresholds, benchmarks and sparse reference comparisons. Generation stacks use solid colour fills by default. These presentation choices preserve the original hourly timestamps, spikes and model predictions.

Detailed distribution, sensitivity and comprehensive comparison figures remain available for appendix/reference use. Alternative treatments of Other have separate density, importance and ALE figures, with an additional four-panel ALE overview comparing treatments and estimators. Annual scenario figures separate estimators, seasonal scenario figures separate capacity comparisons, and generation plots distinguish annual TWh from mean hourly demand coverage. Focused heatmaps show the demand-growth interaction, and distribution figures retain their full range. The supplementary notebook includes both a combined January/July overview of observations, XGBoost mean/median and 50%/80% conditional intervals, and focused interval views. Empirical window coverage is reported; these bands are conditional price intervals rather than confidence intervals for an annual mean or scenario effect.

Observed historical prices in future hourly figures provide calendar-aligned context. Offshore expansion effects are assessed against unchanged capacity at the same future year, demand growth, estimator, reference profile and dispatch assumptions. A matched difference is `delta_r = r_expansion - r_unchanged`, in relative-price units, rather than a percentage change in future absolute prices. Generation-weighted relative prices likewise describe hourly price exposure, rather than future EUR/MWh capture prices or revenues. Simulated curtailment and arithmetic residual gas requirements remain distinct from observed curtailment and capacity-constrained feasible generation.

These figures consume results calculated in the notebooks and use their normal figure-saving functions and run directories. **Restart Kernel and Run All** executes the configured analytical workflow and saves its figures; it is not a figure-only command. Save the executed notebook separately to retain the displayed outputs. A figure-only refresh requires the matching saved plotting inputs or a still-live kernel with those results available. Standard does not persist every intermediate array, so it cannot regenerate every plot independently from CSV/Parquet exports alone.

## Citation

Citation metadata for the research software is provided in [CITATION.cff](CITATION.cff). When using the code in academic work, cite the software and identify the version or revision used. Cite ENTSO-E, NED and any other original data sources separately where applicable. A release DOI or public repository URL can be added to the citation metadata when available.

## Licence

The original project software and its associated software documentation are licensed under the [MIT License](LICENSE). Reuse, modification and redistribution are permitted subject to retaining the copyright and licence notice; the software is supplied without warranty.

This software licence does not relicense third-party datasets, provider material, reference documents, artwork or dependencies. Those materials remain subject to their own terms. Dataset availability in a local checkout does not establish permission to redistribute it.
