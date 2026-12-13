QUARTERLY DUTCH OFFSHORE WIND CAPACITY SCENARIOS | 27 November 2026

Four scenarios, 2025 Q1 to 2033 Q4 inclusive. 36 rows per scenario; 144 combined. All original annual Q4 capacity totals retained. The original files and historical ENTSO-E data remain unchanged.

The original six fields are retained: scenario, capacity_mw, existing_capacity_mw, added_capacity_mw, nameplate_capacity_mw, year. Two new fields: quarter (1-4) and timestamp (UTC quarter start). capacity_mw is the usable installed capacity assumed available from timestamp until the next quarter. It is not observed production or guaranteed availability. Nameplate and grid-usable capacity are distinguished as in the prior file. The original 2028 capacity (6267.5 usable, 6322.5 nameplate MW) is retained for all three project-based scenarios. The linear growth scenario uses 125 MW at the start of every quarter from 2026 (net 500 MW/year, no separate retirements). All scenarios start at 4747.5 MW in 2025.

Timing conventions: sourced quarters begin on the first day of the specified quarter, UTC midnight (a modelling approximation, not a precise commissioning time). Only-year additions use Q3 (1 July); retirement years use Q1 (1 January) as in the preceding example. Ecowende is assigned to Q3 2026 within RVO's 2026-27 window; OranjeWind to Q3 2027. These are assumptions, not published quarters. For Alpha, use RVO Q3 2029 in RVO and accelerated scenarios; the Visser adapted pathway keeps the assumed equal 1 GW split in 2030 and 2031, each Q3. Gamma A and B use RVO Q2 2032 in the RVO scenario; accelerated Gamma retains indicative Q3 2031. Zeevonk developer schedule gives 1 GW in 2029 and 1 GW in 2032; assign first phase Q4 2029 using the original RVO Beta commissioning quarter as a proxy (not phase-specific confirmation); second phase Q3 2032 assumed. Exclude 500 MW system integration capacity. Visser scenario is adapted to the developer phase schedule, not an exact reproduction of the chart. Retirements of Amalia and Egmond follow Visser's assumed years across the three project scenarios. The accelerated scenario is an optimistic sensitivity, not a forecast: retain previously assumed 2 GW Nederwiek each year 2030-32 and 4 GW Doordewind in 2032. RVO lists two 2 GW Doordewind sites with dates undetermined, whereas Energietransitie.nl lists only 2 GW in 2032. Bringing both online in 2032 is deliberately optimistic. No new solar capacity or battery storage assumptions are introduced.

Sources checked 27 November 2026:
https://english.rvo.nl/topics/offshore-wind-energy/new-offshore-wind-farms (page states checked 19 August 2026)
https://energietransitie.nl/soorten-energie/windenergie/windenergie-op-zee/waar-staan-en-komen-de-windparken-op-zee
https://www.vattenfall.nl/over-vattenfall/onze-parken/onze-windparken/windpark-zeevonk/
User-provided tasks for now..pdf p.1, Martien Visser/ENTRANCE chart.
Park-level event CSV contains source, effective timestamp, capacity deltas, timing status and assumptions.

For use in the notebook: use capacity_mw as an hourly step function using a backward merge_asof on timestamp, separately per scenario, or a many-to-one join using year AND quarter. Do NOT merge on year only; that duplicates hours or incorrectly applies year-end capacity for the full year. Do not forward-fill beyond 2033-12-31. Use UTC timestamps (convert from the actual source timezone if timestamps are local). The simulation itself must use timestamp-dependent capacity, not a single annual scalar. Annual_capacity_summary.csv provides hours-weighted annual means for reporting, not a replacement for quarterly simulation.

Validation: all 144 quarterly rows, original Q4 values, capacity identities, and unique chronological quarters checked; low-level Parquet schema and payload decoded and compared; CSV-based hourly merge tested for each scenario covering all hours 2025-2033. No missing capacities, no duplicated hours. RVO boundary checks at 2029-07-01 and 2029-10-01 passed. The supplied Parquets have CSV equivalents.

To reconstruct the four quarterly scenario Parquet files and their combined dataset from the supplied CSVs, use the repository's .ethesis environment and run the following command from the repository root.

Linux, macOS or WSL:
    .ethesis/bin/python Python/preprocessing/rebuild_capacity.py --output-dir data/staging/rebuilt/scenarios

Native Windows PowerShell:
    .\.ethesis\Scripts\python.exe Python/preprocessing/rebuild_capacity.py --output-dir data/staging/rebuilt/scenarios

The script validates each Parquet by reading it back. Use a fresh output directory to preserve the canonical inputs. The separately supplied original 2028 benchmark remains an input and is outside this reconstruction.
