# Reference results

This pack freezes 15 primary and 17 supplementary CSV tables from the matched runs verified in the December 12 modularisation check. Their scientific results also matched the earlier thesis result runs within the documented tolerances. The catalogue records the exact source run, original file, input and table checksums, model settings, software, device evidence, ordered columns, row keys and expected coverage. The legacy evidence establishes CUDA training for XGBoost and CPU fitting for the other estimator families. It does not record GPU model or driver in a form that can be attributed to every fitted estimator.

The primary pack covers model selection, exact feature ordering, historical evaluation, generation balance, distributions, scenario contrasts and the five hypotheses. The supplementary pack covers point, quantile and probability evaluation, reliability, scenario distributions and expected event-hours. It also checks the inherited hypothesis results. The model-fit CSV comparison projects out elapsed time, backend, fallback and cache bookkeeping columns. Those are available in the source run's audit. Hourly predictions, model binaries, figures, SHAP and MLP sensitivities fall outside the frozen scientific reference scope.

## Verify a run

From the repository root with the installed thesis environment, use the primary final dispatch directory and the supplementary run directory.

```sh
.ethesis/bin/python Python/verify_results.py primary "<final primary dispatch directory>"
.ethesis/bin/python Python/verify_results.py supplementary "<supplementary run directory>"
```

On native Windows, use `.\.ethesis\Scripts\python.exe` in place of `.ethesis/bin/python`. Add `--json <new-file>` for per-column deltas and examples. Add `--against-run <other-run-directory>` to compare two executions of the same analysis. All storage modes produce the compact tables. The analysis manifest checks the separate, mode-dependent output expectations.

The verifier aligns keyed rows and checks feature order, schemas, identifiers, categorical and integer values exactly. For designated floating-point results it uses absolute and relative tolerances of `1e-8`, the prior full-precision same-backend regression criterion. For each value it tests `|actual − reference| ≤ atol + rtol × |reference|`. This tolerance is a reproducibility check. Scientific relevance depends on the metric and research conclusion. Broader differences in year, scenario, demand pathway or other row identifiers are reported as coverage differences. Extra CSVs are reported in the managed output directories against the known table inventory. The output also reports missing reference tables and missing mode-specific artifacts recorded by the run.

Exit code 0 means the selected tables passed and there were no known configuration mismatches. Legacy unknown fields remain visible as partially documented. Exit code 1 means an output, coverage, completion or numerical check failed. Exit code 2 means invalid inputs or known incompatible computational settings when the outputs otherwise passed. The same tolerances apply across backends, and the verifier reports configuration differences. [Computational backend settings](../README.md#computational-backend-and-run-manifests)

## Build a reference candidate explicitly

Use [build_reference_results.py](../Python/build_reference_results.py) after reviewing a matched pair of executions and verifying their scientific outputs. The builder reads the saved CSVs and derives columns, row counts, comparison rules and checksums from them. It creates a new directory and refuses an existing destination. No notebook updates the references during execution.

To regenerate the frozen pack from its original saved runs, point the builder to the `source_run` paths in `manifest.json` and the directory that holds the recorded verification evidence.

```sh
.ethesis/bin/python Python/build_reference_results.py \
  --primary-run "<verified primary dispatch directory>" \
  --supplementary-run "<verified supplementary directory>" \
  --legacy-evidence Python/model/results/modularisation_verification/20261212T155124Z \
  --output-dir data/staging/reference_candidate
```

For current runs with expanded manifests, supply `--reviewed-report <verification-report>` in place of `--legacy-evidence`. Review the candidate against the archived evidence and document any scientific differences before explicitly adopting it. A checkout without the original generated run directories can still verify against the compact frozen files here.
