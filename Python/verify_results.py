"""Verify compact thesis tables against a read-only reference or another run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMERICAL_PACKAGES = ('python', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'statsmodels', 'xgboost')


def checksum(path):
    """Return the SHA-256 checksum of the result file at `path`."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    """Read a UTF-8 JSON file into Python values."""
    return json.loads(path.read_text(encoding='utf-8'))


def run_paths(analysis, run):
    """Read the run manifest and locate the result tables for `analysis`.

    For the primary analysis, locate the matching historical and selection
    tables relative to the final dispatch directory `run`. For the supplementary
    analysis, use the tables in `run` itself.
    """
    manifest = read_json(run / 'audit' / 'analysis_manifest.json')
    if analysis == 'supplementary':
        return manifest, {'supplementary': run / 'tables'}
    quarterly = run.parents[1]
    matches = sorted((quarterly / 'thesis_scenario_analysis').glob('*/tables'))
    historical = [p for p in matches if (p / 'final_feature_order.csv').is_file()]
    # Keep a missing historical directory reportable as missing result files.
    if len(historical) > 1:
        raise ValueError(f'Ambiguous historical results next to {run}')
    return manifest, {'dispatch': run / 'tables', 'selection': run.parents[3] / 'revised_2030',
                      'historical': historical[0] if historical else quarterly / 'thesis_scenario_analysis'}


def run_profile(analysis, manifest, paths):
    """Extract the execution settings used to compare results for `analysis`.

    Read from the run `manifest` and use the table directories in `paths`
    for older metadata and, for the supplementary analysis, the selected
    primary run's backend record.
    """
    environment = manifest.get('environment', {})
    versions = environment.get('versions', manifest.get('versions', {}))
    backend = manifest.get('backend', {})
    if analysis == 'primary':
        backend = manifest.get('primary_core_backend', backend)
    fitting = backend.get('fitting_by_estimator')
    settings = manifest.get('settings', {})
    legacy = manifest.get('computational_resources', {})
    if fitting is not None:
        xgb = sorted({device for key, devices in fitting.items() if key.startswith('XGB') for device in devices})
    elif analysis == 'primary':
        legacy_xgb = legacy.get('forward_training_backends', {}).get('XGBoost')
        xgb = [legacy_xgb] if legacy_xgb else []
    else:
        fits = paths['supplementary'] / 'probabilistic_model_fits.csv'
        if fits.is_file():
            frame = pd.read_csv(fits)
            xgb = sorted(frame.loc[frame.estimator.str.startswith(('quantile_', 'xgb_')), 'backend'].unique())
        else:
            xgb = []
    baseline = manifest.get('baseline_primary_run')
    baseline_backends = {}
    if baseline:
        baseline_manifest = paths['supplementary'].parent / 'audit' / 'baseline_manifest.json'
        if baseline_manifest.is_file():
            baseline_backends = read_json(baseline_manifest).get('computational_resources', {}).get(
                'forward_training_backends', {})
    return {'xgboost_fitting': xgb, 'versions': {p: versions[p] for p in NUMERICAL_PACKAGES if p in versions},
            'xgboost_build': environment.get('xgboost_build'), 'gpus': environment.get('gpus'),
            'os': environment.get('os'), 'workers': settings.get('workers', legacy.get('cpu_workers',
                         manifest.get('fixed_tree_parameters', {}).get('n_jobs'))),
            'blas_threads': settings.get('blas_threads'),
            'feature_dtype': settings.get('feature_dtype', legacy.get('tree_feature_dtype')),
            'random_seed': settings.get('random_seed', legacy.get('random_state',
                           manifest.get('fixed_tree_parameters', {}).get('random_state'))),
            'prediction': backend.get('prediction'),
            'baseline_forward_fitting': baseline_backends,
            'inputs': {r['path']: r['sha256'] for r in manifest.get('inputs', [])},
            'output_mode': manifest.get('output_mode', manifest.get('output_storage', {}).get('mode'))}


def compare_profiles(reference, actual):
    """Compare a run's execution metadata with the reference metadata.

    Return fields with known differences and fields lacking enough information
    for a comparison. This distinguishes a confirmed mismatch from an older
    run with incomplete records.
    """
    differences, unknown = [], []
    for field in ('xgboost_fitting', 'os', 'workers', 'blas_threads', 'feature_dtype', 'random_seed',
                  'xgboost_build', 'prediction', 'baseline_forward_fitting', 'gpus'):
        left, right = reference.get(field), actual.get(field)
        if field == 'baseline_forward_fitting' and not left and not right:
            continue
        if field == 'gpus' and 'cuda' not in reference.get('xgboost_fitting', []):
            continue
        if left is None or right is None or (field in {'xgboost_fitting', 'gpus'} and not (left and right)):
            unknown.append(field)
        elif left != right:
            differences.append(field)
    for name in NUMERICAL_PACKAGES:
        left, right = reference['versions'].get(name), actual['versions'].get(name)
        if left is None or right is None:
            unknown.append(name)
        elif left != right:
            differences.append(name)
    if reference.get('inputs') and actual.get('inputs'):
        for name, value in reference['inputs'].items():
            if actual['inputs'].get(name) != value:
                differences.append(f'input:{name}')
        differences.extend(f'input:{name}' for name in sorted(set(actual['inputs']) - set(reference['inputs'])))
    else:
        unknown.append('input hashes')
    return {'status': 'different' if differences else 'partially documented' if unknown else 'comparable',
            'different_fields': differences, 'unknown_fields': unknown}


def read_table(path, ignore):
    """Read `path` as text so identifiers stay exact, then drop the columns in `ignore`."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return frame.drop(columns=ignore, errors='ignore')


def compare_table(reference, actual, spec):
    """Compare two saved CSV tables using the column definitions in `spec`.

    Align `actual` to `reference` by the recorded row keys, or by row order
    when there are no keys. Check labels and identifiers exactly and apply the
    specified tolerances to designated numeric columns. Report schema or
    coverage differences separately from value differences.
    """
    ignored = spec.get('ignore_columns', [])
    left = read_table(reference, ignored)
    right = read_table(actual, ignored)
    cols = list(left)
    if cols != spec['columns'] or list(right) != cols:
        return {'status': 'structure', 'expected_columns': spec['columns'], 'actual_columns': list(right)}
    if 'rows' in spec and len(left) != spec['rows']:
        raise ValueError(f'Reference table row count disagrees with its manifest: {reference}')
    keys = spec['key']
    if keys:
        left = left.set_index(keys)
        right = right.set_index(keys)
        if not left.index.is_unique or not right.index.is_unique:
            return {'status': 'structure', 'issue': 'nonunique row identifiers'}
        missing = left.index.difference(right.index)
        extra = right.index.difference(left.index)
        if len(missing) or len(extra):
            return {'status': 'coverage', 'missing_rows': len(missing), 'unexpected_rows': len(extra),
                    'missing_examples': missing[:5].tolist(), 'unexpected_examples': extra[:5].tolist()}
        right = right.reindex(left.index)
    elif len(left) != len(right):
        return {'status': 'structure', 'expected_rows': len(left), 'actual_rows': len(right)}
    if left.equals(right):
        return {'status': 'match', 'rows': len(left)}
    changes = {}
    beyond = False
    for name in left:
        a, b = left[name], right[name]
        if a.equals(b):
            continue
        if name not in spec['numeric_columns']:
            delta = a.ne(b).to_numpy()
            i = np.flatnonzero(delta)[0]
            changes[name] = {'exact_differences': int(delta.sum()), 'example_row': left.index[i],
                             'reference': a.iloc[i], 'actual': b.iloc[i]}
            beyond = True
            continue
        try:
            a = pd.to_numeric(a.replace('', np.nan), errors='raise').to_numpy(float)
            b = pd.to_numeric(b.replace('', np.nan), errors='raise').to_numpy(float)
        except ValueError:
            return {'status': 'structure', 'issue': f'Non-numeric value in {name}'}
        close = np.isclose(b, a, rtol=spec['rtol'], atol=spec['atol'], equal_nan=True)
        changed = ~(np.equal(a, b) | (np.isnan(a) & np.isnan(b)))
        if not changed.any():
            continue
        finite = np.isfinite(a) & np.isfinite(b) & changed
        entry = {'different': int(changed.sum()), 'beyond_tolerance': int((~close).sum()),
                 'sign_reversals': int(((np.sign(a) * np.sign(b)) == -1).sum())}
        if finite.any():
            indices = np.flatnonzero(finite)
            i = indices[np.argmax(np.abs(b[indices] - a[indices]))]
            entry.update(max_absolute_difference=float(abs(b[i] - a[i])), example_row=left.index[i],
                         reference=float(a[i]), actual=float(b[i]))
        changes[name] = entry
        beyond |= not close.all()
    return {'status': 'beyond_tolerance' if beyond else 'within_tolerance' if changes else 'match',
            'rows': len(left), 'columns': changes}


def verify(analysis, run, references, against=None):
    """Check a saved analysis and return a report without writing to the run.

    `analysis` selects the primary or supplementary table catalogue under
    `references`. Compare the saved `run` against those reference files by
    default. Supply `against` to read values from another saved run using the
    same table catalogue. Report execution settings, coverage and table results.
    """
    catalogue = read_json(references / 'manifest.json')
    if catalogue['schema_version'] != 1:
        raise ValueError('Unsupported reference results schema')
    reference = catalogue['analyses'][analysis]
    actual_manifest, actual_dirs = run_paths(analysis, run)
    actual = run_profile(analysis, actual_manifest, actual_dirs)
    if against:
        peer_manifest, peer_dirs = run_paths(analysis, against)
        peer = run_profile(analysis, peer_manifest, peer_dirs)
    else:
        peer = reference['profile']
        peer_dirs = {}
    profile = compare_profiles(peer, actual)
    reports = {}
    for spec in reference['tables']:
        scope, name = spec['scope'], spec['name']
        if PurePosixPath(name).name != name or scope not in actual_dirs:
            raise ValueError(f'Invalid reference table path: {scope}/{name}')
        current = actual_dirs[scope] / name
        expected = (peer_dirs[scope] / name if against else references / analysis / scope / name)
        if not against and (not expected.is_file() or checksum(expected) != spec['sha256']):
            raise ValueError(f'Reference file missing or modified: {expected}')
        if not current.is_file() or not expected.is_file():
            reports[f'{scope}/{name}'] = {'status': 'missing', 'actual_exists': current.is_file(),
                                          'reference_exists': expected.is_file()}
        else:
            rules = {key: value for key, value in spec.items() if not (against and key == 'rows')}
            reports[f'{scope}/{name}'] = compare_table(expected, current, rules)
    known = reference['known_tables']
    unexpected = [f'{scope}/{p.name}' for scope, directory in actual_dirs.items()
                  for p in sorted(directory.glob('*.csv'))
                  if p.name not in known[scope]
                  and (scope != 'historical' or not p.name.startswith('shap_'))
                  and (scope != 'selection' or p.name != 'mlp_iteration_sensitivity_2024.csv')]
    # These are mode-aware checks from the analysis manifest. The compact references themselves
    # are present in every storage mode. Optional non-reference tables and hourly data are outside scope.
    missing_artifacts = actual_manifest.get('missing_outputs', [])
    status = actual_manifest.get('status', 'legacy manifest; completion not recorded')
    return {'analysis': analysis, 'run': str(run), 'against': str(against) if against else 'frozen reference',
            'run_status': status, 'output_mode': actual['output_mode'], 'configuration': profile,
            'unexpected_tables': unexpected, 'missing_run_artifacts': missing_artifacts,
            'missing_scenario_year_pairs': actual_manifest.get('missing_scenario_year_pairs', []),
            'unexpected_scenario_year_pairs': actual_manifest.get('unexpected_scenario_year_pairs', []),
            'tables': reports}


def main():
    """Run the requested comparison, print its summary and return a CLI status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', choices=('primary', 'supplementary'))
    parser.add_argument('run', type=Path, help='Primary final dispatch directory or supplementary run directory')
    parser.add_argument('--against-run', type=Path, help='Compare two existing runs using the same table schema')
    parser.add_argument('--reference-dir', type=Path, default=ROOT / 'reference_results')
    parser.add_argument('--json', type=Path, help='Write a detailed comparison report to a new file')
    args = parser.parse_args()
    try:
        result = verify(args.analysis, args.run.resolve(), args.reference_dir.resolve(), args.against_run)
        if args.json:
            with args.json.open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2, default=str)
                stream.write('\n')
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f'Unable to verify results: {exc}\n')
    print(f"Configuration: {result['configuration']['status']} | execution: {result['run_status']}")
    for key in ('different_fields', 'unknown_fields'):
        if result['configuration'][key]:
            print(f"  {key}: {', '.join(result['configuration'][key])}")
    for artifact, info in result['tables'].items():
        print(f"{info['status']:18} {artifact}")
    coverage_fields = ('missing_scenario_year_pairs', 'unexpected_scenario_year_pairs')
    for field in ('unexpected_tables', 'missing_run_artifacts', *coverage_fields):
        for path in result[field]:
            print(f'{field:18} {path}')
    failure = (any(info['status'] not in {'match', 'within_tolerance'}
                   for info in result['tables'].values())
               or result['unexpected_tables'] or result['missing_run_artifacts']
               or any(result[field] for field in coverage_fields)
               or result['run_status'] in {'in_progress', 'incomplete'})
    return 1 if failure else 2 if result['configuration']['status'] == 'different' else 0


if __name__ == '__main__':
    raise SystemExit(main())
