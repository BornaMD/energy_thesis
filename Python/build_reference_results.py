"""Build a reference pack from an explicitly reviewed, matched pair of notebook runs."""

import argparse
import json
from pathlib import Path
import shutil

import pandas as pd

from verify_results import ROOT, checksum, read_json, run_paths, run_profile


scenario = ['reference_year','year','scenario','demand_assumption']
variants = [*scenario, 'model']
fit = ['model','specification','split']
ratios = ['reference_year','year','demand_assumption']
# An empty key list means the verifier compares rows in their saved order.
TABLE_SCHEMAS = {
    'primary': {
        'selection': {
            'model_selection_2024': ['method','model'],
        },
        'historical': {
            'final_feature_order': [],
            'model_parameters': fit,
            'historical_model_comparison': fit,
            'monthly_historical_errors': [*fit,'month'],
            'historical_offshore_capture_prices_and_weighted_relative_distributions': ['year','series'],
        },
        'dispatch': {
            'forward_model_parameters': ['model'],
            'model_fit_cutoffs_and_alpha': ['purpose'],
            'all_annual_relative_price_scenarios': variants,
            'annual_generation_balance': scenario,
            'descriptive_seasonal_price_distributions': [*variants,'season'],
            'thesis_2033_scenario_summary': variants,
            'thesis_rvo_fixed_capacity_2033': [*ratios,'model','scenario'],
            'scenario_backtest_2025_price_distributions': ['reference_year','test_year','model','demand_assumption'],
            'thesis_five_primary_hypotheses': ['hypothesis'],
        },
    },
    'supplementary': {'supplementary': {
        'probabilistic_model_fits': ['fit_end_year','estimator'],
        'matched_fitting_contexts': ['fit_end_year'],
        'historical_point_comparison': ['split','model'],
        'historical_pinball_and_quantile_calibration': ['split','model','quantile'],
        'historical_interval_coverage': ['split','model','nominal_coverage'],
        'historical_probability_scores': ['split','event','model'],
        'historical_probability_reliability_bins': ['event','model','bin'],
        'historical_coherence_checks': ['split'],
        'scenario_annual_point_distributions': variants,
        'scenario_annual_conditional_quantiles_and_support': scenario,
        'scenario_annual_event_probabilities': [*variants,'event'],
        'retrospective_2025_event_frequency_comparison': [*variants,'event'],
        'retrospective_2025_point_distribution_comparison': variants,
        '2033_rvo_vs_fixed_conditional_width_contrasts': ratios,
        '2033_rvo_vs_fixed_event_probability_contrasts': [*ratios,'event','model'],
        '2033_rvo_vs_fixed_point_distribution_contrasts': [*ratios,'model'],
        'original_five_primary_hypotheses_unchanged': ['hypothesis'],
    }},
}
IGNORE_FIT_COLUMNS = ['seconds_including_cache','backend','fit_id','action','requested_backend','prediction_backend',
              'cpu_fallback','fallback_reason','cache_key']


def build(primary, supplementary, repository, evidence, report):
    """Create the reference CSVs and catalogue from reviewed notebook outputs.

    `primary` is the primary dispatch directory and `supplementary` is the
    paired probabilistic run. Write the selected tables into `repository`.
    Use `evidence` to validate older runs against their saved verification
    records, when supplied. Record `report` as the source of the review.
    """
    provenance = read_json(ROOT / 'INPUT_DATA_MANIFEST.json')
    hashes = {e['path']: e['sha256'] for e in provenance['files'] if e['path'].startswith('data/processed/')
              and not e['path'].endswith(('generation_by_type_2016_2025_hourly.parquet','prices_2016_2025_native.parquet'))}
    scenarios = {e['path']: e['sha256'] for e in provenance['files'] if e['path'].endswith(
        ('all_capacity_scenarios.parquet', 'offshore_wind_capacity_2028_summary.parquet','park_capacity_events_quarterly.csv'))
        and e['path'].startswith('data/scenarios/')}
    if evidence:
        recorded_hashes = read_json(evidence / 'execution_status.json')['protected_sha256']
        if any(recorded_hashes.get(p) != h or checksum(ROOT/p) != h for p,h in {**hashes, **scenarios}.items()):
            raise ValueError('Canonical input hashes disagree with the legacy verification record')
    def label(p):
        """Record a repository-relative path, or a filename for external evidence."""
        return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name
    data = {'schema_version':1,'purpose':'Frozen compact comparisons against the verified current thesis specification.',
            'scientific_tolerance':{'atol':1e-8,'rtol':1e-8,
                'evidence':label(report),
                'scope':'Same-backend numerical regression criterion from the verified modularisation, not a practical-effect threshold.'},
            'input_manifest_sha256':checksum(ROOT/'INPUT_DATA_MANIFEST.json'), 'analyses':{}}
    for analysis, run in (('primary',primary),('supplementary',supplementary)):
        manifest, directories = run_paths(analysis,run)
        profile = run_profile(analysis,manifest,directories)
        if evidence:
            if not profile['versions']:
                companion_manifest, companion_dirs = run_paths('supplementary', supplementary)
                profile['versions'] = run_profile('supplementary', companion_manifest, companion_dirs)['versions']
            profile['inputs'] = {**hashes, **scenarios} if analysis == 'primary' else hashes
            profile['prediction'] = ['cpu']
        source_audit = evidence / f'{analysis}_execution_audit.json' if evidence else run / 'audit' / 'analysis_manifest.json'
        if evidence:
            events = read_json(source_audit)['cache_events']
            devices = sorted({e['backend'] for e in events if e['estimator'].startswith('XGB')})
            if not devices or devices != profile['xgboost_fitting']:
                raise ValueError(f'Legacy backend evidence does not agree with the {analysis} run')
        else:
            if manifest.get('status') not in {'complete', 'complete_reduced'}:
                raise ValueError(f'The {analysis} run has no completed manifest')
            if not profile['inputs'] or not profile['xgboost_fitting']:
                raise ValueError(f'The {analysis} run lacks input or fitting provenance')
        records = {'source_run':label(run),'verification_report':label(report),
                   'backend_evidence':label(source_audit),'profile':profile,'tables':[],
                   'known_tables':{},'specification':{
                       k:manifest[k] for k in ('normalisation','reference_years','capacity_paths','growth_rates',
                       'historical_fit_end_year','forward_fit_end_year','dispatch_policy','hypotheses','target',
                       'feature_order','fit_alphas','training_hours','fixed_tree_parameters','quantiles','thresholds')
                       if k in manifest}}
        for scope, entries in TABLE_SCHEMAS[analysis].items():
            source_dir = directories[scope]
            target_dir = repository/analysis/scope
            target_dir.mkdir(parents=True, exist_ok=True)
            records['known_tables'][scope]=sorted(p.name for p in source_dir.glob('*.csv'))
            for name, keys in entries.items():
                source= source_dir/f'{name}.csv'
                dest=target_dir/source.name
                ignore=IGNORE_FIT_COLUMNS if name=='probabilistic_model_fits' else []
                frame=pd.read_csv(source,float_precision='round_trip').drop(columns=ignore,errors='ignore')
                if keys and frame.duplicated(keys).any():
                    raise ValueError(f'{source}: duplicate row identifiers {keys}')
                if ignore:
                    pd.read_csv(source,dtype=str,keep_default_na=False).drop(columns=ignore,errors='ignore').to_csv(dest,index=False)
                else:
                    shutil.copyfile(source,dest)
                numeric=[col for col in frame.select_dtypes(include='floating')
                         if col not in keys and col not in ('relative_threshold','nominal_coverage','annual_demand_growth','growth_rate','historical_capacity_effect','high_capacity_effect')]
                coverage={key:sorted(frame[key].dropna().unique().tolist()) for key in ('reference_year','year','scenario','demand_assumption','split') if key in frame}
                records['tables'].append({'scope':scope,'name':source.name,'source':label(source),
                    'source_sha256':checksum(source),'sha256':checksum(dest),'columns':list(frame),'rows':len(frame),
                    'key':keys,'numeric_columns':numeric,'atol':1e-8,'rtol':1e-8,
                    'ignore_columns':ignore,'coverage':coverage})
        if analysis=='primary':
            records['specification']['feature_order'] = pd.read_csv(directories['historical']/'final_feature_order.csv').feature.tolist()
            records['known_tables']['selection']+=['mlp_original_convergence.csv','mlp_iteration_sensitivity_2024.csv']
            records['known_tables']['historical'] += [f'shap_{name}.csv' for name in (
                'feature_importance','model_rank_comparison','focus_contributions','contributions_by_price_category',
                'waterfall_observations','explanation_sample','training_background','additivity')]
        data['analyses'][analysis]=records
    (repository/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')

def main():
    """Validate the requested run pair and write a candidate to a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-run', required=True, type=Path)
    parser.add_argument('--supplementary-run', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path, help='New directory for review')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--legacy-evidence', type=Path, help='Saved modularisation verification directory')
    group.add_argument('--reviewed-report', type=Path, help='Independent verification report for completed current runs')
    args = parser.parse_args()
    evidence = args.legacy_evidence.resolve() if args.legacy_evidence else None
    report = evidence / 'REPORT.md' if evidence else args.reviewed_report.resolve()
    primary, supplementary = args.primary_run.resolve(), args.supplementary_run.resolve()
    output = args.output_dir.resolve()
    try:
        if not report.is_file():
            raise ValueError('The verification report is missing')
        supplementary_manifest = read_json(supplementary / 'audit' / 'analysis_manifest.json')
        paired = supplementary_manifest['baseline_primary_run']
        if Path(paired).resolve() != primary:
            raise ValueError('The supplementary source must derive from the specified primary run')
        if not evidence:
            primary_id = read_json(primary / 'audit' / 'analysis_manifest.json').get('run_id')
            linked_id = supplementary_manifest.get('primary_source', {}).get('run_id')
            if not primary_id or primary_id != linked_id:
                raise ValueError('The run identifiers do not establish the primary and supplementary pairing')
        if evidence:
            check = read_json(evidence / 'execution_status.json')
            if (check.get('status') != 'completed'
                    or Path(check['primary_baseline']).resolve() != primary
                    or Path(check['supplementary_output']).resolve() != supplementary):
                raise ValueError('The legacy verification record identifies a different or incomplete run pair')
        output.mkdir(parents=True, exist_ok=False)
        build(primary, supplementary, output, evidence, report)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f'Unable to build references: {exc}\n')
    print(f'Reference candidate written to {output}')


if __name__ == '__main__':
    main()
