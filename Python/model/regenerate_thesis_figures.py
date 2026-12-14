"""Render publication figures from the matched 13 December 2026 Standard runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

import model_plotting as plots


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'Python/model/results'
PRIMARY = RESULTS / 'price_model_comparison/20261213T174241Z'
FINAL = PRIMARY / 'quarterly_scenarios_2033/20261213T174241_037251Z/final_scenario_analysis/20261213T174241_037356Z'
SUPPLEMENTARY = RESULTS / 'probabilistic_price_comparison/20261213T182550Z'
STYLE = plots.PUBLICATION_STYLE
MISSING_INPUTS = {
    'Historical density sensitivity panels': 'Hourly holdout predictions for the alternative Other treatments.',
    'Earlier Section 10 retrospective histogram': 'Hourly 2025 simulation from that section’s earlier generation baseline.',
    'Supplementary historical intervals and precision–recall': 'Hourly conditional quantiles and classifier probabilities.',
}


def read_table(run, name):
    return pd.read_csv(run / 'tables' / f'{name}.csv', float_precision='round_trip')


def read_scenario(reference, year, paths, growths, prediction_columns, *, weights=False):
    """Read the exact Standard-run scenario and columns needed by the figure."""
    path = FINAL / 'hourly' / f'scenario_dispatch_and_prices_ref_{reference}_{year}.parquet'
    columns = ['reference_year', 'year', 'scenario', 'demand_assumption', *prediction_columns]
    if weights:
        columns.append('dispatched__offshore_wind_mw')
    hourly = pd.read_parquet(path, columns=columns, filters=[
        ('reference_year', '=', reference), ('year', '=', year),
        ('fit_end_year', '=', 2024 if year == 2025 else 2025),
        ('scenario', 'in', list(paths)), ('demand_assumption', 'in', list(growths))])
    if hourly.empty:
        raise ValueError(f'No matching hourly rows in {path}')
    return hourly.rename(columns={'dispatched__offshore_wind_mw': 'offshore_dispatched_mw'})


def primary_figures(manifest, save):
    historical = PRIMARY / manifest['relative_result_roots']['historical']
    paths = manifest['capacity_paths']
    models = manifest['scenario_estimators']
    ref = manifest['primary_reference_year']
    tz = manifest['model_specification']['calendar_timezone']
    growths = manifest['primary_growth_rates']
    rates = manifest['growth_rates']
    coal = manifest['coal_exit_year']
    pred_cols = {model: 'relative_prediction__' + model.lower().replace(' ', '_') for model in models}
    names = {
        'annual': 'all_annual_relative_price_scenarios',
        'price_baseline': 'modelled_reference_year_price_baselines',
        'tech': 'annual_generation_and_displacement_by_technology',
        'tech_baseline': 'modelled_reference_year_technology_baselines',
        'balance': 'annual_generation_balance',
        'balance_baseline': 'modelled_reference_year_generation_baselines',
        'matched': 'matched_fixed_capacity_contrasts',
    }
    tables = {key: read_table(FINAL, name) for key, name in names.items()}
    annual = tables['annual']
    baseline = tables['price_baseline']
    physical = plots._central_2025_prices(tables['balance'])
    physical_paths = physical.loc[physical.scenario.isin(paths)]
    tech = tables['tech'].loc[tables['tech'].reference_year.eq(ref) & tables['tech'].fit_end_year.eq(2025)]
    # The table rows follow the notebook's generation stacking order.
    technologies = tech.technology.drop_duplicates().tolist()
    scenarios = annual.loc[annual.scenario.isin(paths)]
    core_annual = scenarios.loc[scenarios.reference_year.eq(ref) & scenarios.demand_assumption.isin(growths)]
    model = dict(models=models, paths=paths)
    common = dict(style=STYLE)
    groups = dict(growths=growths, growth_rates=rates)
    modelled = dict(with_baseline=plots.with_modelled_baseline)
    final_scope = partial(save, 'primary', '17', FINAL)
    plots.plot_matched_annual_means(annual, baseline, **model, **groups, coal_exit=coal,
        save=final_scope('plot_matched_annual_means', names['annual'], names['price_baseline']), **common)
    plots.plot_annual_paths(core_annual, baseline, **model, **groups, **modelled, coal_exit=coal,
        save=final_scope('plot_annual_paths', names['annual'], names['price_baseline']), **common)
    plots.plot_matched_middle50(annual, paths=paths, growth_rates=rates,
        save=final_scope('plot_matched_middle50', names['annual']), **common)
    def save_demand(fig, name):
        if 'curtailment_and_residual_gas' in name:
            sources = [names['balance'], names['tech']]
        elif 'curtailment' in name:
            sources = [names['balance']]
        elif 'residual_gas' in name:
            sources = [names['tech']]
        else:
            sources = [names['annual'], names['price_baseline']]
        final_scope('plot_demand_comparisons', *sources)(fig, name)

    plots.plot_demand_comparisons(annual, baseline, physical, tech, **model, **groups, coal_exit=coal,
        save=save_demand, **common)
    plots.plot_generation_mix(tech, tables['tech_baseline'], paths=paths, columns=technologies, **groups, **modelled,
        save=final_scope('plot_generation_mix', names['tech'], names['tech_baseline']), **common)
    plots.plot_matched_effects(tables['matched'], **model, reference_year=ref, coal_exit=coal,
        save=final_scope('plot_matched_effects', names['matched']), **common)
    plots.plot_heatmap(tables['matched'].loc[tables['matched'].reference_year.eq(ref)], 'delta_mean_relative',
        **model, growth_rates=rates, name='matched_capacity_mean_effect_heatmap_2033',
        title='2033 mean relative-price effect: expansion minus unchanged capacity',
        unit='Mean relative-price difference (dimensionless)', signed=True,
        save=final_scope('plot_heatmap', names['matched']), **common)
    plots.plot_heatmap(physical_paths, 'renewable_curtailment_gwh', paths=paths, growth_rates=rates,
        name='renewable_curtailment_heatmap_2033', title='Simulated renewable curtailment — 2033',
        unit='Renewable curtailment (TWh/year)', scale=.001, save=final_scope('plot_heatmap', names['balance']),
        **common)
    plots.plot_weighted_summaries(scenarios.loc[scenarios.reference_year.eq(ref) & scenarios.year.eq(2033)], **model,
        save=final_scope('plot_weighted_summaries', names['annual']), **common)
    plots.plot_annual_boxes(core_annual, baseline, **model, **groups, **modelled,
        save=final_scope('plot_annual_boxes', names['annual'], names['price_baseline']), **common)
    plots.plot_reference_sensitivity(scenarios, baseline, **groups, **modelled,
        save=final_scope('plot_reference_sensitivity', names['annual'], names['price_baseline']), **common)
    plots.plot_balance_diagnostics(physical_paths, tables['balance_baseline'], paths=paths, growth_rates=rates,
        **modelled, coal_exit=coal, save=final_scope('plot_balance_diagnostics', names['balance'], names['balance_baseline']),
        **common)
    bound = read_table(FINAL, 'gas_capacity_envelope').set_index('reference_year').loc[ref, 'installed_gas_capacity_mw']
    plots.plot_gas_adequacy(physical_paths, tables['balance_baseline'], paths=paths, reference_year=ref,
        bound=bound, **modelled, save=final_scope('plot_gas_adequacy', names['balance'], names['balance_baseline'],
                                                 'gas_capacity_envelope'), **common)
    plots.plot_growth_trajectories(read_table(FINAL, 'demand_projection_with_reference_year'), **groups,
        save=final_scope('plot_growth_trajectories', 'demand_projection_with_reference_year'), **common)
    plots.plot_solar_context(read_table(FINAL, 'solar_absolute_generation_and_demand_fraction'), **groups,
        save=final_scope('plot_solar_context', 'solar_absolute_generation_and_demand_fraction'), **common)

    historical_path = historical / 'hourly/matched_historical_price_predictions.parquet'
    history = pd.read_parquet(historical_path, filters=[('split', '=', 'test_2025'), ('model', 'in', models)])
    observed = history.loc[history.model.eq(models[0]), 'relative_actual'].sort_index()
    if not observed.index.is_unique:
        raise ValueError('The historical observation timestamps must be unique.')
    historical_scope = partial(save, 'primary', '7', historical)
    plots.plot_historical_density(history, models=models, specs=['estimated_alpha'],
        save=historical_scope('plot_historical_density', historical_path), **common)
    plots.plot_historical_hours(history, observed, models=models, timezone=tz,
        save=historical_scope('plot_historical_hours', historical_path), **common)
    perm = read_table(historical, 'permutation_importance')
    ale = read_table(historical, 'offshore_onshore_ale')
    specs = ('excluded', 'uncorrected', 'full_subtraction', 'estimated_alpha')
    plots.plot_importance(perm, models=models, specs=specs,
        save=historical_scope('plot_importance', 'permutation_importance'), **common)
    plots.plot_ale(ale, models=models, specs=specs, save=historical_scope('plot_ale', 'offshore_onshore_ale'), **common)

    original = read_scenario(2024, 2025, paths[:1], ('historical',), pred_cols.values())
    plots.plot_retrospective_price_distributions(original, observed, prediction_columns=pred_cols,
        save=save('primary', '15', FINAL, 'plot_retrospective_price_distributions', historical_path,
                  FINAL / 'hourly/scenario_dispatch_and_prices_ref_2024_2025.parquet'))
    hourly = read_scenario(ref, 2033, paths, ('historical', 'high'), pred_cols.values(), weights=True)
    plots.plot_price_distributions(hourly, models=models, pred_columns=pred_cols, reference_year=ref,
        save=final_scope('plot_price_distributions', FINAL / f'hourly/scenario_dispatch_and_prices_ref_{ref}_2033.parquet'),
        **common)

    years = (2028, 2030, 2033)
    windows = []
    for year in years:
        frame = read_scenario(ref, year, paths, ('moderate',), pred_cols.values())
        local = frame.index.tz_convert(tz)
        windows.append(frame.loc[local.month.isin((1, 7)) & (15 <= local.day) & (local.day <= 28)])
    plots.plot_scenario_hours(pd.concat(windows), observed, years, models=models, pred_columns=pred_cols,
        reference_year=ref, timezone=tz, save=final_scope('plot_scenario_hours', historical_path,
        *(FINAL / f'hourly/scenario_dispatch_and_prices_ref_{ref}_{year}.parquet' for year in years)), **common)
    day = 'seasonal_mean_price_by_local_hour'
    plots.plot_diurnal_profiles(read_table(FINAL, day), observed, models=models, reference_year=ref, timezone=tz,
        save=final_scope('plot_diurnal_profiles', day, historical_path), **common)


def supplementary_figures(primary_manifest, manifest, save):
    thresholds = manifest['thresholds']
    names = ['scenario_annual_event_probabilities', 'scenario_annual_conditional_quantiles_and_support',
             'scenario_annual_point_distributions', '2033_rvo_vs_fixed_event_probability_contrasts']
    def save_forward(fig, name):
        if name == '2033_event_frequency_capacity_effect':
            function, sources = 'plot_event_frequency_capacity_effect', names[3:]
        elif name == 'rvo_annual_average_conditional_quantiles':
            function, sources = 'plot_supplement_scenarios', names[1:3]
        elif name.startswith('scenario_conditional_iqr'):
            function, sources = 'plot_supplement_paths', names[1:2]
        else:
            function, sources = 'plot_supplement_paths' if name.startswith('scenario_event_frequency') else 'plot_supplement_scenarios', names[:1]
        save('supplementary', '6', SUPPLEMENTARY, function, *sources)(fig, name)

    plots.plot_supplement_scenarios(*(read_table(SUPPLEMENTARY, name) for name in names),
        thresholds=thresholds, growths=primary_manifest['primary_growth_rates'], growth_rates=primary_manifest['growth_rates'],
        paths=primary_manifest['capacity_paths'], style=STYLE, save=save_forward)
    table = 'historical_pinball_and_quantile_calibration'
    plots.plot_supplement_quantile_scores(read_table(SUPPLEMENTARY, table), style=STYLE,
        save=save('supplementary', '4', SUPPLEMENTARY, 'plot_supplement_quantile_scores', table))
    table = 'historical_probability_scores'
    plots.plot_supplement_historical_frequencies(read_table(SUPPLEMENTARY, table), thresholds=thresholds, style=STYLE,
        save=save('supplementary', '4', SUPPLEMENTARY, 'plot_supplement_historical_frequencies', table))


def export_metadata(formats, dpi):
    """Identify the exact inputs and plotting source for an interrupted export."""
    return {
        'primary_run': str(FINAL.relative_to(ROOT)),
        'supplementary_run': str(SUPPLEMENTARY.relative_to(ROOT)),
        'primary_manifest_sha256': sha256((FINAL / 'audit/analysis_manifest.json').read_bytes()).hexdigest(),
        'supplementary_manifest_sha256': sha256((SUPPLEMENTARY / 'audit/analysis_manifest.json').read_bytes()).hexdigest(),
        'plotting_module_sha256': sha256(Path(plots.__file__).read_bytes()).hexdigest(),
        'formats': formats,
        'dpi': dpi,
    }


def complete_export(path):
    """Check that the output writer reached its format's end marker."""
    end = {'.png': b'IEND\xaeB`\x82', '.pdf': b'%%EOF', '.svg': b'</svg>'}[path.suffix]
    if not path.is_file() or path.stat().st_size < 32:
        return False
    with path.open('rb') as file:
        file.seek(-32, 2)
        return file.read().rstrip().endswith(end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=RESULTS / 'publication_figures' / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_revised')
    parser.add_argument('--draft', action='store_true', help='Export 85 dpi PNGs only for quick layout checks.')
    parser.add_argument('--resume', action='store_true', help='Continue an export in the specified output directory.')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if any(run == out or run in out.parents for run in (PRIMARY, SUPPLEMENTARY)):
        parser.error('Choose an output directory outside the original runs.')

    path = FINAL / 'audit/analysis_manifest.json'
    raw = path.read_bytes()
    primary = json.loads(raw)
    supplementary = json.loads((SUPPLEMENTARY / 'audit/analysis_manifest.json').read_text())
    source = supplementary['primary_source']
    source_manifest = next(record for record in source['artifacts'] if record['path'] == str(path.relative_to(ROOT)))
    if source['run_id'] != primary['run_id'] or sha256(raw).hexdigest() != source_manifest['sha256']:
        raise ValueError('The supplementary source manifest does not match the saved primary run.')
    if (primary['primary_reference_year'], primary['forward_fit_end_year'], primary['dispatch_policy']) != (2025, 2025, 'central'):
        raise ValueError('Expected the 2025 central dispatch study with the 2025 forward fit.')

    formats = ['png'] if args.draft else ['png', 'pdf', 'svg']
    dpi = 85 if args.draft else 300
    metadata = export_metadata(formats, dpi)
    audit_path = out / 'figure_audit.json'
    if args.resume:
        progress = json.loads(audit_path.read_text(encoding='utf-8'))
        if any(progress.get(key) != value for key, value in metadata.items()):
            parser.error('Resume requires the same source manifests, plotting module and export settings.')
    else:
        out.mkdir(parents=True, exist_ok=False)
        audit_path.write_text(json.dumps({**metadata, 'status': 'in_progress'}, indent=2) + '\n', encoding='utf-8')
    for name in ('primary', 'supplementary'):
        (out / name).mkdir(exist_ok=True)
    plots.apply_publication_style(font_size=STYLE['font_size'], line_width=STYLE['line_width'],
                                  scenario_colors=STYLE['scenario_colors'], model_colors=STYLE['model_colors'])
    plt.rcParams['figure.dpi'] = 85
    audit = []

    def export(group, section, run, function, *sources):
        def save(fig, name):
            plots.prepare_publication_figure(fig, style=STYLE)
            plots.format_plot_labels(fig, display_label=plots.publication_label)
            checks = plots.figure_diagnostics(fig)
            filenames = [f'{group}/{name}.{ext}' for ext in formats]
            for filename in filenames:
                if not args.resume or not complete_export(out / filename):
                    fig.savefig(out / filename, dpi=dpi, bbox_inches='tight')
            plt.close(fig)
            paths = [run / 'tables' / f'{item}.csv' if isinstance(item, str) else item for item in sources]
            audit.append(dict(exports=filenames, notebook=group, section=section, function=function,
                              sources=[str(p.relative_to(ROOT)) for p in paths], **checks))
        return save

    primary_figures(primary, export)
    supplementary_figures(primary, supplementary, export)
    audit_path.write_text(json.dumps({
        **metadata, 'status': 'complete', 'missing_plotting_inputs': MISSING_INPUTS, 'figures': audit,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Exported {len(audit)} figures to {out}')


if __name__ == '__main__':
    main()
