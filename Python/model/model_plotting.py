"""Reusable rendering helpers, without implicit notebook state.

The caller supplies labels, configuration and finalisation callbacks, keeping
figure policy and interpretation in the research narrative. Import draws nothing.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

def display_label(value, *, labels):
    """Make `value` readable in a figure using the supplied label overrides."""
    text = str(value)
    if not text or '$' in text or text.startswith('_'):
        return text
    text = publication_label(labels.get(text, text))
    if text.startswith('mix_'):
        text = text[4:].removesuffix('_mw').removesuffix('_fraction')
    text = text.replace('_', ' ')
    text = labels.get(text, text)
    return text[0].upper() + text[1:] if text and text[0].isalpha() else text

def format_plot_labels(fig, *, display_label):
    """Apply the `display_label` callback to a figure's titles, ticks, and legends in place."""
    for ax in fig.axes:
        for axis, getter, setter in ((ax.xaxis, ax.get_xticklabels, ax.set_xticks),
                                     (ax.yaxis, ax.get_yticklabels, ax.set_yticks)):
            labels = [t.get_text() for t in getter()]
            new = [display_label(v) for v in labels]
            locs = axis.get_ticklocs()
            if labels != new and len(locs) == len(new):
                setter(locs, labels=new)
        for obj in (ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts):
            obj.set_text(display_label(obj.get_text()))
        legend = ax.get_legend()
        if legend is not None:
            for obj in legend.get_texts(): obj.set_text(display_label(obj.get_text()))
            legend.get_title().set_text(display_label(legend.get_title().get_text()))
    for legend in fig.legends:
        for obj in legend.get_texts(): obj.set_text(display_label(obj.get_text()))
        legend.get_title().set_text(display_label(legend.get_title().get_text()))
    for obj in fig.texts:
        obj.set_text(display_label(obj.get_text()))

def ex_plot_diagnostics(predictions: pd.DataFrame, chosen: str, cfg: Any, *, ex_model_label, ex_finish_figure, plot_options) -> None:
    """Density scatter, duration curves, distribution, weekly trace, and residual autocorrelation."""
    actual, pred = predictions.actual_price_eur_mwh, predictions[chosen]
    fig, ax = plt.subplots(figsize=plot_options['density_figsize'])
    heat = ax.hexbin(actual, pred, gridsize=plot_options['density_gridsize'], bins='log', mincnt=1)
    limits = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    ax.plot(limits, limits, linestyle='--', label='Perfect prediction')
    fig.colorbar(heat, ax=ax, label='Observations per hexagon (log scale)')
    ax.set(xlabel='Observed price (EUR/MWh)', ylabel='Predicted price (EUR/MWh)',
           title=f'Historical test: {ex_model_label(chosen)}')
    ax.legend()
    ex_finish_figure(fig, '01_density_scatter.png', cfg)

    fig, ax = plt.subplots(figsize=plot_options['wide_figsize'])
    rank = 100 * np.arange(1, len(actual) + 1) / len(actual)
    ax.plot(rank, np.sort(actual)[::-1], label='Actual')
    ax.plot(rank, np.sort(pred)[::-1], label='Predicted')
    ax.axhline(0, linestyle=':', linewidth=1)
    ax.set(xlabel='Share of observed hours (%)', ylabel='Price (EUR/MWh)', title='Price-duration curves: no tail clipping')
    ax.legend()
    ex_finish_figure(fig, '02_price_duration.png', cfg)

    fig, ax = plt.subplots(figsize=plot_options['wide_figsize'])
    bins = np.linspace(min(actual.min(), pred.min()), max(actual.max(), pred.max()), plot_options['histogram_grid_points'])
    ax.hist(actual, bins=bins, density=True, histtype='step', label='Actual')
    ax.hist(pred, bins=bins, density=True, histtype='step', label='Predicted')
    ax.set(xlabel='Price (EUR/MWh)', ylabel='Density', title='Observed versus predicted price distribution')
    ax.legend()
    ex_finish_figure(fig, '03_price_distribution.png', cfg)

    fig, ax = plt.subplots(figsize=plot_options['trace_figsize'])
    segment = predictions.iloc[:plot_options['trace_hours']]
    ax.plot(segment.index, segment.actual_price_eur_mwh, label='Actual')
    ax.plot(segment.index, segment[chosen], label='Predicted')
    ax.set(xlabel='Delivery interval (UTC)', ylabel='Price (EUR/MWh)', title='First two weeks of eligible test hours')
    ax.legend()
    ex_finish_figure(fig, '04_test_trace.png', cfg)

    residual = actual - pred
    regular = residual.reindex(pd.date_range(residual.index.min(), residual.index.max(), freq='h', tz='UTC'))
    lags = np.arange(1, min(plot_options['autocorrelation_stop'], max(2, len(regular) // 3)))
    correlation = [regular.autocorr(lag=int(lag)) for lag in lags]
    fig, ax = plt.subplots(figsize=plot_options['wide_figsize'])
    ax.plot(lags, correlation)
    ax.axhline(0, linestyle=':')
    ax.set(xlabel='Clock-time lag (hours)', ylabel='Residual autocorrelation', title='Residual dependence: not a formal significance test')
    ex_finish_figure(fig, '05_residual_autocorrelation.png', cfg)

def ex_plot_model_comparison(scores: pd.DataFrame, cfg: Any, *, ex_model_label, ex_finish_figure, plot_options) -> None:
    """Plot test MAE with all fitted models and targets, without selecting on it."""
    table = scores[scores['split'] == f'test_{cfg.test_year}'].sort_values('mae', ascending=False)
    if table.empty:
        return
    fig, ax = plt.subplots(figsize=(plot_options['comparison_width'], max(plot_options['comparison_min_height'], plot_options['comparison_row_height'] * len(table))))
    ax.barh(table.key.map(ex_model_label), table.mae)
    ax.set(xlabel='MAE (EUR/MWh; lower is better)', title=f'{cfg.test_year}: identical-hour out-of-sample comparison')
    ex_finish_figure(fig, '06_model_comparison_mae.png', cfg)

def ex_plot_probability_calibration(comparison: Any, cfg: Any, *, ex_model_label, ex_finish_figure, plot_options) -> None:
    """Reliability diagrams for the predeclared low-price thresholds."""
    for threshold in cfg.price_thresholds:
        key = f'threshold_{threshold:g}_{cfg.test_year}'
        if key not in comparison.predictions:
            continue
        table = comparison.predictions[key]
        fig, ax = plt.subplots(figsize=plot_options['calibration_figsize'])
        for col in ('Logistic', 'Boosted_classifier'):
            if col not in table:
                continue
            observed, predicted = calibration_curve(table.observed_event, table[col], n_bins=plot_options['calibration_bins'], strategy=plot_options['calibration_strategy'])
            ax.plot(predicted, observed, marker='o', label=ex_model_label(col))
        ax.plot([0, 1], [0, 1], linestyle='--', label='Perfect calibration')
        ax.set(xlabel='Mean predicted event probability', ylabel='Observed event frequency',
               title=f'Calibration: price <= {threshold:g} EUR/MWh', xlim=(0, 1), ylim=(0, 1))
        ax.legend()
        ex_finish_figure(fig, f'07_calibration_{threshold:g}.png', cfg)

def ex_plot_time_varying_effects(table: pd.DataFrame, cfg: Any, rolling: bool=False, *, ex_finish_figure, plot_options) -> None:
    """Show coefficient uncertainty and changing sample sizes, not causal elasticities."""
    if table.empty:
        print('Not enough observations for the requested time-varying regression plot.')
        return
    x = pd.to_datetime(table.period, utc=True)
    fig, ax = plt.subplots(figsize=plot_options['wind_figsize'])
    ax.plot(x, table.wind_effect_per_1pp_target_units, label='Conditional wind response')
    ax.fill_between(x, table.effect_ci_95_low, table.effect_ci_95_high, alpha=.2, label='95% clock-time HAC interval')
    ax.axhline(0, linestyle=':')
    ax.set(xlabel='Window end (UTC)' if rolling else 'Calendar month',
           ylabel='Relative-price change per +1 pp offshore wind',
           title=('Trailing 30-day' if rolling else 'Monthly') + ' OLS response at 15% solar and 15 GW demand')
    ax.legend()
    ex_finish_figure(fig, '09_rolling_wind_response.png' if rolling else '08_monthly_wind_response.png', cfg)

# Publication rendering: callers retain all scientific calculations and inputs.
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter, MaxNLocator
from cycler import cycler
import textwrap
import re

SCENARIO_LABELS = {
    'linear_500mw_annual_growth': 'Linear growth (500 MW/year)',
    'visser_delayed_development': 'Visser delayed development',
    'rvo_dated_roadmap': 'RVO roadmap',
    'accelerated_indicative_roadmap': 'Accelerated expansion',
    'fixed_reference_capacity': 'Unchanged offshore capacity',
    'original_2028_benchmark': 'Original 2028 benchmark',
}
FEATURE_LABELS = {
    'demand_gw': 'Electricity demand (GW)',
    'offshore_wind_fraction': 'Offshore wind coverage',
    'onshore_wind_fraction': 'Onshore wind coverage',
    'solar_fraction': 'Solar coverage',
    'offshore_and_onshore_together': 'Offshore and onshore wind together',
    'mix_coal_fraction': 'Coal coverage', 'mix_nuclear_fraction': 'Nuclear coverage',
    'mix_biomass_fraction': 'Biomass coverage', 'mix_waste_fraction': 'Waste coverage',
    'mix_other_non_solar_fraction': 'Estimated non-solar Other (RestOther)',
    'mix_other_fraction': 'Reported Other coverage',
    'hour_sin': 'Hour of day (sine)', 'hour_cos': 'Hour of day (cosine)',
    'doy_sin': 'Day of year (sine)', 'doy_cos': 'Day of year (cosine)',
    'annual_cos': 'Day of year (cosine)', 'annual_sin': 'Day of year (sine)',
    'weekend': 'Weekend', 'is_weekend': 'Weekend',
}
TECHNOLOGY_LABELS = {
    'offshore_wind_mw': 'Offshore wind', 'onshore_wind_mw': 'Onshore wind',
    'solar_mw': 'Solar', 'mix_coal_mw': 'Coal', 'mix_lignite_mw': 'Lignite',
    'mix_nuclear_mw': 'Nuclear', 'mix_biomass_mw': 'Biomass', 'mix_waste_mw': 'Waste',
    'mix_other_non_solar_mw': 'RestOther', 'mix_gas_mw': 'Residual gas requirement',
    'mix_hydro_mw': 'Hydro', 'mix_hydro_run_of_river_mw': 'Run-of-river hydro',
}
SPEC_LABELS = {'estimated_alpha': 'Estimated RestOther (primary)', 'excluded': 'Other excluded',
               'uncorrected': 'Reported Other', 'full_subtraction': 'Full solar subtraction'}


def publication_label(value):
    """Translate identifiers for display only; never rename analytical columns."""
    text = str(value)
    mapping = {**SCENARIO_LABELS, **FEATURE_LABELS, **TECHNOLOGY_LABELS,
               'rf': 'Random Forest', 'xgb': 'XGBoost', 'restother': 'Estimated non-solar Other (RestOther)',
               'XGBoost mean (hard event)': 'XGBoost point predictions (thresholded)',
               'Random Forest mean (hard event)': 'Random Forest point predictions (thresholded)',
               'estimated_alpha': 'Estimated RestOther', 'below_0_95': 'Relative price below −0.95',
               'below_1': 'Relative price below −1', 'mae_relative': 'MAE (relative-price units)',
               'iqr_relative': 'Annual IQR (relative-price units)',
               'mean_relative': 'Annual mean relative price (dimensionless)'}
    if text in mapping:
        return mapping[text]
    for key in sorted(SCENARIO_LABELS, key=len, reverse=True):
        text = text.replace(key, SCENARIO_LABELS[key])
    return text


def apply_publication_style(*, font_size=11, line_width=1.6, scenario_colors, model_colors):
    """Set Matplotlib defaults for fonts, line widths, and scenario colours."""
    plt.rcParams.update({'font.size': font_size, 'axes.titlesize': font_size,
        'axes.labelsize': font_size, 'xtick.labelsize': font_size-1, 'ytick.labelsize': font_size-1,
        'legend.fontsize': font_size-1, 'figure.titlesize': font_size+1,
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
        'grid.color': '#D9D9D9', 'grid.alpha': .65, 'grid.linewidth': .55,
        'axes.axisbelow': True, 'lines.linewidth': line_width,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'axes.prop_cycle': cycler(color=list(scenario_colors.values())[:4])})


def _panels(n=2, *, horizontal=False, sharey=False):
    """Create `n` subplots in a row or column, with an optional shared y-axis."""
    if horizontal:
        return plt.subplots(1,n,figsize=(7.2,3.8),squeeze=False,sharey=sharey,layout='constrained')
    return plt.subplots(n,1,figsize=(7.2,3.4*n+.5),squeeze=False,sharey=sharey,layout='constrained')


def _slug(value):
    """Turn a label into a lowercase filename component with underscores."""
    return re.sub(r'[^a-z0-9]+','_',str(value).lower()).strip('_')


def _emit(fig, name, save, title, *, note=None, legend=True, note_width=55):
    """Add a title, optional shared legend and note, then call `save(fig, name)`.

    `note_width` controls how many characters the explanatory note wraps at.
    """
    fig.suptitle(textwrap.fill(title,85),fontsize=12)
    if legend:
        pairs={}
        for ax in fig.axes:
            h,l=ax.get_legend_handles_labels()
            for handle,label in zip(h,l):
                if label and not label.startswith('_'):pairs.setdefault(publication_label(label),handle)
        if pairs:
            fig.legend(list(pairs.values()),list(pairs),loc='outside lower center',
                       ncols=2,frameon=False,fontsize=10)
    if note:
        # Put the scientific qualification in an axes title, where constrained layout reserves room.
        fig.axes[-1].set_xlabel(fig.axes[-1].get_xlabel()+'\n'+textwrap.fill(note,note_width),fontsize=10)
    fig._publication_ready=True
    save(fig,name)


def _line(ax,x,y,key,style,*,label=None,marker=False):
    """Plot `x` and `y` on `ax` using the style for the scenario or model `key`.

    Use `label` to override the displayed name and `marker` to show the
    configured point marker. Return the line for callers to customise.
    """
    colors={**style['scenario_colors'],**style['model_colors']}
    scenario_order=list(style['scenario_colors']);model_order=list(style['model_colors'])
    index=scenario_order.index(key) if key in scenario_order else model_order.index(key) if key in model_order else 0
    return ax.plot(x,y,color=colors.get(key,'#333333'),ls=style.get('scenario_line_styles',{}).get(key,style['line_styles'][index%4]),
        marker=style['markers'][index%4] if marker else None,ms=4,
        label=label or publication_label(key))[0]


def plot_historical_density(predictions, *, models, specs, save, style):
    """Full-range densities, two large model panels per treatment, shared log-count scale."""
    lo=float(predictions[['relative_actual','relative_prediction']].min().min())
    hi=float(predictions[['relative_actual','relative_prediction']].max().max())
    figures=[];hexbins=[]
    for spec in ['estimated_alpha',*[s for s in specs if s!='estimated_alpha']]:
        fig,axes=_panels(2,sharey=True)
        for ax,model in zip(axes.flat,models):
            g=predictions.loc[predictions.model.eq(model)&predictions.specification.eq(spec)]
            assert np.isfinite(g[['relative_actual','relative_prediction']].to_numpy()).all()
            hb=ax.hexbin(g.relative_actual,g.relative_prediction,gridsize=45,mincnt=1,
                         cmap='viridis',extent=(lo,hi,lo,hi));hexbins.append(hb)
            ax.plot([lo,hi],[lo,hi],color='#333333',ls='--',lw=1,label='Perfect prediction')
            error=g.relative_prediction-g.relative_actual;den=((g.relative_actual-g.relative_actual.mean())**2).sum()
            r2=1-(error**2).sum()/den if den>0 else np.nan
            ax.text(.03,.97,f'MAE = {error.abs().mean():.3f}\nR² = {r2:.3f}\n{len(g):,} hours',
                    transform=ax.transAxes,va='top',fontsize=10,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
            ax.set(title=model,xlabel='Observed relative price deviation (dimensionless)',
                   ylabel='Predicted relative price deviation\n(dimensionless)',xlim=(lo,hi),ylim=(lo,hi))
        figures.append((fig,spec))
    norm=LogNorm(vmin=1,vmax=max(2,max(float(h.get_array().max()) for h in hexbins)))
    for h in hexbins:h.set_norm(norm)
    # Prepare every open density figure before the notebook's plt.show() can
    # display the complete figure set. This keeps inline titles/legends/colour bars
    # identical to the individually saved files in all four sensitivity figures.
    pending=[]
    for fig,spec in figures:
        fig.colorbar(fig.axes[0].collections[0],ax=fig.axes,label='Hourly observations per hexagon (log scale)',shrink=.8)
        name='figure_5_1_historical_density_common_colour_scale'+('' if spec=='estimated_alpha' else '_'+spec)
        _emit(fig,name,lambda figure,filename: pending.append((figure,filename)),
              f'Observed and predicted relative prices — 2025 | {SPEC_LABELS[spec]}')
    for fig,name in pending:
        save(fig,name)


def plot_historical_hours(predictions,target, *, models, timezone, save, style):
    """Keep every original hourly timestamp and spike; show one prediction per panel."""
    for month,season in [(1,'winter'),(7,'summer'),(4,'spring'),(10,'autumn')]:
        start=pd.Timestamp(year=2025,month=month,day=15,tz=timezone)
        index=pd.date_range(start,periods=14*24,freq='h').tz_convert('UTC')
        fig,axes=_panels(2,sharey=True)
        for ax,model in zip(axes.flat,models):
            g=predictions.loc[predictions.model.eq(model)&predictions.specification.eq('estimated_alpha')].sort_index()
            ax.plot(index.tz_convert(timezone),target.reindex(index),color='#222222',lw=1,label='Observed 2025')
            _line(ax,index.tz_convert(timezone),g.relative_prediction.reindex(index),model,style,label=model+' prediction')
            ax.set(title=model,ylabel='Relative price deviation\n(dimensionless)',xlabel='Dutch local date and time')
            ax.axhline(-.95,color='#777777',ls=':',lw=.8)
        fig._hourly_point_counts=[len(index)]*4
        _emit(fig,f'historical_unsmoothed_{season}_2025',save,
              f'Observed and predicted hourly prices — {start:%B} 15–28, 2025',
              note='EWMA; estimated RestOther. Dotted reference: relative price −0.95.')


def plot_importance(table, *, models, specs, save, style):
    """One treatment per figure, common feature ordering and full unclipped bar ranges."""
    order=table.loc[table.specification.eq('estimated_alpha')].groupby('feature').increase_relative_mae.mean().sort_values().index
    limits=(min(0,float(table.increase_relative_mae.min())),float(table.increase_relative_mae.max())*1.08)
    for spec in ['estimated_alpha',*[v for v in specs if v!='estimated_alpha']]:
        for model in models:
            fig,axes=_panels(1);ax=axes.flat[0]
            fig.set_size_inches(7.2,6.3)
            g=table.loc[table.model.eq(model)&table.specification.eq(spec)].set_index('feature').reindex(order)
            colors=[style['scenario_colors']['accelerated_indicative_roadmap'] if f=='offshore_and_onshore_together' else style['technology_colors']['offshore_wind_mw'] if 'offshore' in f else style['technology_colors']['onshore_wind_mw'] if 'onshore' in f else '#8A8A8A' for f in order]
            ax.barh(np.arange(len(g)),g.increase_relative_mae,color=colors)
            ax.set(yticks=np.arange(len(g)),yticklabels=[FEATURE_LABELS.get(f,publication_label(f).replace('_',' ')) for f in order],xlabel='Increase in MAE (relative-price units)',xlim=limits)
            ax.axvline(0,color='#444444',lw=.8)
            _emit(fig,'figure_5_4_block_permutation_importance_'+_slug(model)+('' if spec=='estimated_alpha' else '_'+spec),save,
                  f'Predictive importance — {model} | {SPEC_LABELS[spec]}',note='24-hour block permutation; predictive associations, not causal effects.',legend=False)


def plot_ale(table, *, models, specs, save, style):
    """Observed-support ALE only; percentage coverage and common effect-axis limits."""
    lim=(float(table.centred_relative_effect.min()),float(table.centred_relative_effect.max()))
    pad=.05*max(lim[1]-lim[0],.01)
    for spec in ['estimated_alpha',*[s for s in specs if s!='estimated_alpha']]:
        fig,axes=_panels(2,sharey=True)
        for ax,feature,title in zip(axes.flat,['offshore_wind_fraction','onshore_wind_fraction'],['Offshore wind','Onshore wind']):
            for model in models:
                g=table.loc[table.model.eq(model)&table.specification.eq(spec)&table.feature.eq(feature)].sort_values('fraction_midpoint')
                _line(ax,100*g.fraction_midpoint,g.centred_relative_effect,model,style,marker=True)
            ax.axhline(0,color='#555555',lw=.8)
            ax.set(title=title,xlabel='Generation coverage of electricity demand (%)',
                   ylabel='Centred relative-price effect\n(relative-price units)',ylim=(lim[0]-pad,lim[1]+pad))
        _emit(fig,'figure_5_5_wind_ale'+('' if spec=='estimated_alpha' else '_'+spec),save,
              'Accumulated local effects — '+SPEC_LABELS[spec],note='Shown only at estimated points within observed support; not causal effects.')
    plot_ale_comparison(table,models=models,specs=specs,save=save,style=style)


def plot_ale_comparison(table, *, models,specs,save,style):
    """Retain the original comprehensive four-panel ALE comparison for reference."""
    fig,axes=plt.subplots(2,2,figsize=(7.2,7.5),sharey=True,layout='constrained')
    colors=list(style['scenario_colors'].values())[:4]
    lo=float(table.centred_relative_effect.min());hi=float(table.centred_relative_effect.max())
    pad=.05*max(hi-lo,.01)
    for row,model in zip(axes,models):
        for ax,feature,title in zip(row,['offshore_wind_fraction','onshore_wind_fraction'],['Offshore wind','Onshore wind']):
            for spec,color in zip(specs,colors):
                g=table.loc[table.model.eq(model)&table.specification.eq(spec)&table.feature.eq(feature)].sort_values('fraction_midpoint')
                ax.plot(100*g.fraction_midpoint,g.centred_relative_effect,color=color,ls='-',marker='o',ms=3,label=SPEC_LABELS[spec])
            ax.axhline(0,color='#555555',lw=.8)
            ax.set(title=model+' — '+title,xlabel='Generation coverage of demand (%)',
                   ylabel='Centred relative-price effect\n(relative-price units)',ylim=(lo-pad,hi+pad))
    _emit(fig,'figure_5_5_wind_ale_specification_comparison',save,
          'Wind ALE across estimators and treatments of Other',
          note='Detailed reference comparison; observed support only. Predictive associations, not causal effects.',note_width=28)


def plot_annual_paths(annual,baseline, *, models, growths, growth_rates, paths, with_baseline, coal_exit, save, style):
    """Keep estimator disagreement visible without overlaying estimators and pathways."""
    for model in models:
        for pair_index,pair in enumerate([growths[:2],growths[2:]]):
            fig,axes=_panels(len(pair))
            for ax,demand in zip(axes.flat,pair):
                for path in paths:
                    g=annual.loc[annual.model.eq(model)&annual.demand_assumption.eq(demand)&annual.scenario.eq(path)].sort_values('year')
                    g=with_baseline(g,baseline)
                    _line(ax,g.year,g.mean_relative,path,style,marker=True)
                comparison=annual.loc[annual.demand_assumption.eq(demand)]
                low=min(0,float(comparison.mean_relative.min()),float(baseline.mean_relative.min()));high=max(float(comparison.mean_relative.max()),float(baseline.mean_relative.max()))
                pad=.06*max(high-low,.01)
                ax.set(title=f'{100*growth_rates[demand]:g}% annual demand growth',xlabel='Year',
                       ylabel='Annual mean relative price\n(dimensionless)',ylim=(low-pad,high+pad))
                ax.axhline(0,color='#666666',lw=.8);ax.axvline(coal_exit,color='#666666',ls=':',lw=1,label='Coal phase-out (2030)')
                ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
            _emit(fig,'figure_5_7_annual_mean_relative_prices_'+_slug(model)+('_additional_growth' if pair_index else ''),save,
                  f'Annual mean relative prices — {model}',note='2025 is a modelled baseline. Axis limits match between estimators for each demand assumption.')


def plot_scenario_hours(windows,target,years, *, models, pred_columns, reference_year, timezone, save, style):
    """Three lines per panel; calendar alignment is explicit and no hourly values are smoothed."""
    pairs=[('rvo_dated_roadmap','linear_500mw_annual_growth'),('visser_delayed_development','accelerated_indicative_roadmap')]
    for year in years:
        for month,season in [(1,'winter'),(7,'summer')]:
            allg=windows.loc[windows.reference_year.eq(reference_year)&windows.year.eq(year)&windows.demand_assumption.eq('moderate')]
            wl=allg.index.tz_convert(timezone)
            allg=allg.loc[(wl.month==month)&(wl.day>=15)&(wl.day<=28)]
            local=target.index.tz_convert(timezone);mask=(local.year==reference_year)&(local.month==month)&(local.day>=15)&(local.day<=28)
            observed=target.loc[mask];ot=observed.index.tz_convert(timezone);ox=(ot.day-15)*24+ot.hour
            values=np.r_[allg[list(pred_columns.values())].to_numpy().ravel(),observed.to_numpy()]
            lo,hi=np.nanmin(values),np.nanmax(values);pad=.06*max(hi-lo,.1)
            for model in models:
                fig,axes=_panels(2,sharey=True)
                for ax,pair in zip(axes.flat,pairs):
                    for path in pair:
                        g=allg.loc[allg.scenario.eq(path)].sort_index();t=g.index.tz_convert(timezone)
                        _line(ax,(t.day-15)*24+t.hour,g[pred_columns[model]],path,style)
                    ax.plot(ox,observed,color='#222222',lw=1,ls='-',label=f'Observed {reference_year} (historical context)')
                    ax.set(title=' and '.join(SCENARIO_LABELS[p] for p in pair),ylabel='Relative price deviation\n(dimensionless)',
                           xlabel='Dutch local calendar day (15–28)',xticks=np.arange(0,336,48),xticklabels=np.arange(15,29,2),ylim=(lo-pad,hi+pad))
                _emit(fig,f'unsmoothed_scenario_{season}_{year}'+('' if model==models[0] else '_'+_slug(model)),save,
                      f'Hourly scenario predictions — {season} {year} | {model} | 3% demand growth',
                      note=f'Observed {reference_year} is calendar-aligned historical context. Capacity effects need matched future-year comparisons.')


def plot_heatmap(table,value, *, models=None,year=2033,paths,growth_rates,save,style,name,title,unit,signed=False,scale=1):
    """Display existing matched summaries, with a shared colour scale and numeric cell labels."""
    demands=sorted(growth_rates,key=growth_rates.get);frames=[]
    for model in models or [None]:
        g=table.loc[table.year.eq(year)]
        if model is not None:g=g.loc[g.model.eq(model)]
        matrix=g.pivot(index='scenario',columns='demand_assumption',values=value).reindex(index=paths,columns=demands)*scale
        frames.append((model,matrix))
    finite=np.concatenate([m.to_numpy().ravel() for _,m in frames]);finite=finite[np.isfinite(finite)]
    vmax=max(float(np.max(np.abs(finite))),1e-12)
    norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax) if signed else Normalize(vmin=0,vmax=max(float(finite.max()),1e-12))
    fig,axes=_panels(len(frames))
    for ax,(model,matrix) in zip(axes.flat,frames):
        im=ax.imshow(matrix,cmap='RdBu_r' if signed else 'viridis',norm=norm,aspect='auto')
        ax.grid(False);ax.set(xticks=range(len(demands)),xticklabels=[f'{100*growth_rates[k]:g}' for k in demands],
          yticks=range(len(paths)),yticklabels=[SCENARIO_LABELS[p] for p in paths],xlabel='Annual electricity demand growth (%)',title=model or '')
        for row in range(len(paths)):
            for col in range(len(demands)):
                v=matrix.iloc[row,col]
                if np.isfinite(v):
                    rgba=im.cmap(im.norm(v));luminance=np.dot(rgba[:3],[.2126,.7152,.0722]);ax.text(col,row,f'{v:.3f}' if abs(vmax)<1 else f'{v:.1f}',ha='center',va='center',fontsize=10,color='black' if luminance>.5 else 'white')
    fig.colorbar(im,ax=list(axes.flat),label=unit,shrink=.85)
    _emit(fig,name,save,title,legend=False)


def _ecdf(ax,values, *, weights=None,**kwargs):
    """Exact empirical CDF: all finite observations, no bins, clipping or tail removal."""
    v=np.asarray(values,dtype=float);w=np.ones(len(v)) if weights is None else np.asarray(weights,dtype=float)
    good=np.isfinite(v)&np.isfinite(w)&(w>0);v=v[good];w=w[good]
    if not len(v):return
    order=np.argsort(v,kind='stable');v=v[order];w=w[order]
    ax.step(np.r_[v[0],v],np.r_[0,np.cumsum(w)/w.sum()],where='post',**kwargs)


def plot_price_distributions(hourly, *, models,pred_columns,reference_year,save,style):
    """Full-range ECDFs distinguish tails and weighting without overlapping density bands."""
    for model in models:
        fig,axes=_panels(2,sharey=True)
        for ax,demand in zip(axes.flat,['historical','high']):
            g=hourly.loc[hourly.reference_year.eq(reference_year)&hourly.demand_assumption.eq(demand)]
            for i,path in enumerate(list(style['scenario_colors'])[:4]):
                v=g.loc[g.scenario.eq(path),pred_columns[model]]
                _ecdf(ax,v,color=style['scenario_colors'][path],ls=style['line_styles'][i],label=SCENARIO_LABELS[path])
            ax.axvline(-.95,color='#555555',ls=':',lw=1,label='Low-price threshold (−0.95)')
            ax.set(title=('0.3' if demand=='historical' else '4.3')+'% annual demand growth',xlabel='Relative price deviation (dimensionless)',ylabel='Cumulative share of hours (%)')
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        _emit(fig,'relative_price_ecdf_2033_'+_slug(model),save,f'Full-range hourly price distributions — 2033 | {model}')
        fig,axes=_panels(2,sharey=True)
        for ax,demand in zip(axes.flat,['historical','high']):
            g=hourly.loc[hourly.reference_year.eq(reference_year)&hourly.demand_assumption.eq(demand)&hourly.scenario.eq('rvo_dated_roadmap')]
            _ecdf(ax,g[pred_columns[model]],color='#222222',label='Each hour equally weighted')
            _ecdf(ax,g[pred_columns[model]],weights=g.offshore_dispatched_mw,color=style['scenario_colors']['rvo_dated_roadmap'],ls='-',label='Weighted by dispatched offshore MWh')
            ax.set(title=('0.3' if demand=='historical' else '4.3')+'% annual demand growth',xlabel='Relative price deviation (dimensionless)',ylabel='Cumulative share (%)');ax.yaxis.set_major_formatter(PercentFormatter(1))
        _emit(fig,'offshore_generation_weighted_distributions_2033_'+_slug(model),save,f'Equal-hour and offshore-generation weighting — RVO 2033 | {model}')


def plot_weighted_summaries(focus, *, models,paths,save,style):
    """Paired dots compare equally weighted and offshore-weighted summaries in the same units."""
    for model in models:
        for metric,weighted,title in [('mean_relative','weighted_mean','Mean relative price'),('iqr_relative','weighted_iqr','Annual interquartile range')]:
            fig,axes=_panels(2)
            for ax,demand in zip(axes.flat,['historical','high']):
                g=focus.loc[focus.model.eq(model)&focus.demand_assumption.eq(demand)].set_index('scenario').reindex(paths)
                for y,(path,row) in enumerate(g.iterrows()):
                    ax.plot([row[metric],row[weighted]],[y,y],color='#999999',lw=1)
                ax.scatter(g[metric],range(len(paths)),color='#222222',marker='o',label='Each hour equally weighted')
                ax.scatter(g[weighted],range(len(paths)),color=style['model_colors'][model],marker='D',label='Weighted by dispatched offshore MWh')
                ax.set(yticks=range(len(paths)),yticklabels=[SCENARIO_LABELS[p] for p in paths],xlabel=title+' (relative-price units)',title=('0.3' if demand=='historical' else '4.3')+'% annual demand growth')
            _emit(fig,'demand_growth_response_'+_slug(model)+'_'+metric,save,f'{title}: effect of offshore generation weighting — 2033 | {model}')


def plot_generation_mix(tech,baseline, *, paths,growths,growth_rates,columns,with_baseline,save,style):
    """Separate additive annual energy from mean hourly demand coverage; no unit mixing."""
    for path in paths:
        for metric,scale,unit,suffix in [('dispatched_twh',1,'Annual electricity generation (TWh/year)','energy'),('mean_dispatched_fraction',100,'Mean hourly coverage of electricity demand (%)','coverage')]:
            for pair_index,pair in enumerate([growths[:2],growths[2:]]):
                fig,axes=_panels(len(pair))
                for ax,demand in zip(axes.flat,pair):
                    g=tech.loc[tech.scenario.eq(path)&tech.demand_assumption.eq(demand)];g=with_baseline(g,baseline)
                    pivot=g.pivot(index='year',columns='technology',values=metric).reindex(columns=columns)*scale
                    positions=np.arange(len(pivot));bottom=np.zeros(len(pivot))
                    for i,col in enumerate(columns):
                        vals=pivot[col].to_numpy();assert np.isfinite(vals).all()
                        ax.bar(positions,vals,bottom=bottom,color=style['technology_colors'].get(col,'#AAAAAA'),
                            edgecolor='white',linewidth=.25,hatch=style['technology_hatches'][i%len(style['technology_hatches'])],label=TECHNOLOGY_LABELS.get(col,col.replace('mix_','').replace('_mw','').replace('_',' ').capitalize()))
                        bottom+=vals
                    ax.set(xticks=positions,xticklabels=pivot.index.astype(int),xlabel='Year',ylabel=unit,
                           title=f'{100*growth_rates[demand]:g}% annual demand growth')
                    ax.tick_params(axis='x',rotation=45)
                    if metric=='mean_dispatched_fraction':ax.axhline(100,color='#222222',ls='--',lw=1)
                _emit(fig,f'absolute_generation_and_coverage_{path}_{suffix}_{pair_index+1}',save,
                      SCENARIO_LABELS[path]+' — dispatched generation' if suffix=='energy' else SCENARIO_LABELS[path]+' — demand coverage',
                      note='2025 is modelled. Residual gas is an arithmetic requirement, not capacity-constrained generation.')


def plot_annual_boxes(annual,baseline, *, models,paths,growths,growth_rates,with_baseline,save,style):
    """Exact precomputed quartiles and full min–max whiskers; four readable panels per appendix figure."""
    for model in models:
        for path in paths:
            fig,axes=plt.subplots(2,2,figsize=(7.2,7.5),sharey=True,layout='constrained')
            for ax,demand in zip(axes.flat,growths):
                g=annual.loc[annual.model.eq(model)&annual.scenario.eq(path)&annual.demand_assumption.eq(demand)].sort_values('year');g=with_baseline(g,baseline)
                stats=[dict(label=str(int(r.year)),med=r.median_relative,q1=r.q1_relative,q3=r.q3_relative,whislo=r.min_relative,whishi=r.max_relative,mean=r.mean_relative,fliers=[]) for r in g.itertuples()]
                boxes=ax.bxp(stats,showfliers=False,showmeans=True,patch_artist=True,meanprops={'marker':'.','markerfacecolor':'black','markeredgecolor':'black','markersize':5})
                for b in boxes['boxes']:b.set_facecolor(style['scenario_colors'][path]);b.set_alpha(.5)
                ax.axhline(0,color='#666666',lw=.8);ax.set(title=f'{100*growth_rates[demand]:g}% annual demand growth',xlabel='Year',ylabel='Relative price deviation\n(dimensionless)');ax.tick_params(axis='x',rotation=60)
            _emit(fig,'appendix_annual_distribution_boxes_'+_slug(model)+'_'+path,save,
                  f'Annual hourly price distributions — {model} | {SCENARIO_LABELS[path]}',
                  note='Whiskers: full minimum–maximum; boxes: Q1–Q3; dots: means. 2025 is a modelled baseline.',legend=False,note_width=28)


def plot_conditional_overview(test, *, timezone,save,style):
    """Plot the two historical windows with observed prices and conditional predictions.

    `test` supplies the hourly observations, mean and quantile predictions.
    Use `timezone` to select and label local hours, and `style` and `save` to
    format and export the figure. Report empirical coverage of the 50% and 80%
    conditional intervals in each displayed window.
    """
    local=test.index.tz_convert(timezone)
    fig,axes=_panels(2,sharey=True)
    for ax,month in zip(axes.flat,(1,7)):
        g=test.loc[(local.month==month)&(local.day>=15)&(local.day<=28)]
        t=g.index.tz_convert(timezone)
        color=style['model_colors']['XGBoost']
        ax.fill_between(t,g.q10.to_numpy(),g.q90.to_numpy(),color=color,alpha=.18,label='80% conditional interval')
        ax.fill_between(t,g.q25.to_numpy(),g.q75.to_numpy(),color=color,alpha=.30,label='50% conditional interval')
        ax.plot(t,g.relative_actual,color='#222222',lw=1,label='Observed hourly price')
        ax.plot(t,g.XGBoost,color=style['conditional_mean_color'],lw=1.3,label='XGBoost mean')
        ax.plot(t,g.q50,color=color,lw=1.3,label='XGBoost median')
        ax.axhline(-.95,color='#777777',ls=':',lw=.8,label='Low-price threshold (−0.95)')
        coverage50=100*((g.relative_actual>=g.q25)&(g.relative_actual<=g.q75)).mean()
        coverage80=100*((g.relative_actual>=g.q10)&(g.relative_actual<=g.q90)).mean()
        ax.set(title=f'{"January" if month==1 else "July"} 15–28, 2025 | coverage: 50% interval {coverage50:.1f}%; 80% interval {coverage80:.1f}%',
               xlabel='Dutch local date and time',ylabel='Relative price deviation\n(dimensionless)')
    _emit(fig,'historical_conditional_intervals_two_weeks',save,
          'Observed prices, mean predictions and conditional intervals — 2025',
          note='Hourly relative price deviations; conditional intervals, not confidence intervals for a mean or scenario.')


def plot_conditional_hours(test, *, timezone,save,style):
    """Save the historical overview plus one figure per season and interval level.

    `test` supplies observed hourly prices and conditional quantiles. Use
    `timezone` to select the local windows, and `style` and `save` to render
    the outputs. Report observed coverage separately for each interval.
    """
    plot_conditional_overview(test,timezone=timezone,save=save,style=style)
    local=test.index.tz_convert(timezone)
    for month,season in [(1,'winter'),(7,'summer')]:
        g=test.loc[(local.month==month)&(local.day>=15)&(local.day<=28)];t=g.index.tz_convert(timezone)
        for low,high,level,suffix in [('q10','q90',80,''),('q25','q75',50,'_50_percent')]:
            fig,axes=_panels(1);ax=axes.flat[0]
            ax.fill_between(t,g[low].to_numpy(),g[high].to_numpy(),color=style['model_colors']['XGBoost'],alpha=.22,label=f'{level}% conditional price interval')
            ax.plot(t,g.relative_actual,color='#222222',lw=1,label='Observed hourly price')
            ax.plot(t,g.q50,color=style['model_colors']['XGBoost'],lw=1.4,ls='-',label='Conditional median')
            ax.axhline(-.95,color='#777777',ls=':',lw=.8,label='Low-price threshold (−0.95)')
            coverage=100*((g.relative_actual>=g[low])&(g.relative_actual<=g[high])).mean()
            ax.set(xlabel='Dutch local date and time',ylabel='Relative price deviation\n(dimensionless)',title=f'Empirical coverage in displayed window: {coverage:.1f}%')
            _emit(fig,'historical_conditional_intervals_two_weeks_'+season+suffix,save,
                  f'Hourly conditional price interval — {"January" if month==1 else "July"} 15–28, 2025',
                  note='Conditional interval for relative price deviations. Not a confidence interval for a mean or scenario.')


def plot_growth_trajectories(table, *, growths,growth_rates,save,style):
    """Four main assumptions and three intermediate assumptions in separate figures."""
    groups=[('main',list(growths)),('intermediate',[d for d in growth_rates if d not in growths])]
    for suffix,demands in groups:
        if not demands:continue
        fig,axes=_panels(2)
        for i,demand in enumerate(demands):
            g=table.loc[table.demand_assumption.eq(demand)].sort_values('year')
            for ax,col in zip(axes.flat,['demand_multiplier','demand_twh']):
                ax.plot(g.year,g[col],color=list(style['growth_colors'])[i],ls=style['line_styles'][i%4],marker=style['markers'][i%4],ms=4,label=f'{100*growth_rates[demand]:g}% annual demand growth')
        axes.flat[0].axhline(1,color='#666666',ls=':',lw=.8)
        axes.flat[0].set(xlabel='Year',ylabel='Demand relative to 2025\n(dimensionless multiplier)',title='Compounded hourly demand multiplier')
        axes.flat[1].set(xlabel='Year',ylabel='Annual electricity demand (TWh/year)',title='Annual demand')
        _emit(fig,'figure_5_6_demand_and_multiplier_reference_year'+('' if suffix=='main' else '_intermediate'),save,
              'Electricity demand development — '+suffix+' growth assumptions')


def plot_matched_effects(table, *, models,paths,reference_year,coal_exit,save,style):
    """Expansion minus unchanged capacity, matched on model/year/demand/reference/dispatch."""
    for model in models:
        panels=[('historical','delta_mean_relative','Mean effect: 0.3% growth',1,'Matched relative-price difference\n(dimensionless)'),
                ('high','delta_mean_relative','Mean effect: 4.3% growth',1,'Matched relative-price difference\n(dimensionless)'),
                ('historical','delta_iqr_relative','Annual IQR effect: 0.3% growth',1,'IQR difference (relative-price units)'),
                ('historical','delta_share_below_minus_0_95','Low-price frequency effect: 0.3% growth',100,'Difference in low-price frequency (percentage points)')]
        for pair_index,pair in enumerate([panels[:2],panels[2:]]):
            fig,axes=_panels(2)
            for ax,(demand,metric,title,scale,unit) in zip(axes.flat,pair):
                for path in paths:
                    g=table.loc[table.model.eq(model)&table.scenario.eq(path)&table.demand_assumption.eq(demand)&table.reference_year.eq(reference_year)].sort_values('year')
                    # No invented baseline/effect point is inserted; plot actual matched outputs only.
                    _line(ax,g.year,scale*g[metric],path,style,marker=True)
                ax.axhline(0,color='#444444',lw=.9);ax.axvline(coal_exit,color='#777777',ls=':',lw=1)
                ax.set(title=title,xlabel='Year',ylabel=textwrap.fill(unit,35))
            _emit(fig,'figure_5_9_matched_capacity_effects_'+_slug(model)+('_spread_frequency' if pair_index else ''),save,
                  f'Matched offshore-capacity effects — {model}',note=f'Expansion minus unchanged capacity; {reference_year} reference. Dotted vertical line: 2030 coal phase-out.')


def plot_balance_diagnostics(table,baseline, *, paths,growth_rates,with_baseline,coal_exit,save,style):
    """Keep hour frequencies distinct from annual TWh quantities."""
    panels=[('surplus_before_share','Hours with excess before dispatch',100,'Share of hours (%)'),
            ('unresolved_surplus_share','Hours with excess after dispatch',100,'Share of hours (%)'),
            ('renewable_curtailment_gwh','Simulated renewable curtailment',.001,'Renewable curtailment (TWh/year)'),
            ('coal_policy_retirement_gwh','Coal generation removed by phase-out',.001,'Coal generation removed (TWh/year)')]
    for demand in ['historical','moderate']:
        for j,pair in enumerate([panels[:2],panels[2:]]):
            fig,axes=_panels(2)
            for ax,(metric,title,scale,unit) in zip(axes.flat,pair):
                for path in paths:
                    g=table.loc[table.scenario.eq(path)&table.demand_assumption.eq(demand)].sort_values('year');g=with_baseline(g,baseline)
                    _line(ax,g.year,scale*g[metric],path,style,marker=True)
                ax.set(title=title,xlabel='Year',ylabel=unit);ax.axvline(coal_exit,color='#777777',ls=':',lw=1)
            _emit(fig,'generation_balance_and_curtailment_diagnostics_'+demand+('_energy' if j else '_hours'),save,
                  f'Domestic generation balance — {100*growth_rates[demand]:g}% annual demand growth',
                  note='Simulated domestic accounting; curtailment is not observed market curtailment.')


def plot_reference_sensitivity(table,baseline, *,growths,growth_rates,with_baseline,save,style):
    """Two reference profiles per panel rather than eight overlapping trajectories."""
    for demand in growths:
        fig,axes=_panels(2)
        for ref,ls,color in [(2025,'-',style['model_colors']['XGBoost']),(2024,'--','#777777')]:
            g=table.loc[table.reference_year.eq(ref)&table.model.eq('XGBoost')&table.scenario.eq('rvo_dated_roadmap')&table.demand_assumption.eq(demand)&table.year.gt(2025)].sort_values('year');g=with_baseline(g,baseline,ref)
            for ax,metric,title in zip(axes.flat,['mean_relative','iqr_relative'],['Annual mean relative price','Annual IQR of hourly relative prices']):
                ax.plot(g.year,g[metric],color=color,ls=ls,marker='o' if ref==2025 else 's',ms=4,label=f'{ref} reference'+(' (primary)' if ref==2025 else ' (sensitivity)'))
                ax.set(xlabel='Year',ylabel='Relative-price units',title=title)
        _emit(fig,'reference_year_price_distribution_sensitivity_'+demand,save,
              f'Reference-profile sensitivity — XGBoost, RVO | {100*growth_rates[demand]:g}% growth')


def plot_solar_context(table, *,growths,growth_rates,save,style):
    """Available solar is fixed power; demand coverage and dispatched solar are distinct."""
    fig,axes=_panels(2)
    for i,demand in enumerate(growths):
        g=table.loc[table.demand_assumption.eq(demand)].sort_values('year')
        axes.flat[0].plot(g.year,100*g.mean_solar_fraction_pre_dispatch,color=style['growth_colors'][i],ls=style['line_styles'][i],marker=style['markers'][i],label=f'{100*growth_rates[demand]:g}% demand growth')
        axes.flat[1].plot(g.year,g.solar_dispatched_mean_mw/1000,color=style['growth_colors'][i],ls=style['line_styles'][i],marker=style['markers'][i])
    base=table.loc[table.demand_assumption.eq(growths[0])].sort_values('year')
    axes.flat[1].plot(base.year,base.solar_available_mean_mw/1000,color='#222222',ls=':',label='Available solar (all growth rates)')
    axes.flat[0].set(title='Available solar relative to demand',xlabel='Year',ylabel='Mean hourly solar coverage (%)')
    axes.flat[1].set(title='Solar after simulated curtailment',xlabel='Year',ylabel='Mean solar power (GW)')
    _emit(fig,'solar_availability_and_dispatched_production',save,'Solar availability, demand coverage and dispatch — RVO roadmap')


def plot_gas_adequacy(physical,baseline, *,paths,reference_year,bound,with_baseline,save,style):
    """Plot the peak residual gas requirement and exceedance hours for high demand.

    Read the simulated annual summaries from `physical` for each of the
    requested `paths`. Use `with_baseline` to include the `baseline` profile.
    If `bound` is finite, mark installed capacity for `reference_year` as a
    diagnostic reference. Use `style` and `save` to render and export the figure.
    """
    fig,axes=_panels(2)
    for path in paths:
        g=physical.loc[physical.scenario.eq(path)&physical.demand_assumption.eq('high')].sort_values('year');g=with_baseline(g,baseline)
        _line(axes.flat[0],g.year,g.max_residual_gas_requirement_mw/1000,path,style,marker=True)
        _line(axes.flat[1],g.year,g.hours*g.gas_requirement_above_capacity_share,path,style,marker=True)
    if np.isfinite(bound):axes.flat[0].axhline(bound/1000,color='#222222',ls=':',lw=1.5,label=f'Installed gas capacity ({reference_year})')
    axes.flat[0].set(title='Maximum arithmetic residual gas requirement',xlabel='Year',ylabel='Residual gas requirement (GW)')
    axes.flat[1].set(title='Hours above installed gas capacity',xlabel='Year',ylabel='Gas-capacity exceedance (hours/year)')
    _emit(fig,'gas_requirement_capacity_diagnostic',save,'Gas adequacy — 4.3% annual demand growth',
          note='Arithmetic residual requirements are not necessarily feasible generation; gas capacity does not constrain dispatch.')


def plot_supplement_paths(table,metric, *,growths,growth_rates,paths,save,style,name,title,unit,scale=1):
    """Separate the principal matched comparison from four-pathway sensitivity panels."""
    for primary in [True,False]:
        fig,axes=plt.subplots(2,2,figsize=(7.2,7.6),sharex=True,sharey=True,layout='constrained')
        selected=['rvo_dated_roadmap','fixed_reference_capacity'] if primary else list(paths)
        for ax,demand in zip(axes.flat,growths):
            for path in selected:
                g=table.loc[table.demand_assumption.eq(demand)&table.scenario.eq(path)].sort_values('year')
                _line(ax,g.year,scale*g[metric],path,style,marker=True)
            ax.set(title=f'{100*growth_rates[demand]:g}% annual demand growth',xlabel='Year',ylabel=textwrap.fill(unit,35))
        _emit(fig,name+('' if primary else '_capacity_sensitivity'),save,title+(' — RVO versus unchanged capacity' if primary else ' — capacity-path sensitivity'))


def prepare_publication_figure(fig, *,style):
    """Readable manuscript-scale fonts and dates for existing, otherwise useful plots.

    This touches presentation only: artist data, limits, bin boundaries and statistical
    values are never modified. Newly designed figure families manage their own layout.
    """
    from matplotlib import dates as mdates
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    # Solid dense curves are easier to follow. Preserve two-point reference
    # lines and sparse grey benchmark comparisons, including their legends.
    series_styles={}
    if style.get('solid_data_lines', False):
        for ax in fig.axes:
            for line in ax.lines:
                n=len(line.get_xdata())
                rgb=to_rgba(line.get_color())[:3]
                sparse_grey=(n<=style.get('sparse_reference_max_points',48)
                             and max(rgb)-min(rgb)<.025)
                if n>2 and not sparse_grey and line.get_linestyle() not in ('None','none','',' '):
                    line.set_linestyle('-')
                if line.get_label() and not line.get_label().startswith('_'):
                    series_styles[line.get_label()]=line.get_linestyle()
        legends=[*fig.legends,*[ax.get_legend() for ax in fig.axes if ax.get_legend()]]
        for legend in legends:
            for handle,text in zip(legend.legend_handles,legend.get_texts()):
                if isinstance(handle,Line2D) and text.get_text() in series_styles:
                    handle.set_linestyle(series_styles[text.get_text()])
    primary_axes=[ax for ax in fig.axes if not hasattr(ax,'_colorbar') or ax._colorbar is None]
    if not getattr(fig,'_publication_ready',False) and len(primary_axes)<=4:
        rows=max((ax.get_subplotspec().get_gridspec().nrows for ax in primary_axes if ax.get_subplotspec() is not None),default=1)
        fig.set_size_inches(7.2,max(3.8,3.5*rows+.5))
    for ax in fig.axes:
        ax.title.set_fontsize(style['font_size']);ax.xaxis.label.set_fontsize(style['font_size']);ax.yaxis.label.set_fontsize(style['font_size'])
        for text in [*ax.get_xticklabels(),*ax.get_yticklabels(),*ax.texts]:
            if text.get_fontsize()<10:text.set_fontsize(10)
        if isinstance(ax.xaxis.get_major_locator(),mdates.DateLocator):
            locator=mdates.AutoDateLocator(minticks=4,maxticks=6,tz=ax.xaxis.get_units())
            ax.xaxis.set_major_locator(locator);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator,tz=ax.xaxis.get_units()))
        legend=ax.get_legend()
        if legend:
            for text in legend.get_texts():text.set_fontsize(10)
    for legend in fig.legends:
        for text in legend.get_texts():text.set_fontsize(10)
    if fig._suptitle:fig._suptitle.set_fontsize(12)
