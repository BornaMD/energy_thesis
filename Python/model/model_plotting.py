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
    fig, ax = plt.subplots(figsize=plot_options['density_figsize'], layout='constrained')
    heat = ax.hexbin(actual, pred, gridsize=plot_options['density_gridsize'], bins='log', mincnt=1)
    limits = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    ax.plot(limits, limits, color=REFERENCE_COLOR, label='Perfect prediction')
    fig.colorbar(heat, ax=ax, label='Observations per hexagon (log scale)')
    ax.set(xlabel='Observed price (EUR/MWh)', ylabel='Predicted price (EUR/MWh)',
           title=f'Historical test: {ex_model_label(chosen)}')
    ax.legend()
    ex_finish_figure(fig, '01_density_scatter.png', cfg)

    fig, ax = plt.subplots(figsize=plot_options['wide_figsize'])
    rank = 100 * np.arange(1, len(actual) + 1) / len(actual)
    ax.plot(rank, np.sort(actual)[::-1], label='Actual')
    ax.plot(rank, np.sort(pred)[::-1], label='Predicted')
    ax.axhline(0, color=REFERENCE_COLOR, linewidth=1)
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
    ax.axhline(0, color=REFERENCE_COLOR)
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
        ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, label='Perfect calibration')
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
    ax.axhline(0, color=REFERENCE_COLOR)
    ax.set(xlabel='Window end (UTC)' if rolling else 'Calendar month',
           ylabel='Relative-price change per +1 pp offshore wind',
           title=('Trailing 30-day' if rolling else 'Monthly') + ' OLS response at 15% solar and 15 GW demand')
    ax.legend()
    ex_finish_figure(fig, '09_rolling_wind_response.png' if rolling else '08_monthly_wind_response.png', cfg)

# Publication rendering: callers retain all scientific calculations and inputs.
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm, to_rgba
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoLocator, PercentFormatter, MaxNLocator, MultipleLocator, ScalarFormatter
from matplotlib.transforms import Bbox
from cycler import cycler
import textwrap
import re
from itertools import combinations

REFERENCE_COLOR = '#B23C38'
COAL_EXIT_COLOR = '#AE497B'
OBSERVED_COLOR = '#553771'
GRID_COLOR = '#D9D9D9'
REFERENCE_YEAR_COLORS = {2024: '#9041A5', 2025: '#2864B4'}
EVENT_MODEL_STYLES = {
    'XGBoost classifier': ('#2864B4', 'o'),
    'Logistic regression': ('#A23F77', 's'),
    'XGBoost mean (hard event)': ('#24816A', '^'),
    'Random Forest mean (hard event)': ('#C46B23', 'D'),
}
PUBLICATION_STYLE = {'font_size': 11,
 'line_width': 1.6,
 'scenario_colors': {'linear_500mw_annual_growth': '#2864B4',
                     'visser_delayed_development': '#C46B23',
                     'rvo_dated_roadmap': '#24816A',
                     'accelerated_indicative_roadmap': '#9041A5',
                     'fixed_reference_capacity': '#8A6A06',
                     'original_2028_benchmark': '#A23F77'},
 'model_colors': {'XGBoost': '#2864B4', 'Random Forest': '#C46B23', 'Ridge': '#9041A5'},
 'markers': ('o', 's', '^', 'D'),
 'growth_colors': {'historical': '#2864B4', 'conservative': '#C46B23',
                   'moderate': '#24816A', 'high': '#9041A5',
                   'growth_0_5': '#1E69A4', 'growth_1_0': '#19864A', 'growth_2_0': '#AE497B'},
 'technology_colors': {'offshore_wind_mw': '#2864B4',
                       'onshore_wind_mw': '#2CA02C',
                       'solar_mw': '#D49A23',
                       'mix_coal_mw': '#444444',
                       'mix_lignite_mw': '#777777',
                       'mix_nuclear_mw': '#9041A5',
                       'mix_biomass_mw': '#24816A',
                       'mix_waste_mw': '#BCBD22',
                       'mix_other_non_solar_mw': '#E377C2',
                       'mix_gas_mw': '#C46B23',
                       'mix_hydro_mw': '#17BECF',
                       'mix_hydro_run_of_river_mw': '#17BECF'},
 'technology_hatches': ('',),
 'conditional_mean_color': '#C46B23'}

SCENARIO_LABELS = {
    'linear_500mw_annual_growth': 'Linear offshore expansion',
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
        'grid.color': GRID_COLOR, 'grid.alpha': .65, 'grid.linewidth': .55,
        'axes.axisbelow': True, 'lines.linewidth': line_width, 'lines.linestyle': '-',
        'font.family': 'DejaVu Sans', 'axes.ymargin': .06, 'axes.xmargin': .06,
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'axes.prop_cycle': cycler(color=[*list(scenario_colors.values())[:4],
                                        '#AD4079', '#8A6A06', '#D2473A'])})


def _panels(n=2, *, horizontal=False, sharey=False):
    """Create `n` subplots in a row or column, with an optional shared y-axis."""
    if horizontal:
        return plt.subplots(1,n,figsize=(7.2,3.8),squeeze=False,sharey=sharey,layout='constrained')
    return plt.subplots(n,1,figsize=(7.2,3.4*n+.5),squeeze=False,sharey=sharey,layout='constrained')


def _slug(value):
    """Turn a label into a lowercase filename component with underscores."""
    return re.sub(r'[^a-z0-9]+','_',str(value).lower()).strip('_')


def _finite_bounds(series):
    bounds = []
    for values in series:
        if isinstance(values, (pd.Series, pd.DataFrame, pd.Index)):
            values = values.to_numpy(dtype=float, na_value=np.nan)
        else:
            values = np.ma.asarray(values, dtype=float).filled(np.nan)
        finite = values[np.isfinite(values)]
        if finite.size:
            bounds.extend((finite.min(), finite.max()))
    return (min(bounds), max(bounds)) if bounds else None


def padded_limits(*series, kind='range', padding=.06):
    """Return rounded enclosing limits and a major tick step for displayed values.

    Policies are range, symmetric, magnitude (zero baseline), nonnegative,
    percent (0–100 bounds), and probability (fixed 0–1).
    """
    if kind == 'probability':
        return (0., 1.), .25
    bounds = _finite_bounds(series)
    if bounds is None:
        return None, None
    low, high = bounds
    if kind == 'symmetric':
        magnitude = max(abs(low), abs(high))
        low, high = -magnitude, magnitude
    elif kind == 'magnitude' and low >= 0:
        low = 0.
    span = high - low
    margin = padding * (span if span else abs(high) or 1.)
    low, high = low - margin, high + margin
    if kind in ('magnitude', 'nonnegative') and bounds[0] >= 0.:
        low = max(0., low)
    elif kind == 'percent' and 0 <= bounds[0] <= bounds[1] <= 100:
        low, high = max(0., low), min(100., high)
    locator = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    tick_marks = locator.tick_values(low, high)
    step = tick_marks[2] - tick_marks[1]
    increment = step / 4
    low = np.floor(low / increment) * increment
    high = np.ceil(high / increment) * increment
    if kind == 'percent' and 0 <= bounds[0] <= bounds[1] <= 100:
        low, high = max(0., low), min(100., high)
    return (float(low), float(high)), float(step)


def scale_axes(axes, *, axis='y', kind='range', values=None):
    """Set common limits from the marked data extent, including collection intervals.

    An explicit array is useful when comparing figures or where an artist's
    data limits omit some of its vertices. Keep the original artists intact.
    """
    axes = list(np.asarray(axes, dtype=object).flat)
    if values is None:
        intervals = 'intervaly' if axis == 'y' else 'intervalx'
        values = [getattr(ax.dataLim, intervals) for ax in axes]
    limits, step = padded_limits(*values, kind=kind)
    if limits is None:
        return
    for ax in axes:
        obj = ax.yaxis if axis == 'y' else ax.xaxis
        (ax.set_ylim if axis == 'y' else ax.set_xlim)(limits)
        obj.set_major_locator(MultipleLocator(step))
        obj.set_major_formatter(PercentFormatter(1) if kind == 'probability'
                                else ScalarFormatter(useOffset=False))
    bounds = _finite_bounds(values)
    if not np.isfinite(limits).all():
        raise ValueError(f'Invalid {axis}-axis limits {limits}')
    if bounds is not None and (bounds[0] < limits[0] - 1e-10 or bounds[1] > limits[1] + 1e-10):
        raise ValueError(f'{axis}-axis limits {limits} exclude displayed data {bounds}')


def trajectory_overlaps(ax, *, tolerance=.02, fraction=.5):
    """Flag labelled lines within 2% of the y range for at least half the common x values."""
    series = []
    for line in ax.lines:
        x, y = line.get_data(orig=False)
        label = line.get_label()
        if len(x) < 3 or len(x) > 400 or not label or label.startswith('_'):
            continue
        mask = np.isfinite(x) & np.isfinite(y)
        series.append((label, x[mask], y[mask]))
    threshold = tolerance * abs(np.diff(ax.get_ylim())[0])
    for (name_a, xa, ya), (name_b, xb, yb) in combinations(series, 2):
        common, i, j = np.intersect1d(xa, xb, return_indices=True)
        if common.size and common.size >= max(3, .5 * min(len(xa), len(xb))):
            close = float(np.mean(np.abs(ya[i] - yb[j]) <= threshold))
            if close >= fraction:
                yield (name_a, name_b, round(close, 3))


def _emit(fig, name, save, title, *, note=None, legend=True, note_width=55, legend_columns=2):
    """Add a title, optional shared legend and note, then call `save(fig, name)`.

    `note_width` controls how many characters the explanatory note wraps at.
    """
    fig.suptitle('\n'.join(textwrap.fill(row, 80) for row in title.splitlines()), fontsize=12)
    if legend:
        pairs={}
        for ax in fig.axes:
            h,l=ax.get_legend_handles_labels()
            for handle,label in zip(h,l):
                if label and not label.startswith('_'):pairs.setdefault(publication_label(label),handle)
        if pairs:
            fig.legend(list(pairs.values()),list(pairs),loc='outside lower center',
                       ncols=legend_columns,frameon=False,fontsize=10)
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
    colors={**style['scenario_colors'],**style['model_colors'],**style['growth_colors']}
    order = next((list(style[group]) for group in ('scenario_colors', 'model_colors', 'growth_colors')
                  if key in style[group]), [])
    index = order.index(key) if order else 0
    return ax.plot(x,y,color=colors.get(key,REFERENCE_COLOR),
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
            ax.plot([lo,hi],[lo,hi],color=REFERENCE_COLOR,lw=1,label='Perfect prediction')
            error=g.relative_prediction-g.relative_actual;den=((g.relative_actual-g.relative_actual.mean())**2).sum()
            r2=1-(error**2).sum()/den if den>0 else np.nan
            ax.text(.03,.97,f'MAE = {error.abs().mean():.3f}\nR² = {r2:.3f}\n{len(g):,} hours',
                    transform=ax.transAxes,va='top',fontsize=10,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
            ax.set(title=model,xlabel='Observed relative price deviation (dimensionless)',
                   ylabel='Predicted relative price deviation\n(dimensionless)',xlim=(lo,hi),ylim=(lo,hi))
        figures.append((fig,spec))
    norm=LogNorm(vmin=1,vmax=max(2,max(float(h.get_array().max()) for h in hexbins)))
    for h in hexbins:h.set_norm(norm)
    for fig,spec in figures:
        fig.colorbar(fig.axes[0].collections[0],ax=fig.axes,label='Hourly observations per hexagon (log scale)',shrink=.8)
        name='figure_5_1_historical_density_common_colour_scale'+('' if spec=='estimated_alpha' else '_'+spec)
        _emit(fig,name,save,
              f'Observed and predicted relative prices — 2025 | {SPEC_LABELS[spec]}')


def plot_historical_hours(predictions,target, *, models, timezone, save, style):
    """Keep every original hourly timestamp and spike; show one prediction per panel."""
    for month,season in [(1,'winter'),(7,'summer'),(4,'spring'),(10,'autumn')]:
        start=pd.Timestamp(year=2025,month=month,day=15,tz=timezone)
        index=pd.date_range(start,periods=14*24,freq='h').tz_convert('UTC')
        fig,axes=_panels(2,sharey=True)
        for ax,model in zip(axes.flat,models):
            g=predictions.loc[predictions.model.eq(model)&predictions.specification.eq('estimated_alpha')].sort_index()
            ax.plot(index.tz_convert(timezone),target.reindex(index),color=OBSERVED_COLOR,lw=1,label='Observed 2025')
            _line(ax,index.tz_convert(timezone),g.relative_prediction.reindex(index),model,style,label=model+' prediction')
            ax.set(title=model,ylabel='Relative price deviation\n(dimensionless)',xlabel='Dutch local date and time')
            ax.axhline(-.95,color=REFERENCE_COLOR,lw=.8)
        scale_axes(axes)
        fig._hourly_point_counts=[len(index)]*4
        _emit(fig,f'historical_unsmoothed_{season}_2025',save,
              f'Observed and predicted hourly prices — {start:%B} 15–28, 2025',
              note='EWMA; estimated RestOther. Red line marks relative price −0.95.')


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
            ax.axvline(0,color=REFERENCE_COLOR,lw=.8)
            _emit(fig,'figure_5_4_block_permutation_importance_'+_slug(model)+('' if spec=='estimated_alpha' else '_'+spec),save,
                  f'Predictive importance — {model} | {SPEC_LABELS[spec]}',note='24-hour block permutation; predictive associations, not causal effects.',legend=False)


def plot_ale(table, *, models, specs, save, style):
    """Observed-support ALE only; percentage coverage and common effect-axis limits."""
    for spec in ['estimated_alpha',*[s for s in specs if s!='estimated_alpha']]:
        fig,axes=_panels(2,sharey=True)
        for ax,feature,title in zip(axes.flat,['offshore_wind_fraction','onshore_wind_fraction'],['Offshore wind','Onshore wind']):
            for model in models:
                g=table.loc[table.model.eq(model)&table.specification.eq(spec)&table.feature.eq(feature)].sort_values('fraction_midpoint')
                _line(ax,100*g.fraction_midpoint,g.centred_relative_effect,model,style,marker=True)
            ax.axhline(0,color=REFERENCE_COLOR,lw=.8)
            ax.set(title=title,xlabel='Generation coverage of electricity demand (%)',
                   ylabel='Centred relative-price effect\n(relative-price units)')
        scale_axes(axes, values=[table.centred_relative_effect, [0]])
        _emit(fig,'figure_5_5_wind_ale'+('' if spec=='estimated_alpha' else '_'+spec),save,
              'Accumulated local effects — '+SPEC_LABELS[spec],note='Shown only at estimated points within observed support; not causal effects.')
    plot_ale_comparison(table,models=models,specs=specs,save=save,style=style)


def plot_ale_comparison(table, *, models,specs,save,style):
    """Retain the original comprehensive four-panel ALE comparison for reference."""
    fig,axes=plt.subplots(2,2,figsize=(7.2,7.5),sharey=True,layout='constrained')
    colors=list(style['scenario_colors'].values())[:4]
    for row,model in zip(axes,models):
        for ax,feature,title in zip(row,['offshore_wind_fraction','onshore_wind_fraction'],['Offshore wind','Onshore wind']):
            for spec,color in zip(specs,colors):
                g=table.loc[table.model.eq(model)&table.specification.eq(spec)&table.feature.eq(feature)].sort_values('fraction_midpoint')
                ax.plot(100*g.fraction_midpoint,g.centred_relative_effect,color=color,marker='o',ms=3,label=SPEC_LABELS[spec])
            ax.axhline(0,color=REFERENCE_COLOR,lw=.8)
            ax.set(title=model+' — '+title,xlabel='Generation coverage of demand (%)',
                   ylabel='Centred relative-price effect\n(relative-price units)')
    scale_axes(axes, values=[table.centred_relative_effect, [0]])
    _emit(fig,'figure_5_5_wind_ale_specification_comparison',save,
          'Wind ALE across estimators and treatments of Other',
          note='Detailed reference comparison; observed support only. Predictive associations, not causal effects.',note_width=28)


def plot_retrospective_price_distributions(simulated, observed, *, prediction_columns, save):
    """Plot the original 2025 retrospective densities with one outside legend."""
    historical = simulated.loc[simulated.demand_assumption.eq('historical')].sort_index()
    actual = observed.reindex(historical.index).dropna()
    fig, axes = plt.subplots(1, len(prediction_columns), figsize=(7.2, 4), layout='constrained')
    for ax, (model, column) in zip(axes, prediction_columns.items()):
        prediction = historical[column]
        bins = np.linspace(min(actual.min(), prediction.min()), max(actual.max(), prediction.max()), 85)
        ax.hist(actual, bins=bins, density=True, histtype='step', lw=1.5, color=OBSERVED_COLOR, label='Observed 2025')
        ax.hist(prediction, bins=bins, density=True, histtype='step', lw=1.5,
                color=REFERENCE_YEAR_COLORS[2024], label='Simulated 2025 from 2024')
        ax.set(title=model, xlabel='Relative price (dimensionless)')
        ax.grid(alpha=.2)
    fig.supylabel('Density')
    scale_axes(axes, axis='y', kind='nonnegative')
    scale_axes(axes, axis='x')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False)
    fig._publication_ready = True
    save(fig, 'scenario_backtest_2025_distribution')


def plot_annual_paths(annual,baseline, *, models, growths, growth_rates, paths, with_baseline, coal_exit, save, style):
    """Keep estimator disagreement visible without overlaying estimators and pathways."""
    annual = _central_2025_prices(annual)
    baseline = _central_2025_prices(baseline)
    for model in models:
        for pair_index,pair in enumerate([growths[:2],growths[2:]]):
            fig,axes=_panels(len(pair))
            for ax,demand in zip(axes.flat,pair):
                for path in paths:
                    g=annual.loc[annual.model.eq(model)&annual.demand_assumption.eq(demand)&annual.scenario.eq(path)].sort_values('year')
                    g=with_baseline(g,baseline)
                    _line(ax,g.year,g.mean_relative,path,style,marker=True)
                comparison=annual.loc[annual.demand_assumption.eq(demand)&annual.model.isin(models)
                                      &annual.scenario.isin(paths)&annual.year.gt(2025)]
                ax.set(title=f'{100*growth_rates[demand]:g}% annual demand growth',xlabel='Year',
                       ylabel='Annual mean relative price\n(dimensionless)')
                ax.axhline(0,color=REFERENCE_COLOR,lw=.8);ax.axvline(coal_exit, color=COAL_EXIT_COLOR,lw=1,label='Coal phase-out (2030)')
                scale_axes([ax], values=[comparison.mean_relative, baseline.loc[baseline.model.isin(models), 'mean_relative'], [0]])
                ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
            _emit(fig,'figure_5_7_annual_mean_relative_prices_'+_slug(model)+('_additional_growth' if pair_index else ''),save,
                  f'Annual mean relative prices — {model}',note='2025 is a modelled baseline. Axis limits match between estimators for each demand assumption.')


def _central_2025_prices(table):
    """Select the thesis scenario context from an existing annual results table."""
    return table.loc[table.reference_year.eq(2025) & table.fit_end_year.eq(2025) & table.dispatch_policy.eq('central')]


def with_modelled_baseline(frame, baseline, ref=None):
    """Prepend the modelled reference-year context used by the notebook figures."""
    if frame.empty:
        return frame
    ref = int(frame.reference_year.iloc[0] if ref is None else ref)
    base = baseline.loc[baseline.reference_year.eq(ref)].copy()
    for column in ('model', 'technology'):
        if column in frame:
            base = base.loc[base[column].isin(frame[column].unique())]
    if len(frame.scenario.unique()) == 1:
        base['scenario'] = frame.scenario.iloc[0]
    if len(frame.demand_assumption.unique()) == 1:
        base['demand_assumption'] = frame.demand_assumption.iloc[0]
        if 'annual_demand_growth' in frame:
            base['annual_demand_growth'] = frame.annual_demand_growth.iloc[0]
    return pd.concat([base.reindex(columns=frame.columns), frame.loc[frame.year.gt(ref)]],
                     ignore_index=True).sort_values('year')


def plot_matched_annual_means(annual, baseline, *, models, growths, growth_rates, paths, coal_exit, save, style):
    """Show annual means on one common scale, starting at the modelled 2025 baseline."""
    scenarios = (*paths, 'fixed_reference_capacity')
    keys = ['model', 'demand_assumption', 'scenario', 'year']
    years = np.arange(2025, 2034)
    future = _central_2025_prices(annual).set_index(keys, verify_integrity=True).mean_relative
    selection = pd.MultiIndex.from_product([models, growths, scenarios, years[1:]], names=keys)
    paths_by_year = future.loc[selection].unstack('year')
    base = _central_2025_prices(baseline)
    base = base.loc[base.year.eq(2025) & base.scenario.eq('fixed_reference_capacity')]
    starts = base.set_index('model', verify_integrity=True).loc[list(models), 'mean_relative']
    paths_by_year.insert(0, 2025, paths_by_year.index.get_level_values('model').map(starts))
    values = paths_by_year.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError('The matched annual price series must contain finite values.')
    for model in models:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True, sharey=True, layout='constrained')
        for ax, demand in zip(axes.flat, growths):
            for scenario in scenarios:
                path = paths_by_year.loc[(model, demand, scenario)]
                _line(ax, years, path.to_numpy(), scenario, style, marker=True)
            ax.axhline(0, color=REFERENCE_COLOR, lw=.8)
            ax.axvline(coal_exit, color=COAL_EXIT_COLOR, lw=1, label=f'Coal phase-out ({coal_exit})')
            ax.set(title=f'{100 * growth_rates[demand]:g}% annual demand growth',
                   xlim=(2024.8, 2033.2), xticks=[2025, 2027, 2030, 2033])
        scale_axes(axes, values=[values, [0]])
        fig.supylabel('Annual mean relative price (dimensionless)')
        _emit(fig, 'annual_mean_' + _slug(model) + '_matched', save,
              f'Annual mean relative prices — {model}\n2025: modelled reference-year baseline',
              legend_columns=2)


def _growth_lines(ax, table, column, *, growths, growth_rates, coal_exit, scale, style):
    for demand in growths:
        series = table.loc[table.demand_assumption.eq(demand)].sort_values('year')
        _line(ax, series.year, scale * series[column], demand, style, marker=True,
              label=f'{100 * growth_rates[demand]:g}%')
    ax.axvline(coal_exit, color=COAL_EXIT_COLOR, lw=1, label=f'Coal phase-out ({coal_exit})')
    first = int(table.year.min())
    ax.set(xticks=[first, 2028, 2030, 2033], xlim=(first - .2, 2033.2))


def plot_demand_comparisons(annual, baseline, physical, technology, *,
                            models, paths, growths, growth_rates, coal_exit, save, style):
    """Compare growth rates on fixed pathways, using the existing central 2025 tables."""
    scenarios = (*paths, 'fixed_reference_capacity')
    years = range(2026, 2034)
    keys = ['model', 'scenario', 'demand_assumption', 'year']
    grid = pd.MultiIndex.from_product([models, scenarios, growths, years], names=keys)
    price = _central_2025_prices(annual).set_index(keys, verify_integrity=True).loc[grid].reset_index()
    base = _central_2025_prices(baseline)
    starts = base.loc[base.year.eq(2025) & base.scenario.eq('fixed_reference_capacity')].set_index(
        'model', verify_integrity=True).loc[list(models)].reset_index()
    baseline_paths = price[keys[:-1]].drop_duplicates().merge(starts, on='model', validate='many_to_one',
        suffixes=('', '_baseline'))
    price = pd.concat([price, baseline_paths[price.columns]], ignore_index=True)
    metrics = [
        ('mean_relative', 'Annual mean relative price', 'Dimensionless', 'range', 1),
        ('iqr_relative', 'Annual IQR', 'Relative-price units', 'nonnegative', 1),
        ('weighted_mean', 'Offshore-weighted mean relative price', 'Dimensionless', 'range', 1),
        ('weighted_iqr', 'Offshore-weighted IQR', 'Relative-price units', 'nonnegative', 1),
        ('share_below_minus_0_95', 'Hours with relative price < −0.95', 'Share of hours (%)', 'percent', 100),
        ('share_below_minus_1', 'Hours with relative price < −1', 'Share of hours (%)', 'percent', 100),
    ]
    rvo = 'rvo_dated_roadmap'
    common = dict(growths=growths, growth_rates=growth_rates, coal_exit=coal_exit, style=style)
    grouped = ['scenario', 'demand_assumption', 'year']
    grid = pd.MultiIndex.from_product([paths, growths, years], names=grouped)
    curtailment = _central_2025_prices(physical).set_index(grouped, verify_integrity=True).loc[
        grid, ['renewable_curtailment_gwh']]
    gas = technology.loc[technology.reference_year.eq(2025) & technology.fit_end_year.eq(2025)
                         & technology.technology.eq('mix_gas_mw')].set_index(grouped, verify_integrity=True)
    balance = curtailment.assign(residual_gas_twh=gas.loc[grid, 'dispatched_twh']).reset_index()
    energy = [
        ('renewable_curtailment_gwh', 'Renewable curtailment', 'TWh/year', 'nonnegative', .001),
        ('residual_gas_twh', 'Residual gas requirement', 'TWh/year', 'nonnegative', 1),
    ]

    def plot_panel(ax, data, metric):
        column, _, _, _, scale = metric
        _growth_lines(ax, data, column, scale=scale, **common)

    def capacity_grid(table, metric, suffix='', subtitle='', *, shared_values=None):
        column, title, unit, kind, scale = metric
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5), sharex=True, sharey=True, layout='constrained')
        frame = table.loc[table.scenario.isin(paths)]
        values = scale * frame[column] if shared_values is None else shared_values
        for ax, path in zip(axes.flat, paths):
            plot_panel(ax, frame.loc[frame.scenario.eq(path)], metric)
            ax.set_title(SCENARIO_LABELS[path])
        scale_axes(axes, kind=kind, values=[values])
        fig.supylabel(unit)
        _emit(fig, f'annual_{column}_by_demand_growth{suffix}', save,
              f'{title} by annual demand growth{subtitle}', legend_columns=3)

    expansion = price.loc[price.scenario.isin(paths)]
    for model in models:
        per_model = price.loc[price.model.eq(model)]
        for metric in metrics:
            column, _, _, _, scale = metric
            capacity_grid(per_model, metric, '_' + _slug(model), f' — {model}\n2025: modelled reference-year baseline',
                          shared_values=scale * expansion[column])
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True, layout='constrained')
        rvo_data = per_model.loc[per_model.scenario.eq(rvo)]
        pooled_rvo = price.loc[price.scenario.eq(rvo)]
        # Match the raw and generation-weighted quantities across columns and estimators.
        for row, pair in zip(axes, [(metrics[0], metrics[2]), (metrics[1], metrics[3])]):
            columns = [metric[0] for metric in pair]
            for ax, metric in zip(row, pair):
                plot_panel(ax, rvo_data, metric)
                ax.set_title('Equal-hour weights' if ax is row[0] else 'Offshore generation weights')
                ax.set_ylabel(('Mean relative price' if columns[0] == 'mean_relative' else 'Annual IQR')
                              if ax is row[0] else '')
            scale_axes(row, kind=pair[0][3], values=[pooled_rvo[columns]])
        _emit(fig, f'rvo_annual_price_and_weighting_by_demand_growth_{_slug(model)}', save,
              f'RVO roadmap — annual price and dispersion | {model}\n2025: modelled reference-year baseline',
              legend_columns=3)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True, layout='constrained')
    for row, metric in zip(axes, metrics[4:]):
        data = price.loc[price.scenario.eq(rvo)]
        for ax, model in zip(row, models):
            plot_panel(ax, data.loc[data.model.eq(model)], metric)
            ax.set_title(f'{model} | {metric[1].removeprefix("Hours with ")}')
        scale_axes(row, kind='percent', values=[100 * data[metric[0]]])
    fig.supylabel('Share of hours (%)')
    _emit(fig, 'rvo_annual_low_price_frequencies_by_demand_growth', save,
          'RVO roadmap — low-price frequencies by annual demand growth\n2025: modelled reference-year baseline',
          legend_columns=3)

    for metric in energy:
        capacity_grid(balance, metric)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, layout='constrained')
    for ax, metric in zip(axes, energy):
        plot_panel(ax, balance.loc[balance.scenario.eq(rvo)], metric)
        ax.set(title=metric[1], ylabel=metric[2])
        scale_axes([ax], kind=metric[3])
    _emit(fig, 'rvo_annual_curtailment_and_residual_gas_by_demand_growth', save,
          'RVO roadmap — simulated domestic balance by annual demand growth', legend_columns=3)


def plot_matched_middle50(annual, *, paths, growth_rates, save, style):
    """Display equally weighted 2033 XGBoost quartiles, means and event shares."""
    scenarios = (*paths, 'fixed_reference_capacity')
    growths = ('historical', 'high')
    price = _central_2025_prices(annual)
    keys = ['demand_assumption', 'scenario']
    price = price.loc[price.year.eq(2033) & price.model.eq('XGBoost')].set_index(keys, verify_integrity=True)
    columns = ['q1_relative', 'q3_relative', 'median_relative', 'mean_relative', 'share_below_minus_0_95']
    selection = pd.MultiIndex.from_product([growths, scenarios], names=keys)
    price = price.loc[selection, columns]
    if not np.isfinite(price.to_numpy()).all():
        raise ValueError('The matched 2033 distribution summaries must contain finite values.')
    limits = price[['q1_relative', 'q3_relative', 'median_relative', 'mean_relative']].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), sharex='col', sharey='row',
                             gridspec_kw={'width_ratios': (4.5, 1.25)}, layout='constrained')
    positions = np.arange(len(scenarios))
    colors = [style['scenario_colors'][case] for case in scenarios]
    for (ax, rates), demand in zip(axes, growths):
        rows = price.loc[demand]
        ax.axvline(0, color=REFERENCE_COLOR, lw=.8)
        ax.hlines(positions, rows.q1_relative, rows.q3_relative, colors=colors, lw=2)
        ax.scatter(rows.median_relative, positions, color=colors, marker='o', s=32, zorder=3)
        ax.scatter(rows.mean_relative, positions, facecolors='none', edgecolors=colors,
                   marker='D', s=46, zorder=4)
        ax.set(title=f'{100 * growth_rates[demand]:g}% annual demand growth',
               yticks=positions, yticklabels=[SCENARIO_LABELS[case] for case in scenarios],
               ylim=(len(scenarios) - .5, -.5))
        ax.grid(False, axis='y')
        rates.set_axis_off()
        rates.set_title('Hours with\nr < −0.95')
        for y, rate in zip(positions, rows.share_below_minus_0_95):
            rates.text(.5, y, f'{100 * rate:.2f}%', transform=rates.get_yaxis_transform(), ha='center', va='center')
    axes[-1, 0].set_xlabel('Relative price (dimensionless)')
    scale_axes(axes[:, 0], axis='x', values=[limits, [0]])
    handles = [Line2D([], [], color=OBSERVED_COLOR, lw=2, label='Q1–Q3'),
               Line2D([], [], color=OBSERVED_COLOR, marker='o', ls='', label='Median'),
               Line2D([], [], color=OBSERVED_COLOR, marker='D', markerfacecolor='none', ls='', label='Mean')]
    fig.legend(handles=handles, loc='outside lower center', ncols=3, frameon=False)
    _emit(fig, '2033_xgboost_middle50_matched', save, '2033 hourly relative prices — XGBoost', legend=False)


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
            displayed = allg.loc[allg.scenario.isin([path for pair in pairs for path in pair])]
            values = [displayed[[pred_columns[model] for model in models]].to_numpy(), observed.to_numpy()]
            for model in models:
                fig,axes=_panels(2,sharey=True)
                for ax,pair in zip(axes.flat,pairs):
                    for path in pair:
                        g=allg.loc[allg.scenario.eq(path)].sort_index();t=g.index.tz_convert(timezone)
                        _line(ax,(t.day-15)*24+t.hour,g[pred_columns[model]],path,style)
                    ax.plot(ox,observed,color=OBSERVED_COLOR,lw=1,label=f'Observed {reference_year} (historical context)')
                    ax.set(title=' and '.join(SCENARIO_LABELS[p] for p in pair),ylabel='Relative price deviation\n(dimensionless)',
                           xlabel='Dutch local calendar day (15–28)',xticks=np.arange(0,336,48),xticklabels=np.arange(15,29,2))
                scale_axes(axes, values=values)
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
    bounds = _finite_bounds([m.to_numpy() for _, m in frames]) or (0, 0)
    vmax = max(abs(bounds[0]), abs(bounds[1]), 1e-12)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax) if signed else Normalize(vmin=min(0, bounds[0]), vmax=vmax)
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
            for path in list(style['scenario_colors'])[:4]:
                v=g.loc[g.scenario.eq(path),pred_columns[model]]
                _ecdf(ax,v,color=style['scenario_colors'][path],label=SCENARIO_LABELS[path])
            ax.axvline(-.95,color=REFERENCE_COLOR,lw=1,label='Low-price threshold (−0.95)')
            ax.set(title=('0.3' if demand=='historical' else '4.3')+'% annual demand growth',xlabel='Relative price deviation (dimensionless)',ylabel='Cumulative share of hours (%)')
        scale_axes(axes, kind='probability')
        scale_axes(axes, axis='x')
        _emit(fig,'relative_price_ecdf_2033_'+_slug(model),save,f'Full-range hourly price distributions — 2033 | {model}')
        fig,axes=_panels(2,sharey=True)
        for ax,demand in zip(axes.flat,['historical','high']):
            g=hourly.loc[hourly.reference_year.eq(reference_year)&hourly.demand_assumption.eq(demand)&hourly.scenario.eq('rvo_dated_roadmap')]
            _ecdf(ax,g[pred_columns[model]],color=OBSERVED_COLOR,label='Each hour equally weighted')
            _ecdf(ax,g[pred_columns[model]],weights=g.offshore_dispatched_mw,color=style['scenario_colors']['rvo_dated_roadmap'],label='Weighted by dispatched offshore MWh')
            ax.set(title=('0.3' if demand=='historical' else '4.3')+'% annual demand growth',xlabel='Relative price deviation (dimensionless)',ylabel='Cumulative share (%)');ax.yaxis.set_major_formatter(PercentFormatter(1))
        scale_axes(axes, kind='probability')
        scale_axes(axes, axis='x')
        _emit(fig,'offshore_generation_weighted_distributions_2033_'+_slug(model),save,f'Equal-hour and offshore-generation weighting — RVO 2033 | {model}')


def plot_weighted_summaries(focus, *, models,paths,save,style):
    """Paired dots compare equally weighted and offshore-weighted summaries in the same units."""
    for model in models:
        for metric,weighted,title in [('mean_relative','weighted_mean','Mean relative price'),('iqr_relative','weighted_iqr','Annual interquartile range')]:
            fig,axes=_panels(2)
            for ax,demand in zip(axes.flat,['historical','high']):
                g=focus.loc[focus.model.eq(model)&focus.demand_assumption.eq(demand)].set_index('scenario').reindex(paths)
                for y,(path,row) in enumerate(g.iterrows()):
                    ax.plot([row[metric],row[weighted]],[y,y],color='#AE78A8',lw=1)
                ax.scatter(g[metric],range(len(paths)),color=OBSERVED_COLOR,marker='o',label='Each hour equally weighted')
                ax.scatter(g[weighted],range(len(paths)),color=style['model_colors'][model],marker='D',label='Weighted by dispatched offshore MWh')
                ax.set(yticks=range(len(paths)),yticklabels=[SCENARIO_LABELS[p] for p in paths],xlabel=title+' (relative-price units)',title=('0.3' if demand=='historical' else '4.3')+'% annual demand growth')
            visible = focus.loc[focus.model.isin(models) & focus.scenario.isin(paths)
                                & focus.demand_assumption.isin(['historical', 'high'])]
            scale_axes(axes, axis='x', values=[visible[[metric, weighted]]],
                       kind='nonnegative' if metric == 'iqr_relative' else 'range')
            _emit(fig,'demand_growth_response_'+_slug(model)+'_'+metric,save,f'{title}: effect of offshore generation weighting — 2033 | {model}')


def plot_generation_mix(tech,baseline, *, paths,growths,growth_rates,columns,with_baseline,save,style):
    """Separate additive annual energy from mean hourly demand coverage; no unit mixing."""
    for path in paths:
        for metric,scale,unit,suffix in [('dispatched_twh',1,'Generation (TWh/year)','energy'),('mean_dispatched_fraction',100,'Mean hourly demand coverage (%)','coverage')]:
            for pair_index,pair in enumerate([growths[:2],growths[2:]]):
                fig,axes=_panels(len(pair))
                fig.supylabel(unit)
                for ax,demand in zip(axes.flat,pair):
                    g=tech.loc[tech.scenario.eq(path)&tech.demand_assumption.eq(demand)];g=with_baseline(g,baseline)
                    pivot=g.pivot(index='year',columns='technology',values=metric).reindex(columns=columns)*scale
                    positions=np.arange(len(pivot));bottom=np.zeros(len(pivot))
                    for i,col in enumerate(columns):
                        vals=pivot[col].to_numpy();assert np.isfinite(vals).all()
                        ax.bar(positions,vals,bottom=bottom,color=style['technology_colors'].get(col,'#AAAAAA'),
                            edgecolor='white',linewidth=.25,hatch=style['technology_hatches'][i%len(style['technology_hatches'])],label=TECHNOLOGY_LABELS.get(col,col.replace('mix_','').replace('_mw','').replace('_',' ').capitalize()))
                        bottom+=vals
                    ax.set(xticks=positions,xticklabels=pivot.index.astype(int),
                           title=f'{100*growth_rates[demand]:g}% annual demand growth')
                    if metric=='mean_dispatched_fraction':ax.axhline(100,color=REFERENCE_COLOR,lw=1)
                scale_axes(axes, kind='magnitude')
                axes[-1,0].set_xlabel('Year')
                _emit(fig,f'absolute_generation_and_coverage_{path}_{suffix}_{pair_index+1}',save,
                      SCENARIO_LABELS[path]+' — dispatched generation' if suffix=='energy' else SCENARIO_LABELS[path]+' — demand coverage',
                      note='2025 is modelled. Residual gas is an arithmetic requirement, not capacity-constrained generation.',
                      note_width=70, legend_columns=3)


def plot_annual_boxes(annual,baseline, *, models,paths,growths,growth_rates,with_baseline,save,style):
    """Exact precomputed quartiles and full min–max whiskers; four readable panels per appendix figure."""
    for model in models:
        for path in paths:
            fig,axes=plt.subplots(2,2,figsize=(7.2,7.5),sharey=True,layout='constrained')
            for ax,demand in zip(axes.flat,growths):
                g=annual.loc[annual.model.eq(model)&annual.scenario.eq(path)&annual.demand_assumption.eq(demand)].sort_values('year');g=with_baseline(g,baseline)
                stats=[dict(label=str(int(r.year)),med=r.median_relative,q1=r.q1_relative,q3=r.q3_relative,whislo=r.min_relative,whishi=r.max_relative,mean=r.mean_relative,fliers=[]) for r in g.itertuples()]
                boxes=ax.bxp(stats,showfliers=False,showmeans=True,patch_artist=True,meanprops={'marker':'.','markerfacecolor':OBSERVED_COLOR,'markeredgecolor':OBSERVED_COLOR,'markersize':5},
                             boxprops={'edgecolor':OBSERVED_COLOR}, whiskerprops={'color':OBSERVED_COLOR},
                             capprops={'color':OBSERVED_COLOR}, medianprops={'color':style['conditional_mean_color']})
                for b in boxes['boxes']:b.set_facecolor(style['scenario_colors'][path]);b.set_alpha(.5)
                ax.axhline(0,color=REFERENCE_COLOR,lw=.8);ax.set(title=f'{100*growth_rates[demand]:g}% annual demand growth',xlabel='Year',ylabel='Relative price deviation\n(dimensionless)');ax.tick_params(axis='x',rotation=60)
            scale_axes(axes)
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
        ax.plot(t,g.relative_actual,color=OBSERVED_COLOR,lw=1,label='Observed hourly price')
        ax.plot(t,g.XGBoost,color=style['conditional_mean_color'],lw=1.3,label='XGBoost mean')
        ax.plot(t,g.q50,color=color,lw=1.3,label='XGBoost median')
        ax.axhline(-.95,color=REFERENCE_COLOR,lw=.8,label='Low-price threshold (−0.95)')
        coverage50=100*((g.relative_actual>=g.q25)&(g.relative_actual<=g.q75)).mean()
        coverage80=100*((g.relative_actual>=g.q10)&(g.relative_actual<=g.q90)).mean()
        ax.set(title=f'{"January" if month==1 else "July"} 15–28, 2025 | coverage: 50% interval {coverage50:.1f}%; 80% interval {coverage80:.1f}%',
               xlabel='Dutch local date and time',ylabel='Relative price deviation\n(dimensionless)')
    scale_axes(axes)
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
            ax.plot(t,g.relative_actual,color=OBSERVED_COLOR,lw=1,label='Observed hourly price')
            ax.plot(t,g.q50,color=style['model_colors']['XGBoost'],lw=1.4,label='Conditional median')
            ax.axhline(-.95,color=REFERENCE_COLOR,lw=.8,label='Low-price threshold (−0.95)')
            coverage=100*((g.relative_actual>=g[low])&(g.relative_actual<=g[high])).mean()
            ax.set(xlabel='Dutch local date and time',ylabel='Relative price deviation\n(dimensionless)',title=f'Empirical coverage in displayed window: {coverage:.1f}%')
            # Match both interval levels to the observations and outer bounds in this window.
            scale_axes(axes, values=[g[['relative_actual', 'q10', 'q90', 'q50']], [-.95]])
            _emit(fig,'historical_conditional_intervals_two_weeks_'+season+suffix,save,
                  f'Hourly conditional price interval — {"January" if month==1 else "July"} 15–28, 2025',
                  note='Conditional interval for relative price deviations. Not a confidence interval for a mean or scenario.')


def plot_growth_trajectories(table, *, growths,growth_rates,save,style):
    """Four main assumptions and three intermediate assumptions in separate figures."""
    groups=[('main',list(growths)),('intermediate',[d for d in growth_rates if d not in growths])]
    for suffix,demands in groups:
        if not demands:continue
        fig,axes=_panels(2)
        for demand in demands:
            g=table.loc[table.demand_assumption.eq(demand)].sort_values('year')
            for ax,col in zip(axes.flat,['demand_multiplier','demand_twh']):
                _line(ax, g.year, g[col], demand, style, marker=True, label=f'{100*growth_rates[demand]:g}% annual demand growth')
        axes.flat[0].axhline(1,color=REFERENCE_COLOR,lw=.8)
        axes.flat[0].set(xlabel='Year',ylabel='Demand relative to 2025\n(dimensionless multiplier)',title='Compounded hourly demand multiplier')
        axes.flat[1].set(xlabel='Year',ylabel='Annual electricity demand (TWh/year)',title='Annual demand')
        for ax in axes.flat:
            scale_axes([ax])
        _emit(fig,'figure_5_6_demand_and_multiplier_reference_year'+('' if suffix=='main' else '_intermediate'),save,
              'Electricity demand development — '+suffix+' growth assumptions')


def plot_matched_effects(table, *, models,paths,reference_year,coal_exit,save,style):
    """Expansion minus unchanged capacity, matched on model/year/demand/reference/dispatch."""
    table = table.loc[table.reference_year.eq(reference_year) & table.model.isin(models) & table.scenario.isin(paths)]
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
                ax.axhline(0,color=REFERENCE_COLOR,lw=.9);ax.axvline(coal_exit, color=COAL_EXIT_COLOR,lw=1)
                ax.set(title=title,xlabel='Year',ylabel=textwrap.fill(unit,35))
                demands = [p[0] for p in pair if p[1] == metric]
                scale_axes([ax], kind='symmetric',
                           values=[scale * table.loc[table.demand_assumption.isin(demands), metric], [0]])
            _emit(fig,'figure_5_9_matched_capacity_effects_'+_slug(model)+('_spread_frequency' if pair_index else ''),save,
                  f'Matched offshore-capacity effects — {model}',note=f'Expansion minus unchanged capacity; {reference_year} reference. Pink vertical line marks the 2030 coal phase-out.')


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
                ax.set(title=title,xlabel='Year',ylabel=unit);ax.axvline(coal_exit, color=COAL_EXIT_COLOR,lw=1)
                scale_axes([ax], kind='percent' if j == 0 else 'nonnegative')
            _emit(fig,'generation_balance_and_curtailment_diagnostics_'+demand+('_energy' if j else '_hours'),save,
                  f'Domestic generation balance — {100*growth_rates[demand]:g}% annual demand growth',
                  note='Simulated domestic accounting; curtailment is not observed market curtailment.')


def plot_reference_sensitivity(table,baseline, *,growths,growth_rates,with_baseline,save,style):
    """Two reference profiles per panel rather than eight overlapping trajectories."""
    for demand in growths:
        fig,axes=_panels(2)
        for ref in (2025, 2024):
            color = REFERENCE_YEAR_COLORS[ref]
            g=table.loc[table.reference_year.eq(ref)&table.model.eq('XGBoost')&table.scenario.eq('rvo_dated_roadmap')&table.demand_assumption.eq(demand)&table.year.gt(2025)].sort_values('year');g=with_baseline(g,baseline,ref)
            for ax,metric,title in zip(axes.flat,['mean_relative','iqr_relative'],['Annual mean relative price','Annual IQR of hourly relative prices']):
                ax.plot(g.year,g[metric],color=color,marker='o' if ref==2025 else 's',ms=4,label=f'{ref} reference'+(' (primary)' if ref==2025 else ' (sensitivity)'))
                ax.set(xlabel='Year',ylabel='Relative-price units',title=title)
        scale_axes([axes.flat[0]])
        scale_axes([axes.flat[1]], kind='nonnegative')
        _emit(fig,'reference_year_price_distribution_sensitivity_'+demand,save,
              f'Reference-profile sensitivity — XGBoost, RVO | {100*growth_rates[demand]:g}% growth')


def plot_solar_context(table, *,growths,growth_rates,save,style):
    """Available solar is fixed power; demand coverage and dispatched solar are distinct."""
    fig,axes=_panels(2)
    for demand in growths:
        g=table.loc[table.demand_assumption.eq(demand)].sort_values('year')
        _line(axes.flat[0], g.year, 100*g.mean_solar_fraction_pre_dispatch, demand, style, marker=True,
              label=f'{100*growth_rates[demand]:g}% demand growth')
        _line(axes.flat[1], g.year, g.solar_dispatched_mean_mw/1000, demand, style, marker=True, label='_nolegend_')
    base=table.loc[table.demand_assumption.eq(growths[0])].sort_values('year')
    axes.flat[1].plot(base.year,base.solar_available_mean_mw/1000,color=REFERENCE_COLOR,label='Available solar (all growth rates)')
    axes.flat[0].set(title='Available solar relative to demand',xlabel='Year',ylabel='Mean hourly solar coverage (%)')
    axes.flat[1].set(title='Solar after simulated curtailment',xlabel='Year',ylabel='Mean solar power (GW)')
    scale_axes([axes.flat[0]], kind='percent')
    scale_axes([axes.flat[1]], kind='nonnegative')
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
    if np.isfinite(bound):axes.flat[0].axhline(bound/1000,color=REFERENCE_COLOR,lw=1.5,label=f'Installed gas capacity ({reference_year})')
    axes.flat[0].set(title='Maximum arithmetic residual gas requirement',xlabel='Year',ylabel='Residual gas requirement (GW)')
    axes.flat[1].set(title='Hours above installed gas capacity',xlabel='Year',ylabel='Gas-capacity exceedance (hours/year)')
    for ax in axes.flat:
        scale_axes([ax], kind='nonnegative')
    _emit(fig,'gas_requirement_capacity_diagnostic',save,'Gas adequacy — 4.3% annual demand growth',
          note='Arithmetic residual requirements are not necessarily feasible generation; gas capacity does not constrain dispatch.')


def plot_supplement_paths(table,metric, *,growths,growth_rates,paths,save,style,name,title,unit,scale=1,kind='nonnegative'):
    """Separate the principal matched comparison from four-pathway sensitivity panels."""
    for primary in [True,False]:
        fig,axes=plt.subplots(2,2,figsize=(7.2,5.2),sharex=True,sharey=True,layout='constrained')
        selected=['rvo_dated_roadmap','fixed_reference_capacity'] if primary else list(paths)
        for ax,demand in zip(axes.flat,growths):
            for path in selected:
                g=table.loc[table.demand_assumption.eq(demand)&table.scenario.eq(path)].sort_values('year')
                _line(ax,g.year,scale*g[metric],path,style,marker=True)
            ax.set(title=f'{100*growth_rates[demand]:g}% annual demand growth')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        scale_axes(axes, kind=kind)
        fig.supylabel(unit)
        _emit(fig,name+('' if primary else '_capacity_sensitivity'),save,title+(' — RVO versus unchanged capacity' if primary else ' — capacity-path sensitivity'))


def plot_event_frequency_capacity_effect(contrasts, *, thresholds, save):
    """Plot the saved 2033 RVO-minus-fixed frequency contrasts for the 2025 reference."""
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, sharey=True, layout='constrained')
    fig.supylabel('RVO − fixed capacity (pp)')
    for ax, (event, threshold) in zip(axes, thresholds.items()):
        selected = contrasts.loc[contrasts.reference_year.eq(2025) & contrasts.event.eq(event)]
        for model, (color, marker) in EVENT_MODEL_STYLES.items():
            series = selected.loc[selected.model.eq(model)].sort_values('annual_demand_growth')
            ax.plot(100 * series.annual_demand_growth, series.event_rate_effect_pp,
                    color=color, marker=marker, ms=4, label=model)
        ax.axhline(0, color=REFERENCE_COLOR, lw=.8)
        ax.set_title(f'Relative price < {threshold:g}')
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Annual demand growth (%)')
    scale_axes(axes, kind='symmetric')
    _emit(fig, '2033_event_frequency_capacity_effect', save, '2033 offshore-capacity contrast, 2025 reference')


def plot_supplement_quantile_scores(quantile_scores, *, save, style):
    """Plot aggregate historical quantile diagnostics from the saved score table."""
    primary_quantile='XGBoost quantiles (rearranged)'
    training_quantile='Unconditional training quantile'
    qhold=quantile_scores.loc[quantile_scores.split.eq('test_2025')]
    fig,axes=plt.subplots(2,1,figsize=(7.2,6.8),layout='constrained')
    for model,label,color in [(primary_quantile,'Sorted XGBoost quantiles',style['model_colors']['XGBoost']),(training_quantile,'Training-sample quantiles','#24816A')]:
        g=qhold.loc[qhold.model.eq(model)].sort_values('quantile')
        axes[0].plot(g['quantile'],g.pinball_loss,color=color,marker='o',ms=4,label=label)
        axes[1].plot(g['quantile'],g.empirical_share_below_or_equal,color=color,marker='o',ms=4,label=label)
    axes[0].set(title='Quantile prediction loss',xlabel='Target quantile',ylabel='Mean pinball loss (relative-price units)')
    axes[1].plot([0,1],[0,1],color=REFERENCE_COLOR,label='Ideal calibration')
    axes[1].set(title='Quantile calibration',xlabel='Target quantile',ylabel='Observed share below estimate (%)',xlim=(0,1),ylim=(0,1))
    scale_axes([axes[0]], kind='nonnegative')
    scale_axes([axes[1]], kind='probability')
    _emit(fig,'historical_quantile_scores_and_calibration',save,'Historical conditional quantile performance — 2025')
    # Preserve both point-model references, separately from the quantile calibration plot.
    fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained')
    for model,label,color in [(primary_quantile,'Sorted XGBoost quantiles',style['model_colors']['XGBoost']),('XGBoost mean (point reference)','XGBoost mean prediction',style['conditional_mean_color']),('Random Forest mean (point reference)','Random Forest mean prediction',style['scenario_colors']['rvo_dated_roadmap'])]:
        g=qhold.loc[qhold.model.eq(model)].sort_values('quantile')
        ax.plot(g['quantile'],g.pinball_loss,color=color,marker='o',ms=4,label=label)
    ax.set(xlabel='Target quantile',ylabel='Mean pinball loss (relative-price units)')
    scale_axes([ax], kind='nonnegative')
    _emit(fig,'historical_pinball_point_references',save,'Quantile loss and point-prediction references — 2025')
    # Aligned differences communicate near-identical raw/rearranged curves without offsets.
    raw=qhold.loc[qhold.model.eq('XGBoost quantiles (raw)')].set_index('quantile')
    sorted_q=qhold.loc[qhold.model.eq(primary_quantile)].set_index('quantile')
    assert raw.index.equals(sorted_q.index)
    fig,axes=plt.subplots(2,1,figsize=(7.2,6.8),layout='constrained')
    axes[0].plot(raw.index,raw.pinball_loss-sorted_q.pinball_loss,'o-',color=style['model_colors']['XGBoost'])
    axes[1].plot(raw.index,100*(raw.empirical_share_below_or_equal-sorted_q.empirical_share_below_or_equal),'o-',color=style['model_colors']['XGBoost'])
    axes[0].set(title='Raw minus rearranged quantile loss',xlabel='Target quantile',ylabel='Pinball loss difference (relative-price units)')
    axes[1].set(title='Raw minus rearranged calibration',xlabel='Target quantile',ylabel='Observed-share difference (percentage points)')
    for ax in axes:
        ax.axhline(0, color=REFERENCE_COLOR, lw=1)
        scale_axes([ax], kind='symmetric')
    _emit(fig,'historical_quantile_rearrangement_differences',save,'Effect of within-hour quantile rearrangement — 2025',note='Positive loss differences favour rearrangement; zero means identical values.',legend=False)


def plot_supplement_historical_frequencies(probability_scores, *, thresholds, save, style):
    """Plot aggregate historical event frequencies, with observed prevalence."""
    frequency_labels={'XGBoost classifier':'XGBoost classifier','Logistic regression':'Logistic regression','Training event rate':'Training event rate','XGBoost mean (hard event)':'XGBoost point predictions','Random Forest mean (hard event)':'Random Forest point predictions','XGBoost median (hard event)':'XGBoost conditional median'}
    for split,period in [('validation_2024','2024 validation'),('test_2025','2025 holdout')]:
        for event,threshold in thresholds.items():
            g=probability_scores.loc[probability_scores.split.eq(split)&probability_scores.event.eq(event)].copy()
            if g.empty:continue
            g['display_label']=g.model.map(frequency_labels).fillna(g.model)
            fig,ax=plt.subplots(figsize=(7.2,5.6),layout='constrained')
            colors=[style['model_colors']['Random Forest'] if 'Random Forest' in name else style['model_colors']['XGBoost'] if 'XGBoost' in name else '#888888' for name in g.model]
            bars=ax.barh(g.display_label,100*g.estimated_event_rate,color=colors)
            for bar,name in zip(bars,g.model):
                if 'hard event' in name:bar.set_hatch('//');bar.set_edgecolor('white')
            observed=100*g.observed_event_rate.iloc[0]
            ax.axvline(observed,color=REFERENCE_COLOR,lw=1.5,label=f'Observed frequency: {observed:.1f}%')
            ax.bar_label(bars,fmt='%.1f%%',padding=4,fontsize=10)
            ax.set(xlabel='Frequency of low relative-price hours (%)')
            extent = min(100, 1.15 * max(observed, 100 * g.estimated_event_rate.max()))
            scale_axes([ax], axis='x', kind='percent', values=[[0, extent]])
            ax.invert_yaxis()
            _emit(fig,f'historical_event_frequency_comparison_{split}_{event}',save,f'Low-price frequencies — {period} | relative price < {threshold:g}',note='Classifier bars average probabilities. Point-model bars count hours below the threshold.')


def plot_supplement_scenarios(events, widths, points, contrasts, *,
                              thresholds, growths, growth_rates, paths, save, style):
    """Render the supplementary forward scenario comparisons from annual tables."""
    focus = events.loc[events.reference_year.eq(2025) & events.fit_end_year.eq(2025) & events.year.gt(2025)]
    for event, threshold in thresholds.items():
        event_cases = focus.loc[focus.event.eq(event)]
        if event_cases.empty:
            continue
        plot_supplement_paths(event_cases.loc[event_cases.model.eq('XGBoost classifier')], 'estimated_event_rate',
            growths=growths, growth_rates=growth_rates, paths=paths, save=save, style=style,
            name=f'scenario_event_frequency_{event}', title=f'Expected frequency of relative prices below {threshold:g}',
            unit='Expected low-price frequency (%)', scale=100, kind='percent')
    if not focus.empty:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True, sharey='row', layout='constrained')
        for row, (event, threshold) in zip(axes, thresholds.items()):
            for ax, demand in zip(row, ('historical', 'high')):
                case = focus.loc[focus.demand_assumption.eq(demand) & focus.event.eq(event)
                                 & focus.scenario.eq('rvo_dated_roadmap')]
                for name, (color, marker) in EVENT_MODEL_STYLES.items():
                    series = case.loc[case.model.eq(name)].sort_values('year')
                    ax.plot(series.year, 100 * series.estimated_event_rate, color=color,
                            marker=marker, ms=3, label=name)
                ax.set_title(f'{100 * growth_rates[demand]:g}% demand growth | r < {threshold:g}')
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            scale_axes(row, kind='percent')
        fig.supylabel('Share of hours (%)')
        _emit(fig, 'rvo_probability_vs_point_threshold_frequency', save, 'RVO roadmap — low-price frequency')

    forward = widths.loc[widths.reference_year.eq(2025) & widths.fit_end_year.eq(2025) & widths.year.gt(2025)]
    if not forward.empty:
        plot_supplement_paths(forward, 'mean_conditional_iqr', growths=growths, growth_rates=growth_rates,
            paths=paths, save=save, style=style, name='scenario_conditional_iqr',
            title='Average hourly conditional IQR', unit='Conditional IQR (relative-price units)')
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, sharey=True, layout='constrained')
        for ax, demand in zip(axes, ('historical', 'high')):
            series = forward.loc[forward.scenario.eq('rvo_dated_roadmap') &
                                 forward.demand_assumption.eq(demand)].sort_values('year')
            point = points.loc[points.reference_year.eq(2025) & points.fit_end_year.eq(2025)
                               & points.scenario.eq('rvo_dated_roadmap') & points.demand_assumption.eq(demand)
                               & points.model.eq('XGBoost mean')].sort_values('year')
            color = style['model_colors']['XGBoost']
            ax.fill_between(series.year, series.mean_conditional_q10, series.mean_conditional_q90,
                            color=color, alpha=.18, label='Mean conditional q10–q90')
            ax.plot(series.year, series.mean_conditional_q50, color=color, marker='o', label='Mean conditional median')
            ax.plot(point.year, point.mean_relative, color=style['conditional_mean_color'], marker='s',
                    label='Annual mean of point predictions')
            ax.set_title(f'{100 * growth_rates[demand]:g}% annual demand growth')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        scale_axes(axes)
        fig.supylabel('Relative-price units')
        _emit(fig, 'rvo_annual_average_conditional_quantiles', save,
              'RVO roadmap — annual averages of hourly conditional quantiles')
    if not contrasts.empty:
        plot_event_frequency_capacity_effect(contrasts, thresholds=thresholds, save=save)


def plot_diurnal_profiles(table, observed, *, models, reference_year, timezone, save, style):
    """Contrast the observed and forward seasonal means by Dutch local hour."""
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, sharey=True, layout='constrained')
    local = observed.index.tz_convert(timezone)
    observed = observed.loc[local.year == reference_year].dropna()
    local = observed.index.tz_convert(timezone)
    focus = table.loc[table.reference_year.eq(reference_year) & table.year.eq(2033)
                      & table.scenario.eq('rvo_dated_roadmap') & table.demand_assumption.eq('moderate')]
    for ax, (season, months) in zip(axes, [('winter', (12, 1, 2)), ('summer', (6, 7, 8))]):
        for name in models:
            case = focus.loc[focus.season.eq(season) & focus.model.eq(name)].sort_values('hour_local')
            _line(ax, case.hour_local, case.mean_relative, name, style, marker=True, label=f'{name} (2033)')
        actual = observed.loc[local.month.isin(months)]
        mean = actual.groupby(actual.index.tz_convert(timezone).hour).mean()
        ax.plot(mean.index, mean.values, color=OBSERVED_COLOR, label=f'Observed {reference_year}')
        ax.set(title=season.capitalize(), xticks=range(0, 24, 3))
    scale_axes(axes)
    axes[-1].set_xlabel('Dutch local hour')
    fig.supylabel('Seasonal mean relative price (dimensionless)')
    _emit(fig, 'figure_5_12_descriptive_diurnal_price_profiles', save,
          'Seasonal mean daily profiles — RVO 2033, 3% annual demand growth')


def prepare_publication_figure(fig, *, style, display_label=None):
    """Apply the shared line, label and legend rules before display and export."""
    from matplotlib import dates as mdates
    normalise_line_colours(fig)
    _solid_strokes(fig)
    primary_axes=[ax for ax in fig.axes if not hasattr(ax,'_colorbar') or ax._colorbar is None]
    if not getattr(fig,'_publication_ready',False) and len(primary_axes)<=4:
        rows=max((ax.get_subplotspec().get_gridspec().nrows for ax in primary_axes if ax.get_subplotspec() is not None),default=1)
        fig.set_size_inches(7.2,max(3.8,3.5*rows+.5))
        # Older notebook line figures leave their range to Matplotlib.
        # Keep explicit limits, locators, non-linear scales and special artists.
        for ax in primary_axes:
            if (ax.get_autoscaley_on() and ax.get_yscale() == 'linear'
                    and not ax.yaxis_inverted() and isinstance(ax.yaxis.get_major_locator(), AutoLocator)
                    and ax.lines and not (ax.images or ax.patches or ax.collections or ax.texts)):
                scale_axes(ax.get_shared_y_axes().get_siblings(ax))
    for ax in fig.axes:
        ax.title.set_fontsize(style['font_size']);ax.xaxis.label.set_fontsize(style['font_size']);ax.yaxis.label.set_fontsize(style['font_size'])
        for line in [*ax.get_xgridlines(), *ax.get_ygridlines()]:
            line.set_color(GRID_COLOR)
        for text in [*ax.get_xticklabels(),*ax.get_yticklabels(),*ax.texts]:
            if text.get_fontsize()<10:text.set_fontsize(10)
        if isinstance(ax.xaxis.get_major_locator(),mdates.DateLocator):
            locator=mdates.AutoDateLocator(minticks=4,maxticks=6,tz=ax.xaxis.get_units())
            ax.xaxis.set_major_locator(locator);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator,tz=ax.xaxis.get_units()))
    if fig._suptitle:fig._suptitle.set_fontsize(12)
    if display_label is not None:
        format_plot_labels(fig, display_label=display_label)
    _place_legends(fig)


def legend_overlaps_plot(fig, legend, renderer):
    """Check a rendered legend against the plotted marks in every visible panel."""
    bounds = legend.get_window_extent(renderer).padded(renderer.points_to_pixels(4))
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        area = Bbox.intersection(bounds, ax.bbox)
        if area is None:
            continue
        if ax.images:
            return True
        for line in ax.lines:
            if not line.get_visible():
                continue
            path = line.get_transform().transform_path(line.get_path())
            if line.get_linestyle() != 'None' and path.intersects_bbox(area, filled=False):
                return True
            if line.get_marker() not in ('None', 'none', '', ' ', None):
                if area.count_contains(path.vertices):
                    return True
        for patch in ax.patches:
            if patch.get_visible():
                path = patch.get_transform().transform_path(patch.get_path())
                if path.intersects_bbox(area, filled=patch.get_facecolor()[-1] > 0):
                    return True
        for collection in ax.collections:
            if not collection.get_visible():
                continue
            if isinstance(collection, PathCollection):
                offsets = collection.get_offset_transform().transform(collection.get_offsets())
                if area.count_contains(offsets):
                    return True
            elif isinstance(collection, (LineCollection, PolyCollection)):
                transform = collection.get_transform()
                if any(transform.transform_path(path).intersects_bbox(area, filled=isinstance(collection, PolyCollection))
                       for path in collection.get_paths()):
                    return True
        if any(text.get_visible() and bounds.overlaps(text.get_window_extent(renderer)) for text in ax.texts):
            return True
    return False


def _place_legends(fig):
    """Keep clear legends in their panels and give crowded panels extra space."""
    local = [(ax, ax.get_legend()) for ax in fig.axes if ax.get_legend() is not None]
    for legend in _legends(fig):
        for label in legend.get_texts():
            label.set_fontsize(10)
    if not local:
        return

    fig.set_layout_engine('constrained')
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    crowded = []
    for ax, legend in local:
        if not legend_overlaps_plot(fig, legend, renderer):
            continue
        for corner in ('upper right', 'upper left', 'lower right', 'lower left'):
            legend.set_loc(corner)
            if not legend_overlaps_plot(fig, legend, renderer):
                break
        else:
            crowded.append((ax, legend))
    if not crowded:
        return

    width, height = fig.get_size_inches()
    if len(local) == 1 and not fig.legends:
        ax, legend = crowded[0]
        handles, labels = ax.get_legend_handles_labels()
        title = legend.get_title().get_text()
        labels = [label.get_text() for label in legend.get_texts()]
        legend.remove()
        for columns in range(min(3, len(labels)), 0, -1):
            footer = fig.legend(handles, labels, loc='outside lower center', ncols=columns,
                                title=title, frameon=False, fontsize=10)
            bounds = footer.get_window_extent()
            if bounds.width < (width - .2) * fig.dpi or columns == 1:
                break
            footer.remove()
        fig.set_size_inches(max(width, bounds.width / fig.dpi + .2),
                            height + bounds.height / fig.dpi + .12)
        return

    while crowded:
        extra_width = {}
        for ax, legend in crowded:
            handles, _ = ax.get_legend_handles_labels()
            labels = [label.get_text() for label in legend.get_texts()]
            side = ax.legend(handles, labels, loc='center left', bbox_to_anchor=(1.03, .5),
                             title=legend.get_title().get_text(), frameon=False, fontsize=10)
            col = ax.get_subplotspec().colspan.stop
            extra_width[col] = max(extra_width.get(col, 0), side.get_window_extent().width / fig.dpi)
        fig.set_size_inches(fig.get_figwidth() + sum(extra_width.values()), height)
        fig.draw_without_rendering()
        local = [item for item in local if item not in crowded]
        crowded = [(ax, legend) for ax, legend in local if legend_overlaps_plot(fig, legend, renderer)]


def _legends(fig):
    return [*fig.legends, *(ax.get_legend() for ax in fig.axes if ax.get_legend())]


def _plotted_artists(fig):
    for ax in fig.axes:
        yield from (artist for artist in (*ax.lines, *ax.collections, *ax.patches) if artist.get_visible())
    for legend in _legends(fig):
        yield from (artist for artist in legend.legend_handles if artist is not None and artist.get_visible())


def _solid_strokes(fig):
    """Apply solid strokes to plotted lines, error bars and outlined patches."""
    for artist in _plotted_artists(fig):
        if isinstance(artist, Line2D):
            if artist.is_dashed():
                artist.set_linestyle('-')
        elif isinstance(artist, (LineCollection, Patch)):
            artist.set_linestyle('-')


def _line_colours(fig):
    """Yield visible stroke colours and setters for data and legend artists."""
    for artist in _plotted_artists(fig):
        if isinstance(artist, Line2D):
            if artist.get_linestyle() not in ('None', 'none', '', ' '):
                yield artist.get_color(), artist.set_color
            if artist.get_marker() not in ('None', 'none', '', ' ', None):
                yield artist.get_markeredgecolor(), artist.set_markeredgecolor
                yield artist.get_markerfacecolor(), artist.set_markerfacecolor
        elif isinstance(artist, LineCollection):
            colours = artist.get_colors()
            if len(colours):
                yield colours, artist.set_color
        elif isinstance(artist, Patch) and artist.get_linewidth():
            yield artist.get_edgecolor(), artist.set_edgecolor


def _black_mask(colour):
    rgba = np.asarray(colour) if isinstance(colour, np.ndarray) else np.array(to_rgba(colour))
    return (rgba[..., :3].max(axis=-1) <= .015) & (rgba[..., 3] > 0)


def normalise_line_colours(fig):
    """Use the reference colour for inherited black strokes and validate data and legend artists."""
    for colour, setter in _line_colours(fig):
        mask = _black_mask(colour)
        if np.any(mask):
            if isinstance(colour, np.ndarray):
                rgba = colour.copy()
                rgba[mask, :3] = to_rgba(REFERENCE_COLOR)[:3]
                setter(rgba)
            else:
                setter(to_rgba(REFERENCE_COLOR, to_rgba(colour)[3]))
    validate_line_colours(fig)


def validate_line_colours(fig):
    """Check plotted lines and their legend handles, excluding spines, ticks and text."""
    if any(np.any(_black_mask(colour)) for colour, _ in _line_colours(fig)):
        raise ValueError('Black plotted or legend stroke found.')


def figure_diagnostics(fig):
    """Render one preview and report collisions, clipped labels and overlapping trajectories."""
    dpi = fig.dpi
    try:
        fig.set_dpi(min(85, dpi))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        categories = [(obj.get_text(), obj) for obj in fig.texts]
        for ax in fig.axes:
            if not ax.get_visible():
                continue
            categories.extend((t.get_text(), t) for t in (ax.title, *ax.texts))
            if ax.axison:
                for axis in (ax.xaxis, ax.yaxis):
                    if not axis.get_visible():
                        continue
                    categories.append((axis.label.get_text(), axis.label))
                    lo, hi = sorted(axis.get_view_interval())
                    eps = 1e-8 * abs(hi - lo)
                    for loc, tick in zip(axis.get_majorticklocs(), axis.get_major_ticks()):
                        if lo - eps <= loc <= hi + eps:
                            categories.extend((label.get_text(), label) for label in (tick.label1, tick.label2))
        categories += [('legend', legend) for legend in _legends(fig)]
        boxes = [(name, obj.get_window_extent(renderer)) for name, obj in categories
                 if name.strip() and obj.get_visible()]
        width, height = fig.bbox.size
        layout = []
        for name, box in boxes:
            if box.x0 < -2 or box.y0 < -2 or box.x1 > width + 2 or box.y1 > height + 2:
                layout.append(f'Outside canvas: {name}')
        for (name_a, a), (name_b, b) in combinations(boxes, 2):
            overlap_width = min(a.x1, b.x1) - max(a.x0, b.x0)
            overlap_height = min(a.y1, b.y1) - max(a.y0, b.y0)
            if overlap_width > 2 and overlap_height > 2:
                layout.append(f'Text overlap: {name_a} / {name_b}')
        overlaps = [{'panel': ax.get_title() or f'Panel {i}', 'pairs': list(trajectory_overlaps(ax))}
                    for i, ax in enumerate(fig.axes, 1)]
        return {'layout': list(dict.fromkeys(layout)),
                'trajectory_overlaps': [detail for detail in overlaps if detail['pairs']]}
    finally:
        fig.set_dpi(dpi)
