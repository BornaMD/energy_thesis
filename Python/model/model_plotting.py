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
    text = str(value)
    if not text or '$' in text or text.startswith('_'):
        return text
    text = labels.get(text, text)
    if text.startswith('mix_'):
        text = text[4:].removesuffix('_mw').removesuffix('_fraction')
    text = text.replace('_', ' ')
    text = labels.get(text, text)
    return text[0].upper() + text[1:] if text and text[0].isalpha() else text

def format_plot_labels(fig, *, display_label):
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
