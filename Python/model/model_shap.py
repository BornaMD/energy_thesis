"""Interventional TreeSHAP for the fitted historical relative-price models."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from model_plotting import OBSERVED_COLOR, REFERENCE_COLOR


FOCUS_FEATURES = {
    'offshore_wind_fraction': 'Offshore wind',
    'onshore_wind_fraction': 'Onshore wind',
    'solar_fraction': 'Solar generation',
    'demand_gw': 'Electricity demand',
}
PRICE_CATEGORIES = ('negative', 'low', 'typical', 'high')
OUTPUT_UNIT = 'Relative-price units'


def _summarize(values):
    """Summarise the signed and absolute SHAP contributions for each feature column."""
    return pd.DataFrame({
        'mean_absolute_shap': values.abs().mean(),
        'mean_signed_shap': values.mean(),
        'signed_shap_std': values.std(),
        'signed_shap_median': values.median(),
        'signed_shap_min': values.min(),
        'signed_shap_max': values.max(),
        'n_hours': len(values),
    }).rename_axis('feature').reset_index()


def _draw_model_plots(name, explanation, sample_rows, importance, examples, prices,
                      labels, *, color, seed, save):
    """Save global and local explanation plots for one fitted model.

    Use `sample_rows` to draw global plots from `explanation` and `importance`
    to order the feature bars. Use the timestamps in `examples` and the observed
    `prices` for the waterfall plots. `name`, `labels` and `color` control
    display. `seed` makes the beeswarm layout repeatable. `save` exports figures.
    """
    slug = name.lower().replace(' ', '_')
    ordered = importance.sort_values('rank', ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5.3), layout='constrained')
    ax.barh(ordered.feature.map(labels), ordered.mean_absolute_shap, color=color)
    ax.set(title=f'{name} — global SHAP feature importance',
           xlabel=f'Mean absolute SHAP value ({OUTPUT_UNIT.lower()})')
    save(fig, f'shap_{slug}_global_importance')

    fig, ax = plt.subplots(figsize=(8, 5.5), layout='constrained')
    # SHAP 0.51's beeswarm uses NumPy's global RNG for dot order and jitter.
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        shap.plots.beeswarm(explanation[sample_rows], max_display=len(labels),
                            plot_size=None, ax=ax, show=False)
    finally:
        np.random.set_state(state)
    for line in ax.lines:
        line.set_color(REFERENCE_COLOR if line.get_transform() is ax.get_xaxis_transform() else '#D6E4F4')
    ax.set(title=f'{name} — SHAP beeswarm', xlabel=f'SHAP value ({OUTPUT_UNIT.lower()})')
    save(fig, f'shap_{slug}_beeswarm')

    offshore = 'offshore_wind_fraction'
    scatter_pairs = [(feature, None) for feature in FOCUS_FEATURES]
    scatter_pairs.extend([(offshore, 'demand_gw'), (offshore, 'solar_fraction')])
    for feature, hue in scatter_pairs:
        fig, ax = plt.subplots(figsize=(7.2, 4), layout='constrained')
        shown = explanation[sample_rows, labels[feature]]
        if hue is None:
            ax.scatter(shown.data, shown.values, color=color, s=12, alpha=.72)
            title = f'{name} — {FOCUS_FEATURES[feature]} dependence'
            suffix = f'dependence_{feature}'
        else:
            points = ax.scatter(shown.data, shown.values, c=explanation[sample_rows, labels[hue]].data,
                                cmap='viridis', s=15, alpha=.82)
            fig.colorbar(points, ax=ax, label=labels[hue])
            title = f'{name} — offshore wind dependence coloured by {FOCUS_FEATURES[hue].lower()}'
            suffix = f'dependence_{feature}_by_{hue}'
        ax.axhline(0, color=REFERENCE_COLOR, lw=.8)
        ax.set(title=title, xlabel=labels[feature], ylabel=f'SHAP value ({OUTPUT_UNIT.lower()})')
        save(fig, f'shap_{slug}_{suffix}')

    for category, stamp in examples.items():
        fig = plt.figure(layout='constrained')
        with plt.ioff():
            ax = shap.plots.waterfall(explanation[prices.index.get_loc(stamp)],
                                      max_display=10, show=False)
        waterfall = fig.axes[0]
        for line in waterfall.lines:
            transform = line.get_transform()
            if transform is waterfall.get_xaxis_transform():
                color = REFERENCE_COLOR if line.get_ydata()[-1] == 1 else OBSERVED_COLOR
            elif transform is waterfall.get_yaxis_transform():
                color = '#D6E4F4'
            else:
                color = '#CCA2C2'
            line.set_color(color)
        # Dark labels remain legible if the final layout narrows an arrow.
        for label in waterfall.texts:
            label.set_color('#141414')
        fig._publication_ready = True
        fig.suptitle(f'{name} — {category} observed price\n'
                     f'{stamp:%Y-%m-%d %H:%M} UTC, {prices.at[stamp]:.2f} EUR/MWh')
        ax.set_xlabel(f'Model output ({OUTPUT_UNIT.lower()})')
        save(fig, f'shap_{slug}_waterfall_{category}')


def run_historical_shap(models, X_train, X_test, observed_prices, relative_actual, *,
                        feature_labels, sample_size, background_size, seed,
                        table, hourly, save_figure, model_colors):
    """Explain fitted tree models on a shared historical holdout.

    `X_train` supplies the background and `X_test` supplies the later hours to
    explain. Both must list features in the same order as the fitted `models`.
    `observed_prices` assigns price groups in EUR/MWh and `relative_actual`
    supplies the observed relative-price target for the explanation table.

    `sample_size` and `background_size` set the requested numbers of test
    and training rows. `seed` makes both draws repeatable. `feature_labels`
    and `model_colors` control display. The `table`, `hourly` and
    `save_figure` callbacks handle the different outputs.

    Check that each baseline and its feature contributions recover the fitted
    prediction. Return the sampling details and numerical check results.
    """
    if min(sample_size, background_size, len(X_train), len(X_test)) < 1:
        raise ValueError('SHAP requires positive sample sizes and nonempty training and test sets.')
    if X_train.index.max() >= X_test.index.min() or not X_test.index.is_unique:
        raise ValueError('SHAP requires a chronological holdout with unique timestamps.')
    if not X_train.columns.equals(X_test.columns):
        raise ValueError('SHAP requires identical training and test feature order.')

    background = X_train.sample(n=min(background_size, len(X_train)), random_state=seed).sort_index()
    sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=seed).sort_index()
    prices = observed_prices.loc[X_test.index]
    low, high = prices.loc[prices.ge(0)].quantile([.25, .75])
    categories = pd.Series(np.select(
        [prices.lt(0), prices.le(low), prices.gt(high)],
        ['negative', 'low', 'high'], default='typical'), index=prices.index)
    examples = {}
    for category in PRICE_CATEGORIES:
        group = prices.loc[categories.eq(category)].sort_index()
        if not group.empty:
            examples[category] = group.sub(group.median()).abs().idxmin()
    explain = X_test.loc[sample.index.union(pd.DatetimeIndex(examples.values(), tz=X_test.index.tz))].sort_index()
    sample_rows = explain.index.get_indexer(sample.index)
    prices = prices.loc[explain.index]
    observations = pd.DataFrame({
        'observed_price_eur_mwh': prices,
        'relative_actual': relative_actual.loc[explain.index],
        'price_category': categories.loc[explain.index],
        'in_global_sample': explain.index.isin(sample.index),
        'waterfall_example': explain.index.isin(examples.values()),
    }).rename_axis('timestamp_utc')

    # An explicit masker keeps all configured background rows even above SHAP's default of 100.
    masker = shap.maskers.Independent(background, max_samples=len(background))
    results = {}
    checks, importance, by_category, local_parts = [], [], [], []
    atol, rtol = 1e-5, 1e-6
    for name, model in models.items():
        if list(model.feature_names_in_) != list(explain.columns):
            raise ValueError(f'SHAP feature order differs from the fitted {name} model.')
        explainer = shap.TreeExplainer(model, masker, feature_perturbation='interventional',
                                       model_output='raw')
        # Verify against the estimator's public predict method with a shared tolerance.
        explanation = explainer(explain, check_additivity=False)
        prediction = model.predict(explain)
        background_mean = model.predict(background).astype(float).mean()
        reconstructed = explanation.base_values + explanation.values.sum(axis=1)
        np.testing.assert_allclose(explanation.base_values, background_mean, atol=atol,
                                   rtol=rtol, equal_nan=False, err_msg=f'{name} SHAP baseline')
        np.testing.assert_allclose(reconstructed, prediction, atol=atol, rtol=rtol,
                                   equal_nan=False, err_msg=f'{name} SHAP prediction reconstruction')
        error = np.abs(reconstructed - prediction)
        checks.append({'model': name, 'baseline_relative_price': float(explanation.base_values[0]),
                       'mean_background_prediction': float(background_mean),
                       'n_explained': len(explain), 'max_absolute_error': float(error.max()),
                       'mean_absolute_error': float(error.mean()), 'atol': atol, 'rtol': rtol})

        values = pd.DataFrame(explanation.values, index=explain.index, columns=explain.columns)
        sample_values = values.loc[sample.index]
        summary = _summarize(sample_values).sort_values(
            ['mean_absolute_shap', 'feature'], ascending=[False, True])
        summary['rank'] = np.arange(1, len(summary) + 1)
        total = summary.mean_absolute_shap.sum()
        summary['relative_importance_share'] = summary.mean_absolute_shap / total if total else 0.
        importance.append(summary.assign(model=name))
        for category in PRICE_CATEGORIES:
            category_values = sample_values.loc[categories.loc[sample.index].eq(category)]
            by_category.append(_summarize(category_values).assign(model=name, price_category=category))
        local = observations.assign(model=name, baseline_relative_price=explanation.base_values,
                                    predicted_relative_price=prediction, reconstructed_relative_price=reconstructed,
                                    absolute_reconstruction_error=error)
        local_parts.append(local.loc[local.waterfall_example].join(values.add_prefix('shap_')))
        hourly(local.join(values.add_prefix('shap_')), f'shap_values_{name.lower().replace(" ", "_")}')
        # Human-readable labels are for rendering. Exports retain the fitted feature names.
        explanation.feature_names = [feature_labels[c] for c in explain.columns]
        results[name] = (explanation, summary)

    importance = pd.concat(importance, ignore_index=True)
    compared = importance.pivot(index='feature', columns='model',
                                values=['rank', 'relative_importance_share'])
    compared.columns = [f'{name.lower().replace(" ", "_")}_{metric}' for metric, name in compared.columns]
    table(importance, 'shap_feature_importance')
    table(compared.reset_index(), 'shap_model_rank_comparison', True)
    table(importance.loc[importance.feature.isin(FOCUS_FEATURES)], 'shap_focus_contributions', True)
    table(pd.concat(by_category, ignore_index=True), 'shap_contributions_by_price_category')
    table(pd.concat(local_parts).reset_index(), 'shap_waterfall_observations')
    table(observations.reset_index(), 'shap_explanation_sample')
    table(background.index.to_frame(index=False, name='timestamp_utc'), 'shap_training_background')
    table(pd.DataFrame(checks), 'shap_additivity', True)
    for name, (explained, summary) in results.items():
        _draw_model_plots(name, explained, sample_rows, summary, examples, prices, feature_labels,
                          color=model_colors[name], seed=seed, save=save_figure)

    shares = importance.pivot(index='feature', columns='model', values='relative_importance_share')
    shares = shares.loc[shares.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 5.6), layout='constrained')
    y = np.arange(len(shares))
    for offset, name in zip((-.18, .18), models):
        ax.barh(y + offset, 100 * shares[name], height=.34, label=name, color=model_colors[name])
    ax.set(yticks=y, yticklabels=shares.index.map(feature_labels),
           xlabel='Share of total mean absolute SHAP (%)', title='Comparative SHAP feature importance')
    ax.legend(loc='lower right')
    save_figure(fig, 'shap_comparative_importance')

    return {
        'shap_version': shap.__version__, 'method': 'interventional TreeSHAP',
        'model_output': 'raw normalized relative-price prediction', 'seed': seed,
        'requested_explanation_hours': sample_size, 'requested_background_hours': background_size,
        'global_sample_hours': len(sample), 'background_hours': len(background),
        'eligible_holdout_hours': len(X_test), 'eligible_training_hours': len(X_train),
        'price_category_cutoffs_eur_mwh': {'low_upper': float(low) if pd.notna(low) else None,
                                          'high_lower_exclusive': float(high) if pd.notna(high) else None},
        'global_price_category_counts': {category: int(categories.loc[sample.index].eq(category).sum())
                                         for category in PRICE_CATEGORIES},
        'waterfall_timestamps_utc': {category: stamp.isoformat() for category, stamp in examples.items()},
        'additivity_checks': checks,
    }
