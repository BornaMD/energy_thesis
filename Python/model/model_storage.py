"""Output persistence helpers; all persistence policy comes from notebooks.

Mode controls storage only. Projectors retain the primary Standard schema;
supplementary exports pass through unchanged. No outputs are made on import.
"""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import os
import joblib
import pandas as pd

def historical_comparison_export(frame, *, output_storage_mode):
    """Select the historical predictions consumed by the probabilistic notebook."""
    if output_storage_mode == 'full':
        return frame
    columns = ['specification', 'split', 'model', 'relative_actual', 'relative_prediction']
    return frame.loc[frame.specification.eq('estimated_alpha'), columns]

def scenario_comparison_columns(*, generation_columns):
    """Return the primary export fields needed to reconstruct supplementary inputs."""
    return [
        'reference_year', 'year', 'scenario', 'demand_assumption',
        'fit_end_year', 'solar_overlap_alpha', 'demand_mw', 'offshore_capacity_mw',
        'outside_training_range',
        *[f'dispatched__{c.removesuffix("_mw")}_mw' for c in generation_columns],
        'relative_prediction__xgboost', 'relative_prediction__random_forest',
    ]

def scenario_comparison_export(frame, *, output_storage_mode, generation_columns):
    """Keep exact dispatched inputs and point predictions in Standard."""
    if output_storage_mode == 'standard':
        return frame.loc[:, scenario_comparison_columns(generation_columns=generation_columns)]
    return frame

def save_fitted_models(models, directory, prefix, *, save_models):
    if not save_models:
        return
    directory = Path(directory) / 'models'
    directory.mkdir(parents=True, exist_ok=True)
    for key, estimator in models.items():
        parts = key if isinstance(key, tuple) else (key,)
        name = '_'.join(str(p).lower().replace(' ', '_') for p in parts)
        joblib.dump(estimator, directory / f'{prefix}_{name}.joblib', compress=0)

@contextmanager
def hourly_scenario_writer(directory, name, enabled=True, *, output_storage_mode, low_memory_mode, project):
    """Write one annual file in bounded row groups instead of holding a year of scenarios in RAM.

    Yield an append callback. ``project`` selects the primary comparison schema
    or leaves supplementary frames unchanged. ``low_memory_mode`` chooses
    streaming versus buffering; ``output_storage_mode`` controls persistence.
    """
    directory = Path(directory)
    if not enabled or output_storage_mode == 'minimal':
        yield lambda frame: None
        return
    directory.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        pa = pq = None
    destination = directory / (f'{name}.parquet' if pa is not None else f'{name}.csv.gz')
    temp = directory / (destination.name + f'.{os.getpid()}.tmp')
    writer = None
    wrote = False
    parts = []

    def write(frame):
        nonlocal writer, wrote
        if frame is None:
            raise ValueError('Hourly prediction export requires a detailed scenario frame.')
        frame = project(frame).rename_axis('timestamp_utc')
        if pa is not None:
            table = pa.Table.from_pandas(frame, preserve_index=True)
            if writer is None:
                writer = pq.ParquetWriter(temp, table.schema, compression='snappy')
            writer.write_table(table)
        else:
            frame.to_csv(temp, mode='at' if wrote else 'wt', header=not wrote,
                         index=True, compression='gzip')
        wrote = True

    def add(frame):
        if low_memory_mode:
            write(frame)
        else:
            parts.append(frame)
    try:
        yield add
        if parts:
            write(pd.concat(parts))
        if writer is not None:
            writer.close()
            writer = None
        if wrote:
            temp.replace(destination)
    finally:
        if writer is not None:
            writer.close()
        temp.unlink(missing_ok=True)
