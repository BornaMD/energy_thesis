"""Technical local-file I/O for the modelling notebooks.

No research runs at import. Units and missing-hour decisions remain in each
notebook's aggregate_complete_hours/prepare_data implementations. Aliases,
required columns, mappings and aggregation callbacks are supplied explicitly.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from functools import partial
from typing import Any, Optional
import warnings
import numpy as np
import pandas as pd

def normalise_column_name(name: Any) -> str:
    """Flatten common ENTSO-E column labels without selecting consumption series."""
    if isinstance(name, tuple):
        name = '_'.join(str(x) for x in name if str(x) not in ('', 'None'))
    return str(name).strip().lower().replace(' ', '_').replace('-', '_')

def combine_parts(parts: list[pd.DataFrame], label: str) -> pd.DataFrame:
    """Concatenate history and optional new-year data; reject conflicting overlaps."""
    if not parts:
        raise ValueError(f'No parts for {label}.')
    normalised = []
    for part in parts:
        fixed = part.copy()
        fixed.index = fixed.index.tz_convert('UTC').as_unit('ns')
        normalised.append(fixed)
    merged = pd.concat(normalised).sort_index()
    overlap = merged[merged.index.duplicated(keep=False)]
    if not overlap.empty:
        # Exact duplicated rows are harmless; conflicting values are not.
        for stamp, group in overlap.groupby(level=0):
            if (group.nunique(dropna=False) > 1).any():
                raise ValueError(f'{label}: conflicting duplicate observations at {stamp}.')
        merged = merged[~merged.index.duplicated(keep='last')]
    return merged

def merge_hourly_sources(
    tables: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Outer-join named hourly source tables and check that their observations survive.

    `tables` maps each source name to a frame with a timezone-aware index.
    Convert the indices to UTC with nanosecond precision before alignment.
    Return the joined panel with gaps preserved, and an audit of non-missing
    observation counts before and after the merge.
    """
    aligned = {}

    for name, frame in tables.items():
        if (
            not isinstance(frame.index, pd.DatetimeIndex)
            or frame.index.tz is None
        ):
            raise ValueError(
                f"{name}: an explicitly timezone-aware DatetimeIndex is required."
            )

        fixed = frame.copy()
        fixed.index = fixed.index.tz_convert("UTC").as_unit("ns")
        fixed.index.name = "timestamp_utc"

        if fixed.index.hasnans or fixed.index.has_duplicates:
            raise ValueError(
                f"{name}: missing or duplicate timestamps before merging."
            )

        aligned[name] = fixed.sort_index()

    panel = pd.concat(list(aligned.values()), axis=1).sort_index()

    if panel.columns.has_duplicates:
        raise ValueError(
            "Different sources contain duplicate model column names."
        )

    audit = []

    for source, frame in aligned.items():
        for column in frame:
            before = int(frame[column].notna().sum())
            after = int(panel[column].notna().sum())

            audit.append({
                "source": source,
                "column": column,
                "observed_before_merge": before,
                "observed_after_merge": after,
            })

            if before != after:
                raise RuntimeError(
                    f"{source}/{column}: merge changed the nonmissing count "
                    f"from {before} to {after}; refusing silent alignment loss."
                )

        # Verify the values at their original timestamps, not just the counts.
        pd.testing.assert_frame_equal(
            panel.loc[frame.index, frame.columns],
            frame,
            check_freq=False,
            obj=f"Values retained after merging {source}",
        )

    return panel, pd.DataFrame(audit)

def year_slice(frame: pd.DataFrame, cfg: Any, start: int, end: Optional[int] = None) -> pd.DataFrame:
    """Select Dutch calendar years on a UTC-indexed table."""
    y = frame.index.tz_convert(cfg.local_timezone).year
    return frame.loc[(y >= start) & (y <= (start if end is None else end))].copy()

@dataclass
class PreparedData:
    """Data plus a transparent accounting of excluded hours."""
    full: pd.DataFrame
    eligible: pd.DataFrame
    coverage: pd.DataFrame
    exclusions: pd.DataFrame

def canonical_columns(frame: pd.DataFrame, overrides: Optional[dict]=None, *, aliases) -> pd.DataFrame:
    """Map known schemas to explicit units; refuse ambiguous duplicate variables."""
    out = frame.rename(columns=overrides or {}).copy()
    out.columns = [normalise_column_name(c) for c in out.columns]
    renames = {}
    for target, candidates in aliases.items():
        found = [c for c in candidates if c in out.columns]
        if len(found) > 1:
            raise ValueError(f'Ambiguous columns for {target}: {found}. Keep one or use an explicit input file.')
        if found:
            renames[found[0]] = target
    out = out.rename(columns=renames)
    if out.columns.has_duplicates:
        raise ValueError('Duplicate column labels after canonicalisation.')
    return out

def read_frame(path: Path, cfg: Any, source: str, require_time_index: bool=True, *, aliases) -> pd.DataFrame:
    """Read a CSV or Parquet file and make its interval-start index UTC.

    Naive times are localised using cfg.input_timezone. Ambiguous/nonexistent
    local timestamps raise errors rather than being silently shifted.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if path.suffix.lower() in ('.parquet', '.pq'):
        try:
            raw = pd.read_parquet(path)
        except ImportError as exc:
            raise ImportError('Install pyarrow in this notebook kernel: %pip install pyarrow') from exc
    elif path.suffix.lower() in ('.csv', '.txt'):
        raw = pd.read_csv(path)
    else:
        raise ValueError(f'Unsupported input format: {path.suffix}; use CSV or Parquet.')
    if isinstance(raw, pd.Series):
        raw = raw.to_frame()
    out = canonical_columns(raw, cfg.column_overrides.get(source), aliases=aliases)
    if not require_time_index:
        return out
    if not isinstance(out.index, pd.DatetimeIndex):
        possible = [c for c in ('timestamp', 'datetime', 'time', 'date', 'timestamp_utc', 'unnamed:_0') if c in out]
        if len(possible) != 1:
            raise ValueError(f'{path.name}: expected a DatetimeIndex or ONE timestamp column; found {possible}.')
        stamp = out.pop(possible[0])
        try:
            parsed = pd.to_datetime(stamp, errors='raise')
            idx = pd.DatetimeIndex(parsed)
        except (ValueError, TypeError):
            # Mixed UTC offsets are common around DST, but offset-free strings
            # must not be silently assigned UTC here.
            if not stamp.astype(str).str.contains(r'(Z|[+-]\d{2}:?\d{2})$', regex=True).all():
                raise ValueError(f'{path.name}: ambiguous timestamp format; convert it explicitly to UTC.')
            idx = pd.DatetimeIndex(pd.to_datetime(stamp, errors='raise', utc=True))
        out.index = idx
    if out.index.tz is None:
        warnings.warn(f'{path.name}: interpreting naive interval starts as {cfg.input_timezone}.')
        out.index = out.index.tz_localize(cfg.input_timezone, ambiguous='raise', nonexistent='raise')
    # Standardise storage BEFORE any concatenation or alignment.
    out.index = out.index.tz_convert('UTC').as_unit('ns')
    out = out.sort_index()
    if out.index.has_duplicates:
        raise ValueError(f'{path.name}: duplicate timestamps. Resolve them before fitting.')
    out.index.name = 'timestamp_utc'
    return out

class ThesisDataLoader:
    """Load the user's ENTSO-E/NED schema, or one explicit merged CSV/Parquet.

    Supply the notebook's cfg, aliases, core_columns and aggregate_hours
    callback. Timestamps are UTC interval starts; numeric power is mean MW.
    The callback keeps the hourly aggregation calculation visible in the
    notebook. Construction inspects no files and creates no directories.
    """

    def __init__(self, cfg: Any, *, aliases, core_columns, aggregate_hours):
        """Configure the source reader and initialise the inventory and alignment records.

        `cfg` supplies file locations and data settings. `aliases` maps input column
        names and `core_columns` determines which fields the panel must contain.
        `aggregate_hours` supplies the notebook's hourly aggregation rule.
        """
        self.cfg = cfg
        self.core_columns = core_columns
        self.read_frame = partial(read_frame, aliases=aliases)
        self.aggregate_hours = aggregate_hours
        self.frequency_audit = pd.DataFrame()
        self.alignment_audit = pd.DataFrame()
        self.file_inventory = pd.DataFrame()

    def expected_paths(self) -> dict[str, list[Path]]:
        """List the configured candidate filenames for each historical input."""
        d = self.cfg.data_dir
        return {
            'prices': [d / 'entsoe_nl_day_ahead_prices_2016_2025_hourly.parquet'],
            'generation': [d / 'entsoe_nl_generation_by_type_2016_2025_native.parquet'],
            'load': [d / 'entsoe_nl_actual_load_2016_2025_processed.parquet'],
            'solar': [d / 'ned_nl_actual_solar_2017_2025_processed.parquet'],
            'capacity': [d / 'entsoe_nl_installed_capacity_by_type_2016_2025_processed.parquet'],
        }

    def inspect(self) -> pd.DataFrame:
        """Show exactly which files are available before attempting a model run."""
        if self.cfg.merged_file is not None:
            p = Path(self.cfg.merged_file).expanduser()
            rows = [{'source': 'merged', 'path': str(p), 'exists': p.is_file(), 'required': True}]
        else:
            rows = [{'source': k, 'path': str(p), 'exists': p.is_file(),
                     'required': i == 0 and k != 'capacity'}
                    for k, paths in self.expected_paths().items() for i, p in enumerate(paths)]
        self.file_inventory = pd.DataFrame(rows)
        return self.file_inventory

    def load(self) -> pd.DataFrame:
        """Build a regular hourly panel, preserving all gaps for the audit."""
        inventory = self.inspect()
        absent = inventory.loc[inventory.required & ~inventory.exists, 'path']
        if len(absent):
            raise FileNotFoundError('Required thesis files are not available. Set CFG.project_dir or '
                                    'CFG.merged_file in the configuration cell.\n' + '\n'.join(absent))
        if self.cfg.merged_file is not None:
            raw = self.read_frame(self.cfg.merged_file, self.cfg, 'merged')
            missing = set(self.core_columns) - set(raw.columns)
            if missing:
                raise KeyError(f'Merged file is missing canonical columns: {sorted(missing)}')
            keep = self.core_columns + (['offshore_capacity_mw'] if 'offshore_capacity_mw' in raw else [])
            panel, audit = self.aggregate_hours(raw[keep], self.cfg, 'merged')
            self.frequency_audit = audit
        else:
            tables, audits = {}, []
            use_columns = {'prices': ['price_eur_mwh'], 'generation': ['offshore_wind_mw', 'onshore_wind_mw'],
                           'load': ['demand_mw'], 'solar': ['solar_mw']}
            for source, columns in use_columns.items():
                existing = [p for p in self.expected_paths()[source] if p.is_file()]
                raw = combine_parts([self.read_frame(p, self.cfg, source) for p in existing], source)
                missing = set(columns) - set(raw.columns)
                if missing:
                    raise KeyError(f'{source}: missing {sorted(missing)}; available: {raw.columns.tolist()}')
                tables[source], audit = self.aggregate_hours(raw[columns], self.cfg, source)
                audits.append(audit)
            # NED solar replaces, rather than fills or duplicates, ENTSO-E solar.
            panel, self.alignment_audit = merge_hourly_sources(tables)
            self.frequency_audit = pd.concat(audits, ignore_index=True)
            cap_paths = [p for p in self.expected_paths()['capacity'] if p.is_file()]
            if cap_paths:
                caps = pd.concat([self.read_frame(p, self.cfg, 'capacity', False) for p in cap_paths])
                if {'capacity_year_local', 'offshore_capacity_mw'} <= set(caps):
                    selected = caps[['capacity_year_local', 'offshore_capacity_mw']].drop_duplicates()
                    if selected['capacity_year_local'].duplicated().any():
                        raise ValueError('Conflicting annual offshore capacity records.')
                    lookup = selected.set_index('capacity_year_local')['offshore_capacity_mw']
                    years = pd.Series(panel.index.tz_convert(self.cfg.local_timezone).year, index=panel.index)
                    panel['offshore_capacity_mw'] = years.map(lookup)
                else:
                    warnings.warn('Capacity file found, but its schema is unrecognised. Absolute-capacity scenarios will be skipped.')
        # A regular grid means shift(168) always means 168 real hours, even at DST.
        panel = panel.loc[panel.index.tz_convert(self.cfg.local_timezone).year <= self.cfg.test_year].copy()
        panel.index = panel.index.tz_convert('UTC').as_unit('ns')
        counts_before_grid = panel.notna().sum()
        start = panel.index.min().floor('h')
        end = panel.index.max().floor('h')
        panel = panel.reindex(pd.date_range(start, end, freq='h', tz='UTC', unit='ns'))
        if not panel.notna().sum().eq(counts_before_grid).all():
            raise RuntimeError('Hourly-grid alignment discarded observations; inspect timestamp precision.')
        panel.index.name = 'timestamp_utc'
        for c in self.core_columns:
            panel[c] = pd.to_numeric(panel[c], errors='coerce')
        return panel.replace([np.inf, -np.inf], np.nan)

def load_extra_generation(base, cfg, *, extra_types, column_map, reader, aggregate_hours, loader_factory):
    """Read mean-MW production while preserving solar and price history."""
    from pathlib import Path

    unknown = set(column_map) - set(extra_types)

    if unknown:
        raise KeyError(
            f"Unknown technology keys in COLUMN_MAP: {sorted(unknown)}"
        )

    source = "merged" if cfg.merged_file is not None else "generation"

    paths = (
        [cfg.merged_file]
        if source == "merged"
        else loader_factory(cfg).expected_paths()["generation"]
    )

    paths = [
        Path(path).expanduser()
        for path in paths
        if Path(path).expanduser().is_file()
    ]

    if not paths:
        raise FileNotFoundError(
            "No generation-by-type file found in the configured data directory."
        )

    parts, audit, available = [], [], {}

    suffixes = (
        "_actual_aggregated",
        "_actual_aggregated_mw",
        "_generation_mw",
        "_mw",
        "",
    )

    for path in paths:
        # Preserve existing source-specific column and frequency settings.
        raw = reader(path, cfg, source)
        available[str(path)] = raw.columns.tolist()

        part = pd.DataFrame(index=raw.index)
        used = set()

        for technology, stems in extra_types.items():
            if (
                technology in column_map
                and column_map[technology] is None
            ):
                continue

            if technology in column_map:
                aliases = {
                    normalise_column_name(column_map[technology])
                }
            else:
                aliases = {
                    stem + suffix
                    for stem in stems
                    for suffix in suffixes
                }

            found = [column for column in raw.columns if column in aliases]

            if len(found) > 1:
                raise ValueError(
                    f"Ambiguous {technology} columns: {found}. "
                    "Select one using COLUMN_MAP."
                )

            if not found:
                continue

            column = found[0]

            core = {
                "price_eur_mwh",
                "demand_mw",
                "solar_mw",
                "offshore_wind_mw",
                "onshore_wind_mw",
            }

            invalid_column = (
                column in used
                or column in core
                or any(
                    term in column
                    for term in ("consumption", "capacity", "total_")
                )
            )

            if invalid_column:
                raise ValueError(
                    f"{column!r} is duplicated or is not an "
                    "additional production category."
                )

            used.add(column)

            values = pd.to_numeric(raw[column], errors="coerce")
            valid = np.isfinite(values) & values.ge(0)
            model_column = f"mix_{technology}_mw"

            # Validate before hourly averaging.
            # Missing stays missing; legitimate zero production remains zero.
            part[model_column] = values.where(valid)

            audit.append({
                "file": str(path),
                "technology": technology,
                "source_column": column,
                "model_column": model_column,
                "invalid_readings": int(
                    (raw[column].notna() & ~valid).sum()
                ),
            })

        parts.append(part)

    found_types = {row["technology"] for row in audit}

    requested = {
        key
        for key, value in column_map.items()
        if value is not None
    }

    if requested - found_types:
        raise KeyError(
            f"Explicit mappings not found: {requested - found_types}. "
            f"Source columns: {available}"
        )

    if not audit:
        raise ValueError(
            f"No additional generation recognised. "
            f"Available columns: {available}"
        )

    native = combine_parts(parts, "extra generation")

    # Keep the full native index until aggregation.
    # Incomplete hours remain missing.
    hourly, frequency = aggregate_hours(native, cfg, source)

    original = base.copy()
    original.index = original.index.tz_convert("UTC").as_unit("ns")
    original.index.name = "timestamp_utc"

    merged, alignment = merge_hourly_sources({
        "original": original,
        "additional": hourly,
    })

    aligned = merged.loc[original.index].sort_index()

    # Confirm that adding production did not change existing observations.
    pd.testing.assert_frame_equal(
        aligned[original.columns],
        original.sort_index(),
        check_dtype=False,
        check_freq=False,
    )

    train = year_slice(
        aligned, cfg, cfg.start_year, cfg.train_end_year
    )

    extra = tuple(
        column
        for column in hourly.columns
        if train[column].notna().any()
    )

    unavailable = set(hourly.columns) - set(extra)

    explicitly_requested_columns = {
        f"mix_{key}_mw" for key in requested
    }

    if unavailable & explicitly_requested_columns:
        raise ValueError(
            "Explicitly requested production has no valid training data: "
            f"{unavailable}"
        )

    if unavailable:
        print(
            "Not included: no valid training data for",
            sorted(unavailable),
        )

    if not extra:
        raise ValueError(
            "No extra production category has valid training data."
        )

    source_audit = pd.DataFrame(audit)
    source_audit["used_in_models"] = (
        source_audit.model_column.isin(extra)
    )

    return aligned, extra, source_audit, frequency, alignment

def exported_file(folder, stem):
    """Find a saved hourly output, preferring Parquet over compressed CSV."""
    for suffix in ('.parquet', '.csv.gz'):
        p = Path(folder) / (stem + suffix)
        if p.is_file(): return p
    raise FileNotFoundError(f'Missing saved hourly export: {folder}/{stem} (.parquet or .csv.gz). Run the primary notebook in Standard or Full mode through Section 20.')

def read_export(path, columns=None):
    # The source writer stores timestamp_utc as a timezone-aware Parquet index,
    # or as a named column in compressed CSV. Load only necessary columns.
    """Read selected columns from an hourly Parquet or compressed CSV export.

    Recover the interval-start timestamp and return it as a
    timezone-aware UTC index with nanosecond precision.
    """
    path = Path(path)
    use = None if columns is None else list(dict.fromkeys(['timestamp_utc', *columns]))
    if path.suffix == '.parquet':
        f = pd.read_parquet(path, columns=use)
    else:
        f = pd.read_csv(path, usecols=use, compression='gzip', float_precision='round_trip')
    if 'timestamp_utc' in f:
        f = f.set_index('timestamp_utc')
    if not isinstance(f.index, pd.DatetimeIndex):
        f.index = pd.DatetimeIndex(pd.to_datetime(f.index, utc=True, errors='raise'))
    if f.index.tz is None: raise ValueError(f'{path}: export timestamps must have an explicit timezone.')
    f.index = f.index.tz_convert('UTC').as_unit('ns')
    f.index.name = 'timestamp_utc'
    return f

def qx_utc_index(index):
    """Convert timezone-aware timestamps to UTC and use nanoseconds where supported."""
    qx_idx = pd.DatetimeIndex(index)
    if qx_idx.tz is None:
        raise ValueError('Expected explicit timezone-aware hourly timestamps.')
    qx_idx = qx_idx.tz_convert('UTC')
    if hasattr(qx_idx, 'as_unit'):
        qx_idx = qx_idx.as_unit('ns')
    return qx_idx
