"""Write checkpoints and provenance into the notebooks' existing run manifests."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

# CSV and checksum reporting also work when Parquet metadata is unavailable.
try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None


def file_sha256(path):
    """Return the SHA-256 checksum of the file at `path`."""
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def path_label(path, root):
    """Display `path` relative to `root` when possible and as an absolute path otherwise."""
    path = Path(path).absolute()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def input_artifacts(paths, root):
    """Record the existing files in `paths`, using `root` to shorten their labels.

    Each entry records the byte size and SHA-256 checksum. CSVs and readable
    Parquet metadata also supply the row count and column names.
    """
    items = []
    for path in sorted({Path(p) for p in paths if p}):
        if not path.is_file():
            continue
        row = {'path': path_label(path, root), 'sha256': file_sha256(path),
               'bytes': path.stat().st_size}
        if path.suffix == '.parquet' and pq is not None:
            parquet = pq.ParquetFile(path)
            row.update(rows=parquet.metadata.num_rows, columns=parquet.schema.names)
        elif path.suffix == '.csv':
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.reader(stream)
                row.update(columns=next(reader, []), rows=sum(1 for _ in reader))
        items.append(row)
    return items


def frame_coverage(frame, fields=()):
    """Describe the extent of `frame` for the run manifest.

    Include its size, timezone and timestamp range when available, and the
    distinct values of each requested column in `fields`. When both scenario
    year and reference year are requested, include their observed pairs.
    """
    info = {'rows': len(frame), 'columns': list(frame.columns)}
    if hasattr(frame.index, 'tz') and frame.index.tz is not None and len(frame):
        info.update(first_timestamp=frame.index.min().isoformat(),
                    last_timestamp=frame.index.max().isoformat(), timezone=str(frame.index.tz))
    for field in fields:
        if field in frame:
            info[field] = sorted(frame[field].dropna().unique().tolist())
    if {'reference_year', 'year'} <= set(fields):
        pairs = frame[['reference_year', 'year']].drop_duplicates().sort_values(['reference_year', 'year'])
        info['reference_year_pairs'] = pairs.to_numpy().tolist()
    return info


def json_ready(value):
    """Turn non-finite floats into strings before writing strict JSON.

    Walk nested dictionaries and sequences so NaN and infinity are handled
    at any depth. Leave finite values available for normal JSON encoding.
    """
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


class RunManifest:
    """Record a notebook run's progress, model fits, and output inventory as JSON."""
    def __init__(self, path, output_root, *, analysis, mode, components, settings):
        """Write the initial manifest and assign a fresh run identifier.

        `path` is the destination JSON file and `output_root` is the run directory
        to inventory. Record the analysis name, storage `mode`, enabled
        `components` and execution `settings` for later checkpoints.
        """
        self.path = Path(path)
        self.output_root = Path(output_root)
        self.planned = set()
        self.data = {'manifest_schema_version': 2, 'analysis_name': analysis,
                     'run_id': str(uuid4()), 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                     'status': 'in_progress', 'output_mode': mode,
                     'components': components, 'settings': settings,
                     'completed_sections': [], 'expected_outputs': [], 'missing_outputs': []}
        self.write()

    def write(self):
        """Update the timestamp and replace the JSON file with a complete write."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
        temp = self.path.with_suffix('.tmp')
        temp.write_text(json.dumps(json_ready(self.data), indent=2, default=str, allow_nan=False) + '\n',
                        encoding='utf-8')
        temp.replace(self.path)

    def checkpoint(self, section, **fields):
        """Mark `section` complete, merge any supplied `fields`, and write the manifest."""
        self.data.update(fields)
        if section not in self.data['completed_sections']:
            self.data['completed_sections'].append(section)
        self.write()

    def expect(self, *paths):
        """Register file paths or glob patterns to check during the next inventory."""
        self.planned.update(map(Path, paths))

    def record_fits(self, fit_events):
        """Save the fit records and summarise backends, CPU fallbacks, and cache use."""
        self.data['model_fits'] = fit_events
        self.data['backend'] = {
            'requested': self.data['settings']['requested_backend'],
            'fitting_by_estimator': {
                name: sorted({e['backend'] for e in fit_events if e['estimator'] == name})
                for name in sorted({e['estimator'] for e in fit_events})},
            'prediction': sorted({e['prediction_backend'] for e in fit_events}),
            'cpu_fallback_calls': sum(e['cpu_fallback'] for e in fit_events),
            'new_fit_calls': sum(e['action'] == 'fitted' for e in fit_events),
            'cache_hit_calls': sum(e['action'] == 'reused' for e in fit_events)}
        self.write()

    def inventory(self, expected, *, finished=False, reduced=False):
        """Scan the run directory and check coverage against `expected` outputs.

        Include the files registered with `expect` and report missing files and
        scenario-year pairs. Set `finished` to finalise the run status. A successful
        run with `reduced` enabled is recorded as `complete_reduced`.
        """
        expected = sorted(self.planned.union(expected))
        artifacts = {}
        for folder in ('tables', 'figures', 'hourly', 'models', 'audit', 'revised_2030',
                       'additional_analyses'):
            artifacts[folder] = []
        for path in sorted(self.output_root.rglob('*')):
            if not path.is_file() or path == self.path:
                continue
            relative = path.relative_to(self.output_root)
            folder = next((part for part in reversed(relative.parts[:-1]) if part in artifacts), None)
            if folder is None:
                continue
            entry = {'path': relative.as_posix(), 'bytes': path.stat().st_size}
            if path.suffix == '.csv':
                with path.open(encoding='utf-8-sig', newline='') as stream:
                    reader = csv.reader(stream)
                    entry.update(columns=next(reader, []), rows=sum(1 for _ in reader))
                entry['sha256'] = file_sha256(path)
            elif path.suffix == '.parquet' and pq is not None:
                parquet = pq.ParquetFile(path)
                entry.update(rows=parquet.metadata.num_rows, columns=parquet.schema.names)
            artifacts[folder].append(entry)
        self.data['artifacts'] = artifacts
        self.data['artifact_counts'] = {name: len(entries) for name, entries in artifacts.items()}
        self.data['expected_outputs'] = [path_label(p, self.output_root) for p in expected]
        self.data['missing_outputs'] = [
            path_label(p, self.output_root) for p in expected
            if not any(match.is_file() and match.stat().st_size for match in p.parent.glob(p.name))]
        expected_pairs = {tuple(pair) for pair in self.data.get('expected_scenario_year_pairs', [])}
        actual_pairs = {tuple(pair) for pair in self.data.get('scenario_coverage', {}).get(
            'reference_year_pairs', [])}
        self.data['missing_scenario_year_pairs'] = sorted(expected_pairs - actual_pairs)
        self.data['unexpected_scenario_year_pairs'] = sorted(actual_pairs - expected_pairs)
        if finished:
            incomplete = (self.data['missing_outputs'] or self.data['missing_scenario_year_pairs']
                          or self.data['unexpected_scenario_year_pairs'])
            self.data['status'] = ('incomplete' if incomplete
                                   else 'complete_reduced' if reduced else 'complete')
            self.data['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        self.write()
