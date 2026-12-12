"""Optionally compare research input files with the recorded byte-level snapshot.

This utility uses only the Python standard library. It does not modify inputs,
update the manifest, load datasets, download data or execute research notebooks.
Exit codes: 0 = all selected files match, 1 = missing/different/unreadable files,
2 = invalid arguments or manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GROUP_PREFIXES = {
    'raw-entsoe': PurePosixPath('data/raw/entsoe'),
    'raw-solar': PurePosixPath('data/raw/ned/solar_exports'),
    'processed': PurePosixPath('data/processed'),
    'scenarios': PurePosixPath('data/scenarios'),
}


def sha256_file(path: Path) -> str:
    """Hash file bytes in bounded chunks without parsing the dataset."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict]:
    """Validate the inventory paths, groups, sizes and checksum fields."""
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('manifest_version') != 2:
        raise ValueError('Expected input manifest version 2.')
    entries = manifest.get('files')
    if not isinstance(entries, list) or not entries:
        raise ValueError('The manifest must contain a nonempty files list.')
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Each file entry must be an object.')
        filename = entry.get('path')
        if not isinstance(filename, str):
            raise ValueError('Each file needs a relative path.')
        relative = PurePosixPath(filename)
        group = entry.get('group')
        if (group not in GROUP_PREFIXES or relative.is_absolute()
                or '..' in relative.parts or '\\' in filename
                or relative == GROUP_PREFIXES[group]
                or not relative.is_relative_to(GROUP_PREFIXES[group])):
            raise ValueError(f'Invalid input path or group: {filename!r}.')
        if filename in seen:
            raise ValueError(f'Duplicate input path: {filename}.')
        seen.add(filename)
        size = entry.get('bytes')
        if type(size) is not int or size < 0:
            raise ValueError(f'Invalid byte count: {filename}.')
        if not isinstance(entry.get('sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256']):
            raise ValueError(f'Invalid SHA-256 checksum: {filename}.')
    return entries


def main(argv: list[str] | None = None) -> int:
    """Verify the supplied inputs or one group in an alternate directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path,
                        default=PROJECT_ROOT / 'INPUT_DATA_MANIFEST.json')
    parser.add_argument('--group', choices=('all', *GROUP_PREFIXES), default='all')
    parser.add_argument('--directory', type=Path,
                        help='Alternate directory containing the selected group; requires --group other than all.')
    parser.add_argument('--verbose', action='store_true', help='Also print matching files.')
    args = parser.parse_args(argv)
    if args.directory is not None and args.group == 'all':
        parser.error('--directory requires a specific --group.')
    try:
        entries = read_manifest(args.manifest)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(f'Cannot read the reference manifest: {exc}')
    selected = [entry for entry in entries if args.group == 'all' or entry['group'] == args.group]
    if not selected:
        parser.error('No manifest files belong to the selected group.')
    counts = dict(MATCH=0, MISSING=0, DIFFERENT=0, UNREADABLE=0)
    for entry in selected:
        relative = PurePosixPath(entry['path'])
        if args.directory is None:
            candidate = PROJECT_ROOT / relative
        else:
            candidate = args.directory / relative.relative_to(GROUP_PREFIXES[args.group])
        try:
            if not candidate.is_file():
                status = 'MISSING'
            elif (candidate.stat().st_size != entry['bytes']
                  or sha256_file(candidate) != entry['sha256']):
                status = 'DIFFERENT'
            else:
                status = 'MATCH'
        except OSError:
            status = 'UNREADABLE'
        counts[status] += 1
        if status != 'MATCH' or args.verbose:
            print(f'{status}: {entry["path"]}')
    print(f'Checked {len(selected)} files: ' + ', '.join(f'{v} {k.lower()}' for k, v in counts.items()) + '.')
    if counts['MATCH'] != len(selected):
        print('A mismatch indicates different file bytes, not necessarily different data values or invalid inputs.')
        return 1
    print('All selected files are byte-for-byte identical to the recorded input snapshot.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
