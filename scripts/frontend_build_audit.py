#!/usr/bin/env python3
"""Read-only inventory of repository build directories.

This command never removes files.  It protects build-debug-final by default,
identifies active process references, and directs marked managed roots back to
frontend_tmp.py prune instead of treating them as ordinary build trees.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time


ROOT_MARKER = '.waferai-frontend-root.json'


def tree_facts(path: Path) -> tuple[int, int, float]:
    bytes_total = 0
    files = 0
    latest = path.lstat().st_mtime
    for folder, directories, names in os.walk(path, followlinks=False):
        base = Path(folder)
        kept = []
        for name in directories:
            child = base / name
            try:
                stat = child.lstat()
            except FileNotFoundError:
                continue
            latest = max(latest, stat.st_mtime)
            if not child.is_symlink():
                kept.append(name)
        directories[:] = kept
        for name in names:
            child = base / name
            try:
                stat = child.lstat()
            except FileNotFoundError:
                continue
            bytes_total += stat.st_size
            files += 1
            latest = max(latest, stat.st_mtime)
    return bytes_total, files, latest


def process_references() -> dict[Path, set[int]]:
    references: dict[Path, set[int]] = {}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        for field in ('cwd', 'exe'):
            try:
                target = (proc / field).resolve(strict=True)
            except (FileNotFoundError, PermissionError, OSError):
                continue
            references.setdefault(target, set()).add(int(proc.name))
    return references


def referencing_pids(path: Path, references: dict[Path, set[int]]) -> list[int]:
    resolved = path.resolve()
    pids = {
        pid
        for target, target_pids in references.items()
        if target == resolved or target.is_relative_to(resolved)
        for pid in target_pids
    }
    return sorted(pids)


def is_managed_root(path: Path) -> bool:
    marker = path / ROOT_MARKER
    if marker.is_symlink() or not marker.is_file():
        return False
    try:
        return json.loads(marker.read_text()) == {
            'format': 1, 'uid': os.getuid(),
        }
    except (OSError, ValueError):
        return False


def audit(
    workspace: Path,
    patterns: tuple[str, ...],
    protected: tuple[Path, ...],
) -> dict[str, object]:
    workspace = workspace.resolve(strict=True)
    if not workspace.is_dir():
        raise ValueError('workspace must be a directory')
    protected_paths = {
        (item if item.is_absolute() else workspace / item).resolve(strict=False)
        for item in protected
    }
    paths = sorted({
        path
        for pattern in patterns
        for path in workspace.glob(pattern)
        if path.parent == workspace
    })
    references = process_references()
    now = time.time()
    entries = []
    for path in paths:
        resolved = path.resolve(strict=False)
        if path.is_symlink():
            classification = 'symlink_rejected'
            size = files = 0
            latest = path.lstat().st_mtime
            pids: list[int] = []
        elif not path.is_dir():
            continue
        else:
            size, files, latest = tree_facts(path)
            pids = referencing_pids(path, references)
            if resolved in protected_paths:
                classification = 'protected'
            elif pids:
                classification = 'active_process_reference'
            elif is_managed_root(path):
                classification = 'managed_root_prune_only'
            else:
                classification = 'review_candidate'
        entries.append({
            'path': str(path.absolute()),
            'bytes': size,
            'files': files,
            'latest_mtime': latest,
            'age_hours': max(0.0, (now - latest) / 3600),
            'process_pids': pids,
            'classification': classification,
            'review_candidate': classification == 'review_candidate',
        })
    return {
        'schema_version': 'waferai-frontend-build-audit-v1',
        'workspace': str(workspace),
        'destructive_actions_supported': False,
        'protected_paths': sorted(str(path) for path in protected_paths),
        'entries': entries,
        'review_candidate_bytes': sum(
            entry['bytes'] for entry in entries if entry['review_candidate']
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path('.'))
    parser.add_argument('--pattern', action='append')
    parser.add_argument('--protect', action='append', type=Path)
    args = parser.parse_args(argv)
    patterns = tuple(args.pattern or ('build', 'build-*'))
    protected = tuple(args.protect or (Path('build-debug-final'),))
    if any(not pattern or '/' in pattern or pattern in ('.', '..')
           for pattern in patterns):
        parser.error('--pattern must be a nonempty basename glob')
    try:
        report = audit(args.workspace, patterns, protected)
    except (OSError, ValueError) as error:
        parser.exit(2, f'frontend_build_audit: {error}\n')
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
