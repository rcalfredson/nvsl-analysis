#!/usr/bin/env python3
"""Run the supported manuscript data recipes against two frozen hybrid manifests."""

import argparse
import fcntl
from pathlib import Path

from src.exporting import manuscript_hybrid_runner as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--recipe', action='append', required=True, choices=runner.RECIPE_CELLS)
    parser.add_argument('--exclude-recording', action='append', default=[], type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--reference', type=Path, help='Verify completed final-SLI comparisons')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    root = Path.cwd().resolve()
    if not (root / runner.NOTEBOOK).is_file():
        parser.error('Run from the nvsl-analysis repository root')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results = runner.run_comparison(
            root, output, dict(baseline=args.baseline.resolve(), pilot=args.pilot.resolve()),
            list(dict.fromkeys(args.recipe)),
            {str(path.resolve()) for path in args.exclude_recording}, args.jobs,
        )
        runner.export_panels(root, output, *results, reference=args.reference)


if __name__ == '__main__':
    main()
