"""Resumable, headless comparison of the manuscript's hybrid-tracking data panels."""

from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import mkdtemp

import numpy as np

from src.exporting.manuscript_comparison import (
    _analysis_argv, _identity, _python_argv, _run_command,
    comparison_recipe_id, freeze_analysis,
)
from src.exporting.manuscript_data import archive_data_stage
from src.utils.tracking_selection import file_identity, load_tracking_manifest, sha256
from src.utils.util import parseIntList, unpickle


VARIANT = 'hybrid-centers'
VERSIONS = ('baseline', 'pilot')
NOTEBOOK = Path('notebooks/manuscript_figure_panels.ipynb')
RECIPE_CELLS = {
    '4i-data': 'figure_4i_data',
    'ED16j-data': 'extended_data_figure_16j',
    '4j-data': 'figure_4j',
}
# These cells define the recipes and their cohort selectors. Skip the notebook's
# UI, configuration-changing cells, and run/copy workflows.
DEFINITION_CELLS = {
    'figure-4b-recipes', 'figure-4d-recipe', 'figure-4i-recipe',
    'figure-4i-data-export', 'figure-4j-export', 'figure-4s-recipe',
    'figure-4t-recipe', 'figure-4u-recipe', 'c133850d', 'ed16jcode',
}
OUTPUT_OPTIONS = (
    '--cross-experiment-sli-export', '--btw-rwd-tortuosity-mean-swarm-export',
    '--export-turnback-sli-bundle',
    '--wall-contacts-per-reward-interval-total-export',
    '--wall-contacts-per-reward-interval-total-episodes-csv',
    '--export-turnback-excursion-bin-sli-bundle',
    '--export-turnback-home-vector-alignment-sli-bundle',
    '--export-agarose-sli-bundle',
    '--hm-map-export',
)


def notebook_recipes(root):
    scope = dict(shlex=shlex, refresh_recipe_enabled=lambda recipe: False,
                 run_manuscript_recipe=lambda *args, **kwargs: None)
    for cell in json.loads((root / NOTEBOOK).read_text())['cells']:
        if cell['id'] in DEFINITION_CELLS:
            exec(compile(''.join(cell['source']), f'{NOTEBOOK}:{cell["id"]}', 'exec'), scope)
    return {comparison_recipe_id(scope[name]): scope[name] for name in RECIPE_CELLS.values()}


def _json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _options(argv, flag):
    return [argv[i + 1] for i, argument in enumerate(argv) if argument == flag]


def _selectors(argv):
    groups = _options(argv, '-v')[0].split('|')
    flies = _options(argv, '-f')
    defaults = flies[0].split('|') if flies else ['0']
    if len(defaults) == 1:
        defaults *= len(groups)
    return [
        dict(group=group, video=video, flies=parseIntList(override or default))
        for group, (entries, default) in enumerate(zip(groups, defaults, strict=True))
        for video, _, override in (entry.partition(':') for entry in entries.split(','))
    ]


def _stage_paths(stage, frozen):
    """Normalize only export filenames so equivalent cohort commands share a cache."""
    argv = list(frozen)
    outputs = dict(stage.get('outputs', {}))
    for flag in OUTPUT_OPTIONS:
        for path in _options(argv, flag):
            stable_path = 'exports/' + flag.removeprefix('--') + Path(path).suffix
            argv[argv.index(flag) + 1] = stable_path
            if path == stage.get('archive_source'):
                outputs[stage['archive_output']] = 'exports/source-archive' + Path(path).suffix
            else:
                outputs[path] = stable_path
    if 'archive_source' not in stage:
        return argv, None, outputs
    if stage['archive_source'] == 'learning_stats.csv':
        outputs[stage['archive_output']] = 'exports/source-archive.csv'
    if stage['archive_output'] not in outputs:
        raise ValueError('No supported archive source in analysis command')
    archive = dict(
        archive_source=(argv[frozen.index(stage['archive_source'])]
                        if stage['archive_source'] != 'learning_stats.csv' else 'learning_stats.csv'),
        archive_output=outputs[stage['archive_output']],
    )
    if stats := stage.get('learning_stats_output'):
        outputs[stats] = archive['learning_stats_output'] = 'exports/learning_stats.csv'
        outputs[str(Path(stage['archive_output']).with_suffix('.provenance.json'))] = str(
            Path(archive['archive_output']).with_suffix('.provenance.json')
        )
    return argv, archive, outputs


def _source_identity(root):
    paths = [root / 'analyze.py']
    paths.extend(p for p in (root / 'src').rglob('*')
                 if p.suffix in {'.py', '.pyx', '.pxd', '.so'} and p != Path(__file__).resolve())
    return _digest({str(p.relative_to(root)): sha256(p) for p in sorted(paths)})


def _cached_record(directory):
    marker = directory / 'complete.json'
    if marker.is_file():
        record = json.loads(marker.read_text())
        attempt = directory / record['attempt']
        if attempt.is_dir() and all((attempt / path).is_file() and sha256(attempt / path) == digest
                                    for path, digest in record['outputs'].items()):
            return attempt


def _materialize(root, output, key, settings, manifest, frozen, archive, outputs):
    directory = output / 'stages' / key
    directory.mkdir(parents=True, exist_ok=True)
    attempt = _cached_record(directory)
    if attempt is not None:
        print(f'reuse {key[:12]} {attempt}', flush=True)
        return attempt, 'reused'

    attempt = Path(mkdtemp(prefix='attempt-', dir=directory))
    for folder in ('imgs', 'exports'):
        (attempt / folder).mkdir()
    (attempt / '.analyze.local.env').write_text(settings['local_config'])
    argv = _analysis_argv(root, frozen, VARIANT, manifest)
    argv += ['--no-wall-cache', '--tracking-hybrid-behavior']
    if wrapper := settings.get('wrapper'):
        argv[1:1] = [str(root / wrapper['path'])]
    _json(attempt / 'run.json', dict(settings, command=argv, cwd=str(attempt),
                                   manifest=file_identity(manifest)))
    print(f'run   {key[:12]} {attempt}', flush=True)
    _run_command(root, attempt, argv, 'analysis')
    if archive is not None:
        archive_data_stage(dict(archive, command=shlex.join(argv)), attempt)
    if settings.get('optional_outputs'):
        outputs = [name for name in outputs if (attempt / name).is_file()]
    _json(directory / 'complete.json', dict(
        attempt=attempt.name, outputs={name: sha256(attempt / name) for name in outputs},
    ))
    return attempt, 'ran'


def run_comparison(root, output, manifests, recipe_ids, excluded, jobs, *, recipes=None,
                   single_version=(), provenance_prefix='', keep_going=False, cached_only=False,
                   on_completed=None):
    recipes = notebook_recipes(root) if recipes is None else recipes
    loaded = {version: load_tracking_manifest(path) for version, path in manifests.items()}
    config = root / '.analyze.local.env'
    common = dict(local_config=config.read_text() if config.is_file() else '',
                  source_sha256=_source_identity(root), python=file_identity(sys.executable))
    manifest_identities = {
        version: dict(file_identity(path), sha256=sha256(path))
        for version, path in manifests.items()
    }

    @lru_cache(maxsize=None)
    def identity(video, version):
        result = _identity(video, VARIANT, loaded[version])
        trajectory = result['tracking']['trajectory']
        trajectory['sha256'] = trajectory_hash(trajectory['path'])
        return result

    trajectory_hash = lru_cache(maxsize=None)(sha256)
    plans = {}
    tasks = {}
    for recipe_id in recipe_ids:
        recipe = recipes[recipe_id]
        plans[recipe_id] = []
        for stage in recipe['analysis_stages']:
            frozen, videos = freeze_analysis(stage['command'], excluded)
            argv, archive, outputs = _stage_paths(stage, frozen)
            inputs = {version: [identity(video, version) for video in videos]
                      for version in VERSIONS}
            changed = [video for video, left, right in zip(videos, *inputs.values(), strict=True)
                       if left != right]
            plan = dict(notebook_command=stage['command'], selectors=_selectors(frozen),
                        changed_recordings=changed, outputs=outputs, keys={})
            if recipe_id in single_version and changed:
                raise ValueError(f'{recipe_id}: tracking differs despite single-version coverage')
            for version in (VERSIONS[:1] if recipe_id in single_version else VERSIONS):
                settings = dict(common, argv=argv, inputs=inputs[version],
                                selectors=plan['selectors'], archive=archive,
                                tracking_variant=VARIANT, hybrid_behavior=True, wall_cache=False)
                if wrapper := stage.get('wrapper'):
                    settings['wrapper'] = dict(path=wrapper, sha256=sha256(root / wrapper))
                if stage.get('optional_outputs'):
                    settings['optional_outputs'] = True
                key = _digest(settings)
                plan['keys'][version] = key
                if key in tasks:
                    task = tasks[key]
                    tasks[key] = (*task[:-1], tuple(dict.fromkeys((*task[-1], *outputs.values()))))
                else:
                    tasks[key] = (key, settings, manifests[version], argv, archive,
                                  tuple(outputs.values()))
            plans[recipe_id].append(plan)

    output.mkdir(parents=True, exist_ok=True)
    _json(output / f'{provenance_prefix}plan.json', dict(
        manifests=manifest_identities, notebook=file_identity(root / NOTEBOOK),
        excluded_recordings=sorted(excluded), panels=plans,
    ))

    def execute(args):
        if cached_only:
            path = _cached_record(output / 'stages' / args[0])
            return (path, 'reused') if path else (None, 'analysis stage is incomplete')
        try:
            return _materialize(root, output, *args)
        except (OSError, subprocess.CalledProcessError) as exc:
            if not keep_going:
                raise
            key = args[0]
            if isinstance(exc, subprocess.CalledProcessError):
                message = f'analysis exited with status {exc.returncode}'
            else:
                message = str(exc)
            print(f'pending {key[:12]} {message}', flush=True)
            return None, message

    completed = {}
    if on_completed is not None:
        on_completed(plans, completed, loaded)
    if jobs == 1:
        for key, task in tasks.items():
            completed[key] = execute(task)
            if on_completed is not None:
                on_completed(plans, completed, loaded)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            for key, result in zip(tasks, executor.map(execute, tasks.values()), strict=True):
                completed[key] = result
                if on_completed is not None:
                    on_completed(plans, completed, loaded)
    _json(output / f'{provenance_prefix}invocation.json', {
        key: dict(directory=str(path) if path is not None else None, status=status)
        for key, (path, status) in completed.items()
    })
    return recipes, plans, completed, loaded


def _rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def _sli_rows(path):
    for row in _rows(path):
        yield dict(group=row['group'], video=row['video'], fly=int(row['fly']),
                   yoked_fly=int(row['yoked_fly_id']), included=row['included'] == 'True',
                   value=row['exp_minus_yoked'], exclusion_reason=row['exclusion_reason'])


def _scalar_rows(directory, command):
    from src.analysis.sli_bundle_utils import load_sli_bundle
    from src.exporting.graphpad_csv import _scalar_sli_eligibility, _scalar_sli_mask
    from src.plotting.overlay_training_metric_scalar_bars import load_export_npz

    if (command[2] != 'scalar-npz' or '--sli-eligible-only' not in command
            or _options(command, '--sli-eligibility-mode') != ['final']
            or '--scalar-panel' in command):
        raise ValueError('Unsupported scalar conversion for contributor auditing')
    inputs = [spec.split('=', 1) for spec in _options(command, '--input')]
    bundles = [(group, load_sli_bundle(str(directory / path)))
               for group, path in (spec.split('=', 1)
                                   for spec in _options(command, '--sli-eligibility-input'))]
    eligibility = _scalar_sli_eligibility([group for group, _ in inputs], bundles, 'final', None)
    for group, path in inputs:
        export = load_export_npz(group, directory / path)
        values, = export.per_unit_values_panel
        ids, = export.per_unit_ids_panel
        _, eligible = _scalar_sli_mask(group, ids, values, eligibility)
        for unit_id, value, final_sli in zip(ids, values, eligible, strict=True):
            video, fly_id, role = str(unit_id).rsplit('|', 2)
            if not fly_id.startswith('fly_id=') or role != 'trx_idx=0':
                raise ValueError(f'Unexpected experimental scalar ID: {unit_id}')
            fly = int(fly_id.removeprefix('fly_id='))
            finite = bool(np.isfinite(value))
            yield dict(group=group, video=video, fly=fly, included=bool(final_sli and finite),
                       yoked_fly=_yoked_slot(video, fly),
                       value=f'{float(value):.12g}' if final_sli and finite else '',
                       scalar_value=float(value) if finite else '',
                       final_sli_eligible=bool(final_sli),
                       exclusion_reason='' if final_sli and finite else (
                           'undefined T2 SB5 SLI' if not final_sli else 'nonfinite scalar'))


@lru_cache(maxsize=None)
def _yoked_slot(video, fly):
    from src.analysis.agarose_preinvestigation import load_pickle

    # Same experimental/yoked slot mapping as VideoAnalysis._initTrx.
    protocol = load_pickle(Path(video).with_suffix('.data'))['protocol']
    windows = protocol['frameNums']
    count = sum(bool(window) for window in windows) if isinstance(windows, list) else 1
    mapping = protocol.get('ef2yc', {})
    return mapping[fly] if mapping else fly + count


@lru_cache(maxsize=None)
def _losses(trajectory):
    data = unpickle(trajectory)
    lost = np.isnan(data['x']) & ~np.isfinite(data['backup_x'])
    losses = []
    for track in lost:
        present = np.flatnonzero(~track)
        # Trajectory._interpolate excludes the leading missing span from its denominator.
        evaluated = track[present[0]:] if present.size else track[:0]
        losses.append(100 * int(evaluated.sum()) / len(evaluated) if len(evaluated) else None)
    return losses


def _verify_columns(path, rows):
    with path.open(newline='') as stream:
        reader = csv.reader(stream)
        headers = next(reader)
        data = list(reader)
    if any(len(row) != len(headers) for row in data) or len(set(headers)) != len(headers):
        raise ValueError(f'Invalid GraphPad column layout: {path}')
    for header, column in zip(headers, zip(*data, strict=True), strict=True):
        expected = [row['value'] for row in rows if row['included'] and row['group'] == header]
        if list(column) != expected + [''] * (len(data) - len(expected)):
            raise ValueError(f'Contributor audit does not match exported column {header!r}')
    if set(headers) != {row['group'] for row in rows}:
        raise ValueError(f'Contributor audit groups do not match the export: {path}')


def _csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _panel(root, directory, recipe, plans, completed, version, manifest):
    command = _python_argv(root, recipe['export_command'])
    stages = [(plan['keys'][version], plan['outputs']) for plan in plans]
    key = _digest(dict(command=command, stages=stages,
                       exporter=sha256(command[1]), runner=sha256(__file__)))
    directory = directory / version / key
    directory.mkdir(parents=True, exist_ok=True)
    attempt = _cached_record(directory)
    if attempt is not None:
        return attempt, 'reused'

    attempt = Path(mkdtemp(prefix='attempt-', dir=directory))
    for stage_key, paths in stages:
        source, _ = completed[stage_key]
        for target, cached in paths.items():
            target = attempt / target
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ValueError(f'Multiple analyses write {target}')
            shutil.copy2(source / cached, target)
    _json(attempt / 'run.json', dict(command=command, cwd=str(attempt), stages=stages))
    _run_command(root, attempt, command, 'conversion')
    panel, = recipe['panels'].values()
    original_audit = _options(command, '--audit')
    rows = (list(_sli_rows(attempt / original_audit[0])) if original_audit
            else list(_scalar_rows(attempt, command)))
    _verify_columns(attempt / panel['output'], rows)
    if not rows:
        raise ValueError('The panel has no candidate observations')

    selected = {(entry['video'], fly) for plan in plans for entry in plan['selectors']
                for fly in entry['flies']}
    seen = set()
    for row in rows:
        video, fly, yoked = (row[field] for field in ('video', 'fly', 'yoked_fly'))
        identity_key = row['group'], video, fly
        if (video, fly) not in selected or identity_key in seen:
            raise ValueError(f'Unexpected or duplicate panel observation: {identity_key}')
        seen.add(identity_key)
        trajectory = (manifest.path.parent / manifest.recordings[video][VARIANT]).resolve()
        losses = _losses(trajectory)
        row.update(recording_id=trajectory.name.split('.', 1)[0],
                   exp_lost_pct=losses[fly], yoked_lost_pct=losses[yoked])
        if row['included'] and (losses[fly] is None or losses[yoked] is None):
            raise ValueError(f'Included observation has an empty track: {identity_key}')
    _csv(attempt / 'contributors.csv', rows)
    artifacts = {*recipe['artifacts'], panel['output'], 'contributors.csv',
                 *(name for _, paths in stages for name in paths)}
    _json(directory / 'complete.json', dict(
        attempt=attempt.name, outputs={name: sha256(attempt / name) for name in sorted(artifacts)},
    ))
    return attempt, 'ran'


def _included(rows):
    return {(row['group'], row['video'], row['fly']): row
            for row in rows if row['included'] == 'True'}


def _maximum(rows):
    tracks = [
        dict(recording_id=row['recording_id'], video=row['video'], fly=int(row[slot]),
             role=role, lost_pct=float(row[field]))
        for row in rows.values() for slot, role, field in (
            ('fly', 'experimental', 'exp_lost_pct'), ('yoked_fly', 'yoked', 'yoked_lost_pct'),
        )
    ]
    return max(tracks, key=lambda track: track['lost_pct'], default=None)


def _compare(directory, runs):
    observations = {version: _included(_rows(path / 'contributors.csv'))
                    for version, (path, _) in runs.items()}
    baseline, pilot = (observations[version] for version in VERSIONS)
    common = baseline.keys() & pilot.keys()
    lost = baseline.keys() - pilot.keys()
    gained = pilot.keys() - baseline.keys()
    rows, deltas = [], {}
    for key in sorted(baseline.keys() | pilot.keys()):
        old, new = baseline.get(key, {}), pilot.get(key, {})
        if key in common:
            deltas[key] = Decimal(new['value']) - Decimal(old['value'])
        rows.append(dict(group=key[0], video=key[1], fly=key[2],
                         included_baseline=bool(old), included_pilot=bool(new),
                         value_baseline=old.get('value', ''), value_pilot=new.get('value', ''),
                         difference=str(deltas[key]) if key in common else '',
                         exp_lost_pct_baseline=old.get('exp_lost_pct', ''),
                         exp_lost_pct_pilot=new.get('exp_lost_pct', ''),
                         yoked_lost_pct_baseline=old.get('yoked_lost_pct', ''),
                         yoked_lost_pct_pilot=new.get('yoked_lost_pct', '')))
    path = directory / 'by-observation.csv'
    _csv(path, rows)
    by_group = {}
    for group in sorted({key[0] for key in baseline.keys() | pilot.keys()}):
        by_group[group] = dict(
            baseline=sum(key[0] == group for key in baseline),
            pilot=sum(key[0] == group for key in pilot),
            gained=sum(key[0] == group for key in gained),
            lost=sum(key[0] == group for key in lost),
            exact_changes=sum(bool(delta) for key, delta in deltas.items() if key[0] == group),
        )
    return dict(
        observations=str(path), included_in_both=len(common), gained=len(gained), lost=len(lost),
        exact_changes=sum(bool(delta) for delta in deltas.values()),
        max_abs_change=float(max(map(abs, deltas.values()), default=0)), by_group=by_group,
        versions={version: dict(directory=str(path), export_status=status,
                                included=len(observations[version]),
                                max_tracking_loss=_maximum(observations[version]))
                  for version, (path, status) in runs.items()},
    ), observations


REFERENCE_PANELS = {'4i-data': 'Fig. 4j', 'ED16j-data': 'Extended Data Fig. 16k'}


def _verify_reference(recipe_id, path, summary, observations):
    expected = json.loads(path.read_text())[REFERENCE_PANELS[recipe_id]]
    for field in ('included_in_both', 'gained', 'lost', 'exact_changes', 'max_abs_change'):
        if summary[field] != expected['overall'][field]:
            raise ValueError(f'{recipe_id}: reference mismatch for {field}')
    ref_versions = ('filtered_1_30', 'with_0276_pilot')
    loss_fields = ('filtered_loss_pct', 'pilot_loss_pct')
    for version, ref_version, loss_field, audit in zip(
        VERSIONS, ref_versions, loss_fields, expected['input_audits'], strict=True,
    ):
        audit_path = path.parent / version / 'exports/manuscript' / Path(audit['path']).name
        if sha256(audit_path) != audit['sha256']:
            raise ValueError(f'Reference audit digest does not match: {audit_path}')
        ref = {(row['group'], row['video'], str(row['fly'])):
               (int(row['yoked_fly']), Decimal(row['value']))
               for row in _sli_rows(audit_path) if row['included']}
        actual = {key: (int(row['yoked_fly']), Decimal(row['value']))
                  for key, row in observations[version].items()}
        if actual != ref:
            raise ValueError(f'{recipe_id}: {version} contributed pairs or exact values differ')
        wanted = expected['included_tracking_loss'][ref_version]['worst']
        loss = summary['versions'][version]['max_tracking_loss']
        if ((loss['video'], loss['fly']) != (wanted['video'], int(wanted['slot']))
                or not np.isclose(loss['lost_pct'], float(wanted[loss_field]), rtol=0, atol=1e-12)):
            raise ValueError(f'{recipe_id}: {version} maximum tracking loss differs')
    summary['reference_verified'] = str(path)


def export_panels(root, output, recipes, plans, completed, manifests, *, reference=None):
    for recipe_id, stages in plans.items():
        recipe = recipes[recipe_id]
        directory = output / 'panels' / recipe_id
        runs = {version: _panel(root, directory, recipe, stages, completed,
                                version, manifests[version]) for version in VERSIONS}
        summary, observations = _compare(directory, runs)
        if reference is not None and recipe_id in REFERENCE_PANELS:
            _verify_reference(recipe_id, reference.resolve(), summary, observations)
        panel, = recipe['panels'].values()
        summary.update(recipe=recipe_id, graphpad_csv=panel['output'], graphpad_verified=True,
                       notebook_export_command=recipe['export_command'])
        _json(directory / 'comparison.json', summary)
        print(f'{recipe_id}: {summary["included_in_both"]} matched, '
              f'{summary["gained"]} gained, {summary["lost"]} lost, '
              f'{summary["exact_changes"]} values changed ({directory / "comparison.json"})',
              flush=True)
