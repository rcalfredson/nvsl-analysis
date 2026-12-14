"""Audit the contributor identities of the covered large-chamber notebook recipes."""

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from tempfile import mkdtemp

from src.exporting import manuscript_hybrid_runner as runner
from src.utils.tracking_selection import sha256


OBSERVER = 'scripts/manuscript_plot_observer.py'
PREVIOUS = {'4i-data', 'ED16j-data', '4j-data'}


def notebook_scope(root):
    scope = {'REFRESH_SETTINGS': dict(types=set(), run=False, copy=False, rebuild_inputs=False)}
    for cell in json.loads((root / runner.NOTEBOOK).read_text())['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        exec(compile(source, f'{runner.NOTEBOOK}:{cell["id"]}', 'exec'), scope)
        if 'def run_manuscript_recipe(' in source:
            scope.update(display=lambda *args, **kwargs: None,
                         run_manuscript_recipe=lambda *args, **kwargs: None,
                         set_default_between_reward_sli_plots=lambda *args, **kwargs: None)
    if '_refresh_controls' in scope:
        scope['_refresh_controls'].close()
    return scope


def plot_metric(source):
    leaf = Path(source).name
    if leaf.startswith('heatmaps'):
        return 'heatmap'
    if leaf.startswith('reward_pi_diff__'):
        subset = re.search(r'(_bottom\d+)?(_top\d+)?$', Path(leaf).stem)
        return 'rpid' + subset[0]
    if 'rpd_exp_min_yok' in leaf or 'rewards_per_dist_exp_min_yok' in leaf:
        return 'rpd_exp_min_yok'
    if leaf.startswith('com_dist_to_reward'):
        return 'commag'
    if leaf.startswith('between_reward_return_leg_dist_sli'):
        return 'between_reward_return_leg_dist'
    if 'agarose_avoidance' in leaf:
        return 'agarose'
    if leaf.startswith(('corr_', 'scatter_fast_vs_strong', 'edfig14f_', 'edfig16f_')):
        return Path(source).stem
    if '/between_rewards/' in source:
        return 'trajectory'


def plot_plan(recipe, scope):
    command, image_format = scope['styled_command'](recipe)
    panels = {panel: (str(Path(spec['source']).with_suffix('.' + image_format)),
                      plot_metric(spec['source']))
              for panel, spec in recipe['panels'].items()}
    if not all(metric for _, metric in panels.values()):
        return None
    command = shlex.split(command)
    stages = [dict(stage) for stage in recipe.get('export_commands', ())]
    if stages:
        for stage in stages:
            options = shlex.split(stage['command'])
            path, = runner._options(options, '--export-agarose-sli-bundle')
            identities = str(Path(path).with_suffix('.identities.json'))
            stage.update(wrapper=OBSERVER, outputs={
                identities: 'exports/export-agarose-sli-bundle.identities.json',
            })
        return dict(recipe, analysis_stages=stages, plot_command=command, plot_panels=panels)
    if recipe.get('plot_type') == 'heatmap':
        command += ['--hm-map-export', 'exports/probability_maps.npz']
    outputs = {source: source for source, _ in panels.values()}
    for _, metric in panels.values():
        if metric == 'trajectory':
            continue
        for name in (f'exports/plot-{metric}-contributors.csv',
                     f'exports/plot-{metric}-reported.json'):
            outputs[name] = name
    stage = dict(command=command, outputs=outputs, optional_outputs=True)
    if any(metric != 'trajectory' for _, metric in panels.values()):
        stage['wrapper'] = OBSERVER
    return dict(recipe, analysis_stages=[stage],
                plot_panels=panels)


def load_coverage(root, coverage):
    report = json.loads(coverage.read_text())
    scope = notebook_scope(root)
    available = {runner.comparison_recipe_id(recipe): recipe
                 for recipe in scope['MANUSCRIPT_RECIPES']}
    inventory, recipes = {}, {}
    for row in report['recipes']:
        if row['status'] == 'covered':
            key = row['recipe']
            inventory[key] = row
            recipe = available[key]
            if row['kind'] == 'data':
                recipes[key] = recipe
            else:
                planned = plot_plan(recipe, scope)
                if planned is not None:
                    recipes[key] = planned
    return inventory, recipes, report['excluded_short_clip']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('coverage', 'baseline', 'pilot', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--phase', choices=('affected', 'remaining', 'all'), default='all')
    parser.add_argument('--kind', choices=('data', 'plots', 'all'), default='all')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--cached-only', action='store_true',
                        help='Build the audit from existing completed analysis stages')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    root = Path.cwd().resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    inventory, recipes, excluded = load_coverage(root, args.coverage.resolve())
    names = [name for name, row in inventory.items()
             if (args.phase == 'all' or row['includes_pilot_recording'] == (args.phase == 'affected'))
             and (args.kind == 'all' or (row['kind'] == 'data') == (args.kind == 'data'))]
    supported = [name for name in names if name in recipes]
    single = {name for name in supported if not inventory[name]['includes_pilot_recording']}
    prefix = f'coverage-{args.phase}-{args.kind}-'
    audited = set()

    def report_completed(plans, completed, manifests):
        ready = [name for name in names if name not in audited
                 and all(key in completed for stage in plans.get(name, [])
                         for key in stage['keys'].values())]
        if ready:
            audit_results(root, output, ready, inventory, recipes, plans, completed, manifests)
            audited.update(ready)

    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        runner.run_comparison(
            root, output, dict(baseline=args.baseline.resolve(), pilot=args.pilot.resolve()),
            supported, set(excluded), args.jobs, recipes=recipes, single_version=single,
            provenance_prefix=prefix, keep_going=True, cached_only=args.cached_only,
            on_completed=report_completed,
        )



def _plot_files(metric):
    return (f'exports/plot-{metric}-contributors.csv', f'exports/plot-{metric}-reported.json')


def _video_lookup(stages):
    lookup = defaultdict(set)
    for stage in stages:
        for selector in stage['selectors']:
            video = selector['video']
            for alias in {video, Path(video).name, Path(video).stem}:
                lookup[alias].add(video)

    def resolve(video):
        options = lookup[str(video)]
        if len(options) != 1:
            raise ValueError(f'Contributor video {video!r} has {len(options)} selected recordings')
        return next(iter(options))

    return resolve


def _subject(subject):
    match = re.fullmatch(r'(.*?)(?:::f|:fly|\|(?:fly_id|va_tag)=)(\d+)(?:\|trx_idx=0)?', str(subject))
    if match is None:
        raise ValueError(f'Missing recording/fly identity: {subject!r}')
    return match[1], int(match[2])


def _record(group, window, video, subject, track, value):
    return dict(group=group, window=window, video=video, subject=subject, track=track, value=value)


def _data_rows(directory, command, output, resolve):
    audit = runner._options(command, '--audit')
    if audit:
        source = runner._rows(directory / audit[0])
        # First verify the values against the converter's native inclusion audit.
        checks = []
        for row in source:
            key = next(key for key in ('exp_minus_yoked', 'sli_t2_sb2_sb5_mean',
                                       'delta_sli', 'delta_percentage_points') if key in row)
            checks.append(dict(group=row['group'], included=row['included'] == 'True',
                               value=row[key]))
        runner._verify_columns(output, checks)
        for row, check in zip(source, checks, strict=True):
            if not check['included']:
                continue
            group, value = check['group'], check['value']
            if 'before_video' in row:
                fly = int(row['fly'])
                for side in ('before', 'after'):
                    video = resolve(row[f'{side}_video'])
                    yield _record(group, side, video, fly, fly, value)
                    if 'delta_sli' in row:
                        yield _record(group, side, video, fly, runner._yoked_slot(video, fly), value)
            else:
                video = resolve(row.get('closed_video', row.get('video')))
                fly = int(row.get('exp_fly_id', row.get('fly')))
                for slot in (fly, int(row['yoked_fly_id'])):
                    yield _record(group, 'value', video, fly, slot, value)
        return

    with output.open(newline='') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        table = list(reader)
    if command[2] in {'repeated-measures-scalar-npz', 'turnback-ratio-npz'}:
        group = None
        for header in headers:
            if header.endswith(' | Subject ID'):
                group = header.removesuffix(' | Subject ID')
                continue
            if group is None or not header.startswith(group + ' | '):
                raise ValueError(f'Cannot match reported column {header!r} to a Subject ID column')
            window = header.removeprefix(group + ' | ')
            for row in table:
                if value := row[header]:
                    name, fly = _subject(row[f'{group} | Subject ID'])
                    video = resolve(name)
                    for slot in (fly, runner._yoked_slot(video, fly)):
                        yield _record(group, window, video, fly, slot, value)
        return

    if command[2] != 'scalar-npz':
        raise ValueError('Converter has no supported keyed inclusion audit')
    import numpy as np
    from src.analysis.sli_bundle_utils import load_sli_bundle
    from src.exporting.graphpad_csv import _scalar_sli_eligibility, _scalar_sli_mask
    from src.plotting.overlay_training_metric_scalar_bars import load_export_npz

    inputs = [spec.split('=', 1) for spec in runner._options(command, '--input')]
    bundles = [(group, load_sli_bundle(str(directory / path))) for group, path in
               (spec.split('=', 1) for spec in runner._options(command, '--sli-eligibility-input'))]
    mode, = runner._options(command, '--sli-eligibility-mode')
    eligible = _scalar_sli_eligibility([group for group, _ in inputs], bundles, mode, None)
    checks = []
    observations = []
    for group, path in inputs:
        export = load_export_npz(group, directory / path)
        ids, = export.per_unit_ids_panel
        values, = export.per_unit_values_panel
        _, mask = _scalar_sli_mask(group, ids, values, eligible)
        for unit, value, keep in zip(ids, values, mask, strict=True):
            keep = bool(keep and np.isfinite(value))
            checks.append(dict(group=group, included=keep, value=f'{float(value):.12g}' if keep else ''))
            if keep:
                name, fly = _subject(unit)
                video = resolve(name)
                for slot in (fly, runner._yoked_slot(video, fly)):
                    observations.append(_record(group, 'value', video, fly, slot,
                                                f'{float(value):.12g}'))
    runner._verify_columns(output, checks)
    yield from observations


def _conversion(root, directory, recipe, stages, completed, version):
    files = [(plan['keys'][version], plan['outputs']) for plan in stages]
    is_data = recipe.get('output_type') == 'data'
    if is_data:
        argv = runner._python_argv(root, recipe['export_command'])
        primary, = recipe['panels'].values()
        expected = [primary['output'], *recipe['artifacts']]
    else:
        argv = runner._python_argv(root, recipe['plot_command'])
        if argv[1] != '-m' or argv[2] != 'scripts.plot_metric_sli_bundles':
            raise ValueError('Missing an observer for the notebook plot converter')
        argv[1:3] = [str(root / OBSERVER), str(root / 'scripts/plot_metric_sli_bundles.py')]
        expected = [path for primary, metric in recipe['plot_panels'].values()
                    for path in (primary, *_plot_files(metric))]
    key = runner._digest(dict(files=files, command=argv,
                              sources={path: sha256(path) for path in argv[1:3]
                                       if path.endswith('.py')}))
    path = directory / version / key
    path.mkdir(parents=True, exist_ok=True)
    attempt = runner._cached_record(path)
    if attempt is not None:
        return attempt, argv
    attempt = Path(mkdtemp(prefix='attempt-', dir=path))
    (attempt / 'exports').mkdir()
    (attempt / 'imgs').mkdir()
    for stage_key, outputs in files:
        cached, _ = completed[stage_key]
        if cached is None:
            raise ValueError(f'Analysis stage {stage_key} incomplete; see its attempt log')
        for name, candidate in outputs.items():
            dest = attempt / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached / candidate, dest)
    for artifact in recipe.get('artifacts', ()):
        if Path(artifact).parent == Path('notebooks/manifests'):
            dest = attempt / artifact
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / artifact, dest)
    runner._json(attempt / 'run.json', dict(command=argv, stages=files))
    runner._run_command(root, attempt, argv, 'conversion')
    runner._json(path / 'complete.json', dict(
        attempt=attempt.name, outputs={name: sha256(attempt / name) for name in set(expected)}))
    return attempt, argv


def _loss_rows(rows, manifest, resolve):
    for row in rows:
        video = resolve(row['video'])
        fly = int(row['track'])
        trajectory = (manifest.path.parent / manifest.recordings[video][runner.VARIANT]).resolve()
        losses = runner._losses(trajectory)
        if not 0 <= fly < len(losses):
            raise ValueError(f'Contributor physical fly {fly} is missing from {trajectory}')
        loss = losses[fly]
        if loss is None:
            raise ValueError(f'Contributor {video}:{fly} has no tracked frames')
        yield dict(row, video=video, track=fly, recording_id=trajectory.name.split('.')[0],
                   lost_pct=loss)


def _previous(output, recipe_id, version):
    summary_path = output / 'panels' / recipe_id / 'comparison.json'
    summary = json.loads(summary_path.read_text())
    directory = Path(summary['versions'][version]['directory'])
    rows = []
    for row in runner._rows(directory / 'contributors.csv'):
        if row['included'] == 'True':
            for role, slot in (('exp', 'fly'), ('yoked', 'yoked_fly')):
                rows.append(dict(_record(row['group'], 'value', row['video'], row['fly'],
                                         int(row[slot]), row['value']),
                                 recording_id=row['recording_id'],
                                 lost_pct=float(row[f'{role}_lost_pct'])))
    artifact = directory / summary['graphpad_csv']
    return rows, _graphpad_values(artifact), str(artifact)


def _previous_matches(output, recipe_id, recipe, stages):
    if recipe_id not in PREVIOUS:
        return False
    plan = output / ('tortuosity-plan.json' if recipe_id == '4j-data' else 'reference-plan.json')
    summary = output / 'panels' / recipe_id / 'comparison.json'
    if not plan.is_file() or not summary.is_file():
        return False
    saved = json.loads(plan.read_text())['panels'][recipe_id]
    if [stage['keys'] for stage in saved] != [stage['keys'] for stage in stages]:
        return False
    result = json.loads(summary.read_text())
    return result['notebook_export_command'] == recipe['export_command'] and all(
        runner._cached_record(Path(side['directory']).parent) == Path(side['directory'])
        for side in result['versions'].values()
    )


def _graphpad_values(path):
    with path.open(newline='') as stream:
        reader = csv.reader(stream)
        headers = next(reader)
        columns = [[] for _ in headers]
        for row in reader:
            for value, column in zip(row, columns, strict=True):
                if value:
                    column.append(value)
    return {header: runner._digest(column) for header, column in zip(headers, columns, strict=True)
            if not header.endswith(' | Subject ID')}


def _side(directory, rows, artifact):
    if not rows:
        raise ValueError('No verified contributor observations for the panel')
    path = directory.with_suffix('.csv')
    runner._csv(path, rows)
    tracks = {(row['video'], row['track']): {
        field: row[field] for field in ('video', 'track', 'recording_id', 'lost_pct')
    } for row in rows}
    return dict(contributors=str(path), plot_or_export=artifact, tracks=len(tracks),
                maximum=max(tracks.values(), key=lambda item: item['lost_pct']),
                at_or_above_25=sorted((item for item in tracks.values() if item['lost_pct'] >= 25),
                                      key=lambda item: (-item['lost_pct'], item['video'], item['track'])))


def _compare(version_rows, reported):
    if len(version_rows) == 1:
        return None

    def index(rows):
        by_identity = {}
        for row in rows:
            key = (row['group'], row['window'], row['video'], str(row['subject']), row['track'])
            value = row['value']
            if key in by_identity and by_identity[key] != value:
                raise ValueError(f'Conflicting values for the same contributor: {key}')
            by_identity[key] = value
        return by_identity

    baseline, pilot = (index(version_rows[side]) for side in runner.VERSIONS)
    common = baseline.keys() & pilot.keys()
    changed = [key for key in common if baseline[key] != pilot[key]]
    old_tracks = {(row['video'], row['track']) for row in version_rows['baseline']}
    new_tracks = {(row['video'], row['track']) for row in version_rows['pilot']}
    exact = dict(gained=sorted(pilot.keys() - baseline.keys()), lost=sorted(baseline.keys() - pilot.keys()),
                 tracks_gained=sorted(new_tracks - old_tracks),
                 tracks_lost=sorted(old_tracks - new_tracks),
                 changed_measurements=len({key[:-1] for key in changed}),
                 changed_values=[dict(observation=key, baseline=baseline[key], pilot=pilot[key])
                                 for key in sorted(changed)])
    old, new = (reported[side] for side in runner.VERSIONS)
    exact['changed_reported_series'] = {key: dict(baseline=old.get(key), pilot=new.get(key))
                                       for key in sorted(old.keys() | new.keys())
                                       if old.get(key) != new.get(key)}
    exact['reported_values_changed'] = bool(exact['changed_reported_series'])
    return exact


def audit_results(root, output, names, inventory, recipes, plans, completed, manifests):
    base = output / 'coverage'
    base.mkdir(exist_ok=True)
    for key in names:
        row = inventory[key]
        recipe = recipes.get(key)
        panels = recipe['panels'] if recipe is not None else key.removesuffix('-data').split('+')
        versions = runner.VERSIONS if row['includes_pilot_recording'] else runner.VERSIONS[:1]
        stages = plans.get(key, [])
        resolve = _video_lookup(stages)
        previous_matches = _previous_matches(output, key, recipe, stages)
        for panel in panels:
            directory = base / key / panel
            directory.mkdir(parents=True, exist_ok=True)
            summary = dict(recipe=key, panel=panel, kind=row['kind'], versions={})
            try:
                if recipe is None:
                    missing = ('plotted point-to-video and physical-fly identities' if row['kind'] == 'correlation'
                               else 'rendered trajectory-to-video, physical-fly and episode identities')
                    raise ValueError(f'The notebook plot lacks a verified mapping for {missing}')
                observed, reported = {}, {}
                for version in versions:
                    if previous_matches:
                        rows, values, artifact = _previous(output, key, version)
                    elif row['kind'] == 'data':
                        attempt, command = _conversion(root, directory, recipe, stages, completed, version)
                        artifact = attempt / recipe['panels'][panel]['output']
                        rows = list(_loss_rows(_data_rows(attempt, command, artifact, resolve),
                                               manifests[version], resolve))
                        values = _graphpad_values(artifact)
                    else:
                        source, metric = recipe['plot_panels'][panel]
                        if 'plot_command' in recipe:
                            attempt, _ = _conversion(root, directory, recipe, stages, completed, version)
                        else:
                            attempt, status = completed[stages[0]['keys'][version]]
                            if attempt is None:
                                raise ValueError(f'Plot analysis incomplete ({status}); see its attempt log')
                        artifact = attempt / source
                        if not artifact.is_file():
                            raise ValueError(f'Notebook did not produce its expected panel file {artifact}')
                        if metric == 'trajectory':
                            match = re.fullmatch(r'(.+)__fly(\d+)_role0_(trn.+)', artifact.stem)
                            if match is None:
                                raise ValueError('Trajectory export lacks an experimental video/fly ID')
                            video, fly, window = match.groups()
                            fly = int(fly)
                            raw_rows = [_record('experimental', window, video, fly, fly, '')]
                            values = {}
                        else:
                            raw, report = _plot_files(metric)
                            if not (attempt / raw).is_file():
                                raise ValueError(
                                    f'{artifact} has no verified plotted-observation-to-video/fly mapping'
                                )
                            raw_rows = runner._rows(attempt / raw)
                            values = json.loads((attempt / report).read_text())
                        rows = list(_loss_rows(raw_rows, manifests[version], resolve))
                    observed[version], reported[version] = rows, values
                    summary['versions'][version] = _side(directory / version, rows, str(artifact))
                summary.update(status='verified', comparison=_compare(observed, reported))
            except (OSError, ValueError, KeyError, IndexError, StopIteration, csv.Error,
                    subprocess.CalledProcessError) as exc:
                summary.update(status='pending', reason=str(exc))
            runner._json(directory / 'audit.json', summary)
            print(f'{key}/{panel} {summary["status"]} {summary.get("reason", "")}', flush=True)
    build_index(base)


def build_index(base):
    panels = {}
    threshold = defaultdict(list)
    for path in sorted(base.glob('*/*/audit.json')):
        audit = json.loads(path.read_text())
        label = f'{audit["recipe"]}/{audit["panel"]}'
        panels[label] = dict(audit=str(path), recipe=audit['recipe'], status=audit['status'],
                             reason=audit.get('reason'), versions={
                                 side: {k: s[k] for k in ('tracks', 'maximum', 'at_or_above_25')}
                                 for side, s in audit['versions'].items()},
                             reported_values_changed=(audit.get('comparison') or {}).get('reported_values_changed'))
        for side, summary in audit['versions'].items():
            for fly in summary['at_or_above_25']:
                threshold[(side, fly['video'], fly['track'])].append(label)
    runner._json(base / 'index.json', dict(status_counts=dict(Counter(
        p['status'] for p in panels.values())), panels=panels))
    if panels:
        summary_rows = []
        for label, panel in panels.items():
            audit = json.loads(Path(panel['audit']).read_text())
            comparison = audit.get('comparison') or {}
            record = dict(panel=label, status=panel['status'], pending_reason=panel['reason'],
                          track_inclusion_changed=(
                              bool(comparison.get('tracks_gained') or comparison.get('tracks_lost'))
                              if comparison else None),
                          measurement_inclusion_changed=(
                              bool(comparison['gained'] or comparison['lost']) if comparison else None),
                          reported_values_changed=panel['reported_values_changed'])
            for version in runner.VERSIONS:
                side = panel['versions'].get(version, {})
                maximum = side.get('maximum', {})
                record.update({
                    f'{version}_tracks': side.get('tracks'),
                    f'{version}_max_loss_pct': maximum.get('lost_pct'),
                    f'{version}_worst_recording': maximum.get('recording_id'),
                    f'{version}_worst_fly': maximum.get('track'),
                    f'{version}_at_or_above_25': len(side['at_or_above_25']) if side else None,
                })
            summary_rows.append(dict(record, audit=panel['audit']))
        runner._csv(base / 'panels.csv', summary_rows)
    threshold_path = base / 'at-or-above-25.csv'
    if threshold:
        runner._csv(threshold_path, [
            dict(version=side, video=video, track=track, recording_id=recording_id,
                 lost_pct=loss, panels=' | '.join(labels))
            for (side, video, track), labels in sorted(threshold.items())
            for hit in panels[labels[0]]['versions'][side]['at_or_above_25']
            if (hit['video'], hit['track']) == (video, track)
            for recording_id, loss in [(hit['recording_id'], hit['lost_pct'])]
        ])
    else:
        threshold_path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
