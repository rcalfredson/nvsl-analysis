"""Capture keyed inputs at the manuscript plotters' aggregation points."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np

from src.exporting.manuscript_hybrid_runner import _csv, _json, _yoked_slot


ROWS = defaultdict(list)
REPORTED = defaultdict(dict)
BUNDLE_FLIES = {}
UNVERIFIED = set()


def _numbers(values):
    return [float(value) if np.isfinite(value) else None for value in np.ravel(values)]


def _row(metric, group, window, video, subject, track, value):
    ROWS[metric].append(dict(group=group, window=window, video=str(video),
                             subject=int(subject), track=int(track), value=str(value)))


def _series(metric, group, window, values, subjects, physical, *, paired=False):
    for value, (video, fly), slots in zip(values, subjects, physical, strict=True):
        if np.isfinite(value):
            for slot in slots if paired else slots[:1]:
                _row(metric, group, window, video, fly, slot, float(value))


def _reward(frame):
    loc = frame.f_locals
    metric = loc['tp']
    if metric not in {'rpid', 'rpd_exp_min_yok'} or loc['vas'] is None:
        return
    vas, gis, group = loc['vas'], loc['gis'], loc['g']
    if loc.get('sli_custom_selection') is not None:
        return
    if extremes := loc.get('sli_extremes'):
        suffix = ''.join(f'_{side}{loc["_pct_tag"](loc[f"sli_{side}_fraction"])}'
                         for side in ('bottom', 'top') if extremes in (side, 'both'))
        metric += suffix
        vas = [vas[index] for index in loc['selected']]
    if len(vas) != len(gis):
        UNVERIFIED.add(metric)
        return
    members = [va for va, index in zip(vas, gis, strict=True) if index == group]
    name = str(loc['gls'][group]) if loc['gls'] is not None else str(group + 1)
    for bucket in range(loc['nb']):
        window = f'T{loc["i"] + 1} SB{bucket + 1}'
        _series(metric, name, window, loc['getVals'](group, bucket),
                [(va.fn, va.f) for va in members], [va.trxf for va in members], paired=True)
        REPORTED[metric][f'{name} / {window}'] = _numbers(loc['mci'][:, bucket])


def _hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _heatmap(frame):
    loc = frame.f_locals
    period, training, role = (loc[key] for key in ('period', 'i_src', 'f'))
    window = f'{period} T{(training or 0) + 1} / {"experimental" if role == 0 else "yoked"}'
    maps = []
    for va in loc['vas']:
        count, length = loc['hm'](va, period, role, training)[:2]
        if count is not None and np.sum(count) > 0:
            probability = count / length if loc['prob'] else count
            maps.append(probability)
            _row('heatmap', 'all', window, va.fn, va.f, va.trxf[role], _hash(probability))
    if len(maps) != len(loc['mps']) or not np.array_equal(np.mean(maps, axis=0), loc['mpm']):
        raise ValueError('Heatmap audit does not reproduce the plotted probability map')
    REPORTED['heatmap'][window] = _hash(loc['mpm'])


def _bundle(frame):
    loc = frame.f_locals
    metric = loc['metric']
    if (metric not in {'commag', 'between_reward_return_leg_dist', 'agarose'}
            or loc['turnback_mode'] != 'exp' or loc.get('include_ctrl')
            or loc.get('base_bundle') is not None):
        return
    group, bundle, indices = (loc[key] for key in ('label', 'b', 'sel_idx'))
    ids = list(map(str, bundle['video_ids']))
    subjects = BUNDLE_FLIES.get(tuple(ids))
    if subjects is None and metric == 'agarose':
        sidecar = Path(bundle['path']).with_suffix('.identities.json')
        if sidecar.is_file():
            subjects = json.loads(sidecar.read_text())
    if subjects is None:
        subjects = []
        for name in ids:
            video, sep, fly = name.rpartition('::f')
            if not sep:
                UNVERIFIED.add(metric)
                return
            subjects.append((video, int(fly)))
    if (len(subjects) != len(ids)
            or any(value not in {video, f'{video}::f{fly}'}
                   for value, (video, fly) in zip(ids, subjects, strict=True))):
        UNVERIFIED.add(metric)
        return
    subjects = [subjects[i] for i in indices]
    roles = [(fly,) for _, fly in subjects]
    for bucket in range(loc['exp'].shape[1]):
        window = f'T{loc["ti"] + 1} SB{bucket + 1}'
        _series(metric, group, window, loc['exp'][:, bucket], subjects, roles)
        REPORTED[metric][f'{group} / {window}'] = _numbers(loc['mci'][:, bucket])
    if loc['panel_has_pre']:
        _series(metric, group, 'pre', loc['pre_vals'], subjects, roles)
        REPORTED[metric][f'{group} / pre'] = _numbers(loc['pre_mci'])


def _agarose(frame):
    loc = frame.f_locals
    path = Path(loc['out_fn']).with_suffix('.identities.json')
    _json(path, [(va.fn, int(va.f)) for va in loc['vas_ok']])


def _bundle_return(frame, event, payload):
    if event == 'return' and isinstance(payload, dict) and 'vas_ok' in frame.f_locals:
        key = tuple(map(str, payload['video_ids']))
        subjects = [(va.fn, int(va.f)) for va in frame.f_locals['vas_ok']]
        if BUNDLE_FLIES.setdefault(key, subjects) != subjects:
            raise ValueError('Indistinguishable bundle rows have conflicting fly identities')
    return _bundle_return


SCATTER_PREFIXES = ('corr_rpd_exp_minus_yoked_vs_sli_', 'corr_pre_floor_exploration_vs_sli_',
                    'corr_sli_vs_sli_', 'corr_rpd_vs_sli_', 'corr_rpt_vs_sli_')


def _scatter(frame):
    loc = frame.f_locals
    if frame.f_code.co_name == 'plot_fast_vs_strong_scatter':
        filename, vas = 'scatter_fast_vs_strong', loc['vas']
    else:
        filename = loc['filename']
        if not filename.startswith(SCATTER_PREFIXES):
            return
        caller = frame.f_back
        while caller is not None and caller.f_code.co_name != 'plot_cross_fly_correlations':
            caller = caller.f_back
        if caller is None:
            return
        vas = caller.f_locals['vas']
    ROWS[filename].clear()
    if len(vas) != len(loc['mask']):
        return
    subjects = [va for va, keep in zip(vas, loc['mask'], strict=True) if keep]
    for va, x, y in zip(subjects, loc['x_f'], loc['y_f'], strict=True):
        point = json.dumps([float(x), float(y)])
        for fly in va.trxf:
            _row(filename, 'all plotted points', 'x/y', va.fn, va.f, fly, point)
    REPORTED[filename]['points'] = len(subjects)


def _first_rewards(frame):
    loc = frame.f_locals
    filename = Path(loc['path']).stem
    if not filename.startswith(('edfig14f_', 'edfig16f_')):
        return
    ROWS[filename].clear()
    if any(subject.fly_idx != 0 for subject in loc['plot_rows']):
        return
    for subject, x, y in zip(loc['plot_rows'], loc['x'], loc['y'], strict=True):
        video, fly = subject.video_path, int(subject.va_tag)
        point = json.dumps([float(x), float(y)])
        for track in (fly, _yoked_slot(video, fly)):
            _row(filename, 'all plotted points', 'x/y', video, fly, track, point)
    REPORTED[filename]['points'] = len(loc['plot_rows'])


# Observe completed summaries before rendering. Require unique anchors so a
# changed plotter cannot silently produce a plausible-looking contributor list.
TARGETS = {
    ('analyze.py', 'plotRewards'): ('if not (rpip and f == 1 and not nosym):', _reward),
    ('analyze.py', 'plotHeatmaps'): ('mpms.append(mpm)', _heatmap),
    ('com_sli_bundle_plotter.py', 'plot_com_sli_bundle_data'): (
        'mci_min, mci_max = _update_y_bounds(plot_mci, (mci_min, mci_max))', _bundle),
    ('agarose_sli_bundle.py', 'export_agarose_sli_bundle'): (
        'np.savez_compressed(out_fn, **payload)', _agarose),
    ('cross_fly_correlations.py', 'plot_correlation_scatter'): (
        'ax.scatter(x_f, y_f, color=cfg.dot_color, alpha=cfg.alpha)', _scatter),
    ('cross_fly_correlations.py', 'plot_fast_vs_strong_scatter'): (
        'scatter_artist = ax.scatter(x_f, y_f, c=point_colors, alpha=0.85)', _scatter),
    ('first_n_reward_diagnostics.py', '_write_plot'): (
        'corr_stats = self._correlation_stats(x, y)', _first_rewards),
}

BUILDERS = {'build_com_sli_bundle', 'build_btw_rwd_return_leg_dist_sli_bundle'}
TARGET_NAMES = {name for _, name in TARGETS} | BUILDERS


def _observer(frame, event, arg):
    if event != 'call' or frame.f_code.co_name not in TARGET_NAMES:
        return None
    if frame.f_code.co_name in BUILDERS:
        frame.f_trace_lines = False
        return _bundle_return
    target = TARGETS.get((Path(frame.f_code.co_filename).name, frame.f_code.co_name))
    if target is None:
        return None
    anchor, observer = target
    if observer is _reward and frame.f_locals['tp'] not in {'rpid', 'rpd_exp_min_yok'}:
        return None
    import inspect

    lines, first = inspect.getsourcelines(frame.f_code)
    matches = [first + index for index, line in enumerate(lines) if line.strip() == anchor]
    if len(matches) != 1:
        raise ValueError(f'Cannot locate unique aggregation point: {frame.f_code.co_name}')
    line, = matches

    def trace(local_frame, local_event, unused):
        if local_event == 'line' and local_frame.f_lineno == line:
            observer(local_frame)
        return trace

    return trace


def main():
    target, *args = sys.argv[1:]
    sys.argv = [target, *args]
    # Only frames belonging to the three audited plot functions trace lines.
    sys.settrace(_observer)
    try:
        runpy.run_path(target, run_name='__main__')
    finally:
        sys.settrace(None)
    for metric, rows in ROWS.items():
        if not rows or metric in UNVERIFIED:
            continue
        _csv(Path(f'exports/plot-{metric}-contributors.csv'), rows)
        _json(Path(f'exports/plot-{metric}-reported.json'), REPORTED[metric])


if __name__ == '__main__':
    main()
