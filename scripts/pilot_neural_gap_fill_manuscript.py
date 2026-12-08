#!/usr/bin/env python3
"""Run Figures 4k and 4l exports on paired classical and center-only tracking."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import runpy
import shlex
import subprocess
import sys

import numpy as np

from src.utils.tracking_selection import file_identity, sha256, validate_backup_centers

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("classical-offline", "hybrid-centers")
METRICS = {"4k": "mean_contacts", "4l": "wall_contact_trajectory_length"}


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_companion(recording_dir, out):
    summary_path = recording_dir / "summary.json"
    proposals = recording_dir / "proposals.csv"
    summary = json.loads(summary_path.read_text())
    video = Path(summary["video"]).resolve(strict=True)
    sources = summary["sources"]
    for key, path in (("video", video), ("trx", video.with_suffix(".trx")),
                      ("data", video.with_suffix(".data")), ("offline", sources["offline"]["path"])):
        identity = file_identity(path)
        if "sha256" in sources[key]:
            identity["sha256"] = sha256(path)
        if any(identity[k] != sources[key][k] for k in identity):
            raise ValueError(f"{key} input identity differs from summary for {video}")

    offline = Path(sources["offline"]["path"])
    with offline.open("rb") as stream:
        trx = pickle.load(stream, encoding="latin1")
    bx, by = (np.full(trx["x"].shape, np.nan) for _ in range(2))
    accepted = []
    for line, row in enumerate(csv_rows(proposals), start=2):
        if row["decision"] != "released_for_evaluation":
            continue
        if (not Path(row["video"]).is_absolute() or Path(row["video"]).resolve() != video
                or not Path(row["companion"]).is_absolute()
                or Path(row["companion"]).resolve() != offline):
            raise ValueError(f"Mismatched recording or offline companion in {proposals}:{line}")
        slot, frame = int(row["fly"]), int(row["frame"])
        if not (0 <= slot < bx.shape[0] and 0 <= frame < bx.shape[1]):
            raise ValueError(f"Out-of-bounds slot/frame in {proposals}:{line}")
        x, y = float(row["backup_x"]), float(row["backup_y"])
        if (not np.isfinite([x, y]).all() or np.isfinite(bx[slot, frame])
                or float(row["timestamp"]) != trx["ts"][frame]
                or not np.isnan(trx["x"][slot, frame]) or not np.isnan(trx["y"][slot, frame])):
            raise ValueError(f"Invalid, duplicate, or unaligned released center in {proposals}:{line}")
        bx[slot, frame], by[slot, frame] = x, y
        accepted.append(dict(
            recording_id=summary["id"], video=str(video), physical_slot=slot, saved_frame=frame,
            backup_x=x, backup_y=y, decision=row["decision"], batch=row["batch"],
            gap_id=row["gap_id"], proposal_file=str(proposals), proposal_line=line,
        ))
    for slot in range(bx.shape[0]):
        expected = summary["slots"][str(slot)].get("released_for_evaluation", 0)
        if np.count_nonzero(np.isfinite(bx[slot])) != expected:
            raise ValueError(f"Released center count differs from summary for {video}, slot {slot}")

    trx.update(backup_x=bx, backup_y=by)
    trx["tracking_metadata"]["neural_gap_fill"] = dict(
        classical_offline=sources["offline"],
        proposals=dict(file_identity(proposals), sha256=sha256(proposals)),
        summary=dict(file_identity(summary_path), sha256=sha256(summary_path)),
        decision="released_for_evaluation",
        center_source="proposals.csv backup_x and backup_y",
        added_centers=len(accepted),
    )
    validate_backup_centers(trx)
    hybrid = out / f"{summary['id']}.hybrid.trx"
    with hybrid.open("xb") as stream:
        pickle.dump(trx, stream, protocol=4)
    return video, {VARIANTS[0]: str(offline), VARIANTS[1]: hybrid.name}, accepted


def analyze_with_wall_audit():
    """Capture the existing detector's fresh wall trace before analysis drops it."""
    from src.analysis.video_analysis import VideoAnalysis

    cleanup = VideoAnalysis.clean_up_boundary_contact_data

    def check_wall(va, **kwargs):
        for slot, traj in zip(va.trxf, va.trx):
            leaf = getattr(traj, "boundary_event_stats", {}).get("wall", {}).get("all", {}).get("edge")
            if leaf is None:
                continue
            trace = np.asarray(leaf["boundary_contact"])
            known = np.isfinite(trace)
            classical = va.trxRw
            w, h, angle = (classical[k][slot] for k in ("w", "h", "theta"))
            measured = (~traj.nan & np.isfinite(w) & np.isfinite(h)
                        & np.isfinite(angle) & (w > 0) & (h > 0))
            if trace.dtype.kind != "f" or np.any(known & ~measured):
                raise AssertionError("Missing classical ellipses must have unknown wall state")
            states = np.where(known, trace, -1).astype(np.int8)
            with open("wall-traces.jsonl", "a") as stream:
                stream.write(json.dumps(dict(
                    video=va.fn, physical_slot=slot, analysis_fly=va.f,
                    unknown_frames=int((~known).sum()),
                    known_frames=int(known.sum()),
                    sha256=hashlib.sha256(states.tobytes()).hexdigest(),
                )) + "\n")
        cleanup(va, **kwargs)

    VideoAnalysis.clean_up_boundary_contact_data = check_wall
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")


def run_exports(out, manifest, videos, variant, panel):
    directory = out / variant / panel
    (directory / "imgs").mkdir(parents=True)
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(directory / "mpl-cache"),
               PYTHONPATH=str(ROOT))
    audit = "from scripts.pilot_neural_gap_fill_manuscript import analyze_with_wall_audit; analyze_with_wall_audit()"
    argv = [
        sys.executable, "-c", audit, str(ROOT / "analyze.py"), "-v", ",".join(map(str, videos)),
        "-f", "0-1", "--rCC", "15", "--sb", "10", "--num-trainings", "2",
        "--export-group-label", "Ctrl", "--min-between-reward-trajectories", "5",
        "--skip-first-sync-buckets", "1", "--keep-first-sync-buckets", "4",
        "--require-exp-target-sync-bucket", "--wall-contacts-per-reward-interval-total-trainings", "2",
        "--wall-contacts-per-reward-interval-total-metric", METRICS[panel],
        "--wall-contacts-per-reward-interval-total-export", "scalar.npz",
        "--wall-contacts-per-reward-interval-total-episodes-csv", "episodes.csv",
        "--turnback-dual-circle", "--export-turnback-sli-bundle", "sli.npz",
        "--no-export-bundle-exit-early", "--tracking-variant", variant,
        "--tracking-manifest", str(manifest), "--no-tracking-fallback", "--no-wall-cache",
    ]
    convert = [
        sys.executable, str(ROOT / "scripts/export_graphpad_csv.py"), "scalar-npz",
        "--input", "Ctrl=scalar.npz", "--sli-eligible-only", "--sli-eligibility-mode", "final",
        "--sli-eligibility-input", "Ctrl=sli.npz", "--out", "graphpad.csv",
    ]
    with (directory / "commands.sh").open("w") as commands, (directory / "run.log").open("w") as log:
        commands.write("set -e\ncd " + shlex.quote(str(directory)) + "\n")
        commands.write(shlex.join(["export", *(f"{k}={env[k]}" for k in
                                                 ("MPLBACKEND", "MPLCONFIGDIR", "PYTHONPATH"))]) + "\n")
        for command in (argv, convert):
            commands.write(shlex.join(command) + "\n")
        commands.flush()
        for command in (argv, convert):
            subprocess.run(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True)


def compare(out, centers):
    classical, hybrid = (out / variant for variant in VARIANTS)
    count_rows, hybrid_count_rows = (csv_rows(p / "4k/episodes.csv") for p in (classical, hybrid))
    assert count_rows and count_rows == hybrid_count_rows, "Figure 4k episode exports differ"
    assert (classical / "4k/graphpad.csv").read_bytes() == (hybrid / "4k/graphpad.csv").read_bytes()
    traces = (classical / "4k/wall-traces.jsonl").read_text().splitlines()
    assert traces and any(json.loads(line)["unknown_frames"] for line in traces)
    for folder in (classical / "4l", hybrid / "4k", hybrid / "4l"):
        assert traces == (folder / "wall-traces.jsonl").read_text().splitlines(), "Wall traces differ"

    def key(row):
        return tuple(row[k] for k in ("video_path", "va_tag", "trajectory_index", "training_index",
                                      "start_reward_frame", "end_reward_frame"))

    rows = [csv_rows(p / "4l/episodes.csv") for p in (classical, hybrid)]
    tables = [{key(r): r for r in series} for series in rows]
    assert all(len(series) == len(table) for series, table in zip(rows, tables))
    assert tables[0].keys() == tables[1].keys() == {key(r) for r in count_rows}

    restored = {}
    for r in centers:
        restored.setdefault((r["video"], r["physical_slot"]), []).append(r["saved_frame"])

    paired = []
    for identity, original in tables[0].items():
        updated = tables[1][identity]
        wall_count = int(original["wall_contact_event_count"])
        assert original["wall_contact_event_count"] == updated["wall_contact_event_count"]
        assert original["included_in_metric"] == updated["included_in_metric"]
        assert original["fly_role"] == "exp" and original["trajectory_index"] == "0"
        video, slot = str(Path(original["video_path"]).resolve()), int(original["va_tag"])
        start, stop = int(original["start_reward_frame"]), int(original["end_reward_frame"])
        # The last step in distTrav(start, stop) ends at the closing reward.
        fills = sum(start <= frame <= stop for frame in restored.get((video, slot), ()))
        before, after = (float(r["trajectory_length_mm"]) for r in (original, updated))
        paired.append(dict(
            video=video, physical_slot=slot, start_frame=start, end_frame=stop,
            recorded_wall_contacts=wall_count, restored_frames_in_distance_slice=fills,
            included_in_length_scalar=original["included_in_metric"],
            classical_mm=before, hybrid_mm=after, change_mm=after-before,
        ))
    write_csv(out / "paired-episodes.csv", paired)
    wall_rows = [r for r in paired if r["recorded_wall_contacts"]]
    restored_wall_rows = [r for r in wall_rows if r["restored_frames_in_distance_slice"]]
    changed = [r for r in restored_wall_rows if abs(r["change_mm"]) > 1e-9]
    assert changed, "Pilot did not exercise a changed wall-contact trajectory with restored frames"
    graphpad_length = [csv_rows(p / "4l/graphpad.csv") for p in (classical, hybrid)]
    assert len(graphpad_length[0]) == len(graphpad_length[1]) > 0
    summary = dict(
        recordings=len({r["video"] for r in centers}),
        added_centers=len(centers),
        paired_episodes=len(paired),
        wall_contact_episodes=len(wall_rows),
        wall_events=sum(r["recorded_wall_contacts"] for r in paired),
        wall_contact_episodes_with_restored_frames=len(restored_wall_rows),
        wall_contact_episodes_with_restored_frames_and_changed_length=len(changed),
        wall_contact_episodes_changed_without_restored_frames=sum(
            abs(r["change_mm"]) > 1e-9 and not r["restored_frames_in_distance_slice"] for r in wall_rows
        ),
        changed_wall_length_range_mm=[min(r["change_mm"] for r in changed),
                                      max(r["change_mm"] for r in changed)],
        matching_wall_traces=len(traces),
        unknown_wall_frames=sum(json.loads(line)["unknown_frames"] for line in traces),
        graphpad_rows=len(graphpad_length[0]),
    )
    (out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build the strict tracking manifest and companions without running Figure 4k/4l.")
    parser.add_argument("recording_ids", nargs="+")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True)
    recordings, centers = {}, []
    for recording_id in args.recording_ids:
        video, variants, added = build_companion(args.batch.resolve() / "recordings" / recording_id, out)
        if str(video) in recordings:
            raise ValueError(f"Duplicate recording: {video}")
        recordings[str(video)] = variants
        centers.extend(added)
    if not centers:
        raise ValueError("The selected recordings have no released centers")
    write_csv(out / "restored-centers.csv", centers)
    manifest = out / "tracking.json"
    manifest.write_text(json.dumps(dict(schema_version=1, recordings=recordings), indent=2) + "\n")

    if args.prepare_only:
        return
    with ThreadPoolExecutor(max_workers=2) as executor:
        runs = [
            executor.submit(run_exports, out, manifest, recordings, variant, panel)
            for panel in METRICS for variant in VARIANTS
        ]
        for run in runs:
            run.result()
    compare(out, centers)


if __name__ == "__main__":
    main()
