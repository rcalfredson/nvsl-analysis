#!/usr/bin/env python3
"""Pilot stationary real-time fallback on selected saved offline trajectories.

Experimental method retained for reference. We do not expect to use it in the
manuscript tracking pipeline. Candidate gaps require video review.

Input is a CSV with video, companion, and trajectory_index columns, as in the
frame-loss survey. Put nvsl-offline-tracking/src on PYTHONPATH. The output
directory must be new. This tool writes experimental companions and an audit.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import pickle

import numpy as np

from survey_frame_loss import loss_metrics, true_regions, write_csv
from nvsl_offline.recording import FIELDS, identity, json_write
from nvsl_offline.replay import Comparison

MIN_COVERAGE = .95
STATIONARY_RADIUS_PX = 5
MAX_RADIUS_PX = 10
MAX_JOIN_PX = 10
ALLOWED_REASONS = ("no_candidate", "no_core")
VARIANT = "offline-with-realtime-fallback-pilot"


def evaluate_gap(gap, offline_xy, realtime_xy, complete, reasons, allowed):
    inside = complete[gap]
    coverage = float(inside.mean())
    if not np.isin(reasons[gap], allowed).all():
        return "offline_rejection_reason", coverage, None, None, None
    if coverage < MIN_COVERAGE:
        return "insufficient_realtime_coverage", coverage, None, None, None

    points = realtime_xy[gap][inside]
    radius = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    p95, largest = float(np.quantile(radius, .95)), float(radius.max())
    if p95 > STATIONARY_RADIUS_PX or largest > MAX_RADIUS_PX:
        return "realtime_position_varies", coverage, p95, largest, None

    joins = []
    if gap.start > 0:
        joins.append(np.linalg.norm(offline_xy[gap.start - 1] - points[0]))
    if gap.stop < len(complete):
        joins.append(np.linalg.norm(offline_xy[gap.stop] - points[-1]))
    if not joins or not np.isfinite(joins).all() or max(joins) > MAX_JOIN_PX:
        return "offline_boundary_disagrees", coverage, p95, largest, float(max(joins)) if joins else None
    return "accepted", coverage, p95, largest, float(max(joins))


def fallback_masks(comparison, slots, min_gap_seconds):
    if comparison.status is None or comparison.reasons is None:
        raise ValueError("Offline companion must store tracking status and rejection reasons")
    mask = np.zeros(comparison.original.shape, dtype=bool)
    audit = []
    allowed = [code for code, name in comparison.reason_names.items() if name in ALLOWED_REASONS]
    if len(allowed) != len(ALLOWED_REASONS):
        raise ValueError("Offline companion does not use the expected rejection reason codes")
    for slot in slots:
        if not 0 <= slot < mask.shape[0]:
            raise ValueError(f"Invalid physical slot {slot}")
        offline_xy = np.column_stack([comparison.variant.arrays[k][slot] for k in ("x", "y")])
        realtime_xy = np.column_stack([comparison.original.arrays[k][slot] for k in ("x", "y")])
        complete = np.logical_and.reduce([
            np.isfinite(comparison.original.arrays[k][slot]) for k in FIELDS
        ])
        for gap in true_regions(np.isnan(offline_xy[:, 0])):
            seconds = (gap.stop - gap.start) / comparison.fps
            if seconds < min_gap_seconds:
                continue
            decision, coverage, p95, largest, join = evaluate_gap(
                gap, offline_xy, realtime_xy, complete, comparison.reasons[slot], allowed
            )
            if decision == "accepted":
                mask[slot, gap] = complete[gap]
            audit.append(dict(
                video=str(comparison.original.video), slot=slot, start_frame=gap.start,
                stop_frame_exclusive=gap.stop, seconds=seconds, decision=decision,
                realtime_coverage=coverage, p95_radius_px=p95, max_radius_px=largest,
                max_join_px=join, frames_filled=int(mask[slot, gap].sum()),
            ))
    return mask, audit


def write_companion(comparison, mask, target, min_gap_seconds):
    payload = dict(comparison.variant.raw)
    for field in FIELDS:
        values = np.array(payload[field], dtype=np.float64)
        values[mask] = comparison.original.arrays[field][mask]
        payload[field] = values
    quality = dict(payload["tracking_quality"])
    status = quality["status"].copy()
    status_codes = dict(quality["status_codes"])
    code = max(status_codes.values()) + 1
    status[mask] = code
    status_codes["realtime_fallback"] = code
    quality.update(status=status, status_codes=status_codes)
    payload["tracking_quality"] = quality
    payload["tracking_metadata"] = dict(payload["tracking_metadata"], realtime_fallback=dict(
        source_offline_companion=identity(comparison.variant.trx_path, content_hash=True),
        min_gap_seconds=min_gap_seconds, min_realtime_coverage=MIN_COVERAGE,
        p95_radius_px=STATIONARY_RADIUS_PX, max_radius_px=MAX_RADIUS_PX,
        max_join_px=MAX_JOIN_PX, allowed_offline_reasons=list(ALLOWED_REASONS),
        validation="experimental pilot; candidate gaps require video review",
    ))
    with target.open("xb") as stream:
        pickle.dump(payload, stream, protocol=4)
    return payload["x"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-gap-seconds", type=float, default=60)
    args = parser.parse_args()
    if not np.isfinite(args.min_gap_seconds) or args.min_gap_seconds <= 0:
        parser.error("--min-gap-seconds must be positive and finite")
    selected = defaultdict(set)
    with args.cases.open(newline="") as stream:
        for row in csv.DictReader(stream):
            selected[Path(row["companion"]).resolve(), Path(row["video"]).resolve()].add(
                int(row["trajectory_index"])
            )
    if not selected:
        parser.error("No trajectories selected")
    args.output.mkdir(parents=True)
    manifest, summaries, gaps = {}, [], []
    for number, ((companion, video), slots) in enumerate(selected.items(), 1):
        comparison = Comparison.load(companion, video=video)
        if str(video) in manifest:
            raise ValueError(f"Multiple offline companions for {video}")
        mask, audit = fallback_masks(comparison, sorted(slots), args.min_gap_seconds)
        name = f"{number:02d}-{video.stem}.hybrid.trx"
        x = write_companion(comparison, mask, args.output / name, args.min_gap_seconds)
        manifest[str(video)] = {VARIANT: name}
        gaps.extend(audit)
        for slot in sorted(slots):
            summaries.append(dict(
                video=str(video), slot=slot, offline_companion=str(companion),
                hybrid_companion=name,
                offline_loss_pct=loss_metrics(comparison.variant.arrays["x"][slot])["loss_pct"],
                hybrid_loss_pct=loss_metrics(x[slot])["loss_pct"],
                realtime_filled_frames=int(mask[slot].sum()),
                accepted_gaps=sum(r["slot"] == slot and r["decision"] == "accepted" for r in audit),
            ))
    write_csv(args.output / "loss-summary.csv", summaries)
    if gaps:
        write_csv(args.output / "gap-audit.csv", gaps)
    json_write(args.output / "tracking.json", dict(schema_version=1, recordings=manifest))


if __name__ == "__main__":
    main()
