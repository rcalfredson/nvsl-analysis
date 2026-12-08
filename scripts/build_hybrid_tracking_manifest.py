#!/usr/bin/env python3
"""Freeze center-only tracking companions from completed learned-gap batches."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import pickle

import numpy as np

from src.utils.tracking_selection import (
    file_identity, load_tracking_manifest, select_tracking, sha256, validate_backup_centers,
    validate_companion,
)

VARIANTS = ("classical-offline", "hybrid-centers")
RELEASED = "released_for_evaluation"
LENGTH_FIELDS = ("original_gaps", "original_missing_frames", "applied_centers",
                 "fully_restored_gaps", "partially_restored_gaps")


def write_json(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fingerprint(path):
    return dict(file_identity(path), sha256=sha256(path))


def read_attested_bytes(path):
    identity = file_identity(path)
    content = path.read_bytes()
    if identity != file_identity(path):
        raise ValueError(f"Input changed while reading: {path}")
    return content, dict(identity, sha256=hashlib.sha256(content).hexdigest())


def read_attested_json(path):
    content, identity = read_attested_bytes(path)
    return json.loads(content), identity


def check_identity(actual, expected, label):
    if any(actual[key] != expected[key] for key in ("path", "size_bytes", "mtime_ns")) or (
        "sha256" in expected and actual.get("sha256") != expected["sha256"]
    ):
        raise ValueError(f"{label} identity differs from batch provenance: {expected['path']}")


def canonical(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError(f"Expected an absolute path: {path}")
    return str(path.resolve())


@dataclass
class Batch:
    root: Path
    jobs: dict
    inventory: dict
    lengths: tuple
    provenance: dict


def load_batch(root):
    root = root.resolve(strict=True)
    plan, plan_identity = read_attested_json(root / "plan.json")
    status, status_identity = read_attested_json(root / "status.json")
    inputs = plan["inputs"]
    jobs = {}
    ids = set()
    for job in inputs["recordings"]:
        video, recording_id = canonical(job["video"]), job["id"]
        if (video in jobs or recording_id in ids or not recording_id
                or Path(recording_id).name != recording_id or recording_id in {".", ".."}):
            raise ValueError(f"Invalid or duplicate recording in {root}: {job}")
        jobs[video] = job
        ids.add(recording_id)
    if (not jobs or status["recordings"] != len(jobs) or status["complete"] != len(jobs)
            or status["failed"] or status["pending"] or status["failures"]):
        raise ValueError(f"Batch is incomplete: {root}")
    minimum, maximum = (inputs["gap_range"] if "gap_range" in inputs
                        else (1, inputs["policy"]["comparison_cap"]))
    if not 1 <= minimum <= maximum:
        raise ValueError(f"Invalid gap range in {root}: {minimum}, {maximum}")
    provenance = dict(path=str(root), plan=plan_identity, status=status_identity,
                      original_gap_length_range=[minimum, maximum],
                      source_released_rows=status["processed"].get(RELEASED, 0))
    return Batch(root, jobs, inputs["inventory"], (minimum, maximum), provenance)


def load_screen(batch, videos):
    path = Path(batch.inventory["path"])
    screen = defaultdict(dict)
    content, identity = read_attested_bytes(path)
    check_identity(identity, batch.inventory, "Classical loss screen")
    with io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            video = canonical(row["video"])
            if video not in videos:
                continue
            slot = int(row["trajectory_index"])
            if slot in screen[video] or canonical(row["companion"]) != batch.jobs[video]["companion"]["path"]:
                raise ValueError(f"Duplicate slot or wrong companion in loss screen: {video}, slot {slot}")
            flags = [row[name] for name in ("no_trajectory", "exceeds_60_pct")]
            if any(flag not in {"True", "False"} for flag in flags):
                raise ValueError(f"Invalid loss-screen flags: {video}, slot {slot}")
            screen[video][slot] = dict(
                fly=int(row["fly"]), role=row["role"], evaluated_frames=int(row["evaluated_frames"]),
                no_trajectory=flags[0] == "True", exceeds_60_pct=flags[1] == "True",
                manuscript_usable=flags == ["False", "False"],
            )
    return screen, identity


def load_recording(video, batches):
    records = []
    for batch in batches:
        job = batch.jobs[video]
        directory = batch.root / "recordings" / job["id"]
        summary, identity = read_attested_json(directory / "summary.json")
        if summary["id"] != job["id"] or canonical(summary["video"]) != video:
            raise ValueError(f"Recording summary does not match its plan: {identity['path']}")
        records.append((batch, job, summary, identity, directory / "proposals.csv"))

    video_path = Path(video)
    offline = Path(records[0][2]["sources"]["offline"]["path"])
    paths = dict(video=video_path, trx=video_path.with_suffix(".trx"),
                 data=video_path.with_suffix(".data"), offline=offline)
    classical_bytes, offline_identity = read_attested_bytes(offline)
    sources = {}
    for name, path in paths.items():
        expected = [summary["sources"][name] for _, _, summary, _, _ in records]
        if name == "offline":
            if any("sha256" not in source for source in expected):
                raise ValueError(f"Batch summary is missing a classical companion SHA-256: {path}")
            actual = offline_identity
        else:
            actual = (fingerprint(path) if any("sha256" in s for s in expected)
                      else file_identity(path))
        for source in expected:
            check_identity(actual, source, f"{video} {name}")
        sources[name] = actual
    for _, job, _, _, _ in records:
        check_identity(sources["offline"], job["companion"], f"{video} planned classical companion")

    trx = pickle.loads(classical_bytes, encoding="latin1")
    if any(key in trx for key in ("backup_x", "backup_y")):
        raise ValueError(f"Expected an unmodified classical companion: {offline}")
    with paths["trx"].open("rb") as stream:
        original = pickle.load(stream, encoding="latin1")
    validate_companion(trx, original, video=video, original_trx=paths["trx"], data_path=paths["data"])
    return trx, sources, records


def original_gaps(missing):
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    return edges[::2], edges[1::2]


def proposal_reason(row, video, offline, slot, frame, xy, trx, gaps, cache, lengths):
    if not row["video"] or not row["companion"]:
        return "malformed_released_row"
    if (cache[row["video"]] != video
            or cache[row["companion"]] != offline):
        return "unmatched_video_or_companion"
    if not (0 <= slot < trx["x"].shape[0] and 0 <= frame < trx["x"].shape[1]):
        return "unmatched_slot_or_frame"
    if not all(map(np.isfinite, xy)):
        return "nonfinite_backup_center"
    if float(row["timestamp"]) != trx["ts"][frame]:
        return "timestamp_mismatch"
    if not np.isnan(trx["x"][slot, frame]):
        return "classical_center_present"
    starts, stops = gaps[slot]
    gap = np.searchsorted(starts, frame, side="right") - 1
    start, stop = starts[gap], stops[gap]
    if (int(row["start"]), int(row["stop_exclusive"])) != (start, stop):
        return "original_gap_bounds_mismatch"
    if not lengths[0] <= stop - start <= lengths[1]:
        return "original_gap_outside_batch_range"
    return None


def collect_proposals(records, trx, sources, gaps, report):
    video, offline = (sources[name]["path"] for name in ("video", "offline"))
    candidates = defaultdict(list)
    batches = {}
    for batch, job, summary, summary_identity, path in records:
        # Resolve repeated paths once per file. Exact canonical strings are common.
        cache = {video: video, offline: offline}
        actual_slots = Counter()
        counts = Counter(released_rows=0, applied_centers=0, duplicate_rows=0)
        content, proposal_identity = read_attested_bytes(path)
        with io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"video", "companion", "fly", "frame", "decision", "backup_x", "backup_y",
                        "timestamp", "start", "stop_exclusive"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing proposal columns: {path}")
            for row in reader:
                if row["decision"] != RELEASED:
                    counts[f"not_released:{row['decision']}"] += 1
                    continue
                counts["released_rows"] += 1
                ref = dict(proposal_file=str(path), line=reader.line_num, batch=str(batch.root))
                try:
                    slot = int(row["fly"])
                    actual_slots[slot] += 1
                    frame = int(row["frame"])
                    xy = float(row["backup_x"]), float(row["backup_y"])
                    for key in ("video", "companion"):
                        raw = row[key]
                        if raw not in cache:
                            cache[raw] = canonical(raw) if raw and Path(raw).is_absolute() else None
                    reason = proposal_reason(row, video, offline, slot, frame, xy, trx, gaps,
                                             cache, batch.lengths)
                except (ValueError, TypeError):
                    reason = "malformed_released_row"
                if reason:
                    counts[f"skipped:{reason}"] += 1
                    report(reason, proposals=[dict(ref, row=row)])
                else:
                    candidates[slot, frame].append(dict(ref, center=xy))

        slot_totals = summary["slots"]
        if set(slot_totals) != {str(slot) for slot in range(len(gaps))}:
            raise ValueError(f"Source summary has wrong fly slots: {summary_identity['path']}")
        for slot, (starts, stops) in enumerate(gaps):
            totals = slot_totals[str(slot)]
            if (totals["total_frames"] != trx["x"].shape[1]
                    or totals["offline_missing"] != int((stops - starts).sum())):
                raise ValueError(f"Classical missing-frame counts disagree: {summary_identity['path']}, slot {slot}")
        expected = Counter({int(slot): totals.get(RELEASED, 0) for slot, totals in slot_totals.items()})
        if dict(+actual_slots) != dict(+expected):
            # Row-level details were written above even when the summary is inconsistent.
            report("released_slot_counts_mismatch", batch=str(batch.root),
                   expected=dict(expected), observed=dict(actual_slots))
            counts["release_count_mismatch"] = 1
        counts["summary_released_rows"] = sum(expected.values())
        batches[str(batch.root)] = dict(recording_id=job["id"], summary=summary_identity,
                                       proposals=proposal_identity, counts=counts,
                                       released_rows_by_slot=dict(sorted(actual_slots.items())))
    return candidates, batches


def apply_proposals(trx, candidates, batches, report):
    bx, by = (np.full(trx["x"].shape, np.nan) for _ in range(2))
    for (slot, frame), refs in candidates.items():
        center = refs[0]["center"]
        if any(ref["center"] != center for ref in refs[1:]):
            report("conflicting_centers", physical_slot=slot, frame=frame, proposals=refs)
            for ref in refs:
                batches[ref["batch"]]["counts"]["skipped:conflicting_centers"] += 1
            continue
        if len(refs) > 1:
            report("identical_overlap", physical_slot=slot, frame=frame, proposals=refs)
            for ref in refs[1:]:
                batches[ref["batch"]]["counts"]["duplicate_rows"] += 1
        bx[slot, frame], by[slot, frame] = center
        batches[refs[0]["batch"]]["counts"]["applied_centers"] += 1
    trx.update(backup_x=bx, backup_y=by)


def length_counts(starts, stops, applied):
    lengths = stops - starts
    cumulative = np.r_[0, np.cumsum(applied)]
    fills = cumulative[stops] - cumulative[starts]
    totals = defaultdict(Counter)
    pairs, counts = np.unique(np.column_stack((lengths, fills)), axis=0, return_counts=True)
    for (length, filled), count in zip(pairs, counts, strict=True):
        length, filled, count = int(length), int(filled), int(count)
        totals[length].update(
            original_gaps=count, original_missing_frames=length * count,
            applied_centers=filled * count, fully_restored_gaps=count * (filled == length),
            partially_restored_gaps=count * (0 < filled < length),
        )
    return totals


def write_recording(out, video, recording_id, batches, screen, length_table, issues):
    trx, sources, records = load_recording(video, batches)
    gaps = [original_gaps(np.isnan(row)) for row in trx["x"]]
    if set(screen) != set(range(len(gaps))):
        raise ValueError(f"Loss screen does not cover every classical fly slot for {video}")

    def report(reason, **detail):
        issues.write(json.dumps(dict(video=video, recording_id=recording_id, reason=reason,
                                     **detail), allow_nan=False) + "\n")

    candidates, proposal_sources = collect_proposals(records, trx, sources, gaps, report)
    apply_proposals(trx, candidates, proposal_sources, report)
    trx["tracking_metadata"]["neural_gap_fill"] = dict(
        classical_offline=sources["offline"], proposal_batches=[
            dict(batch=batch, **{key: item[key] for key in ("summary", "proposals")})
            for batch, item in proposal_sources.items()
        ], decision=RELEASED, center_source="proposals.csv backup_x and backup_y",
        added_centers=int(np.isfinite(trx["backup_x"]).sum()),
    )
    # The acquisition provenance and shape were checked before adding the overlay.
    validate_backup_centers(trx)
    hybrid = out / f"{recording_id}.hybrid.trx"
    with hybrid.open("xb") as stream:
        pickle.dump(trx, stream, protocol=4)

    fly_totals = {}
    for slot, (starts, stops) in enumerate(gaps):
        eligible = screen[slot]["manuscript_usable"]
        nframes = trx["x"].shape[1]
        counts = length_counts(starts, stops, np.isfinite(trx["backup_x"][slot]))
        for length, values in sorted(counts.items()):
            length_table.writerow(dict(
                recording_id=recording_id, video=video, physical_slot=slot,
                manuscript_usable=eligible, original_gap_length=length, **values,
            ))
        all_lengths, batch_lengths = Counter(), Counter()
        for length, values in counts.items():
            all_lengths.update(values)
            if any(batch.lengths[0] <= length <= batch.lengths[1] for batch in batches):
                batch_lengths.update(values)
        fly_totals[str(slot)] = dict(
            **screen[slot], total_frames=nframes,
            all_original_lengths={key: all_lengths[key] for key in LENGTH_FIELDS},
            within_batch_ranges={key: batch_lengths[key] for key in LENGTH_FIELDS},
        )
    variants = dict(zip(VARIANTS, (sources["offline"]["path"], hybrid.name), strict=True))
    counts = Counter()
    for item in proposal_sources.values():
        counts.update(item["counts"])
    applied = sum(item["all_original_lengths"]["applied_centers"] for item in fly_totals.values())
    if applied != counts["applied_centers"] or counts["released_rows"] != (
        applied + counts["duplicate_rows"] + sum(v for k, v in counts.items() if k.startswith("skipped:"))
    ):
        raise RuntimeError(f"Proposal reconciliation failed for {video}")
    audit = dict(recording_id=recording_id, classical_sources=sources, hybrid_sha256=sha256(hybrid),
                 proposals_by_batch=proposal_sources, proposal_counts=counts, slots=fly_totals)
    return variants, audit, counts


def verify_manifest(path, recordings):
    manifest = load_tracking_manifest(path)
    for video, variants in recordings.items():
        for variant in VARIANTS:
            actual = select_tracking(video, Path(video).with_suffix(".trx"), variant=variant,
                                     manifest=manifest, fallback=False)
            companion = (path.parent / variants[variant]).resolve(strict=True)
            if actual["resolved_variant"] != variant or actual["trajectory"]["path"] != str(companion):
                raise ValueError(f"Incorrect manifest resolution for {video}, {variant}")


def build(batch_paths, out, recording_ids=()):
    batches = [load_batch(path) for path in batch_paths]
    first = batches[0]
    if len({batch.root for batch in batches}) != len(batches):
        raise ValueError("Each batch may be supplied only once")
    for batch in batches[1:]:
        if batch.jobs.keys() != first.jobs.keys():
            raise ValueError(f"Recording roster differs from the first batch: {batch.root}")
        for video, job in batch.jobs.items():
            companion = job["companion"]
            expected = first.jobs[video]["companion"]
            if any(companion[key] != expected[key] for key in ("path", "size_bytes", "mtime_ns")):
                raise ValueError(f"Planned classical companion differs for {video}: {batch.root}")

    by_id = {job["id"]: video for video, job in first.jobs.items()}
    if set(recording_ids) - by_id.keys():
        raise ValueError(f"Unknown first-batch recording IDs: {sorted(set(recording_ids) - by_id.keys())}")
    selected = {video: recording_id for recording_id, video in by_id.items()
                if not recording_ids or recording_id in recording_ids}
    screen, inventory_identity = load_screen(first, selected)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest_entries, recording_audits = {}, {}
    proposal_counts = Counter()
    source_totals = {str(batch.root): Counter() for batch in batches}
    by_length = {name: defaultdict(Counter) for name in ("all_slots", "manuscript_usable_slots")}
    with (out / "gap-lengths-by-fly.csv").open("x", newline="") as stream, (
        out / "proposal-issues.jsonl"
    ).open("x") as issues:
        fields = ("recording_id", "video", "physical_slot", "manuscript_usable",
                  "original_gap_length", *LENGTH_FIELDS)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for video, recording_id in selected.items():
            variants, detail, counts = write_recording(
                out, video, recording_id, batches, screen[video], writer, issues,
            )
            manifest_entries[video] = variants
            recording_audits[video] = detail
            proposal_counts.update(counts)
            for batch, item in detail["proposals_by_batch"].items():
                source_totals[batch].update(item["counts"])

    # Aggregate the same rows that are delivered for per-fly review.
    with (out / "gap-lengths-by-fly.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            length = int(row["original_gap_length"])
            values = {key: int(row[key]) for key in LENGTH_FIELDS}
            by_length["all_slots"][length].update(values)
            if row["manuscript_usable"] == "True":
                by_length["manuscript_usable_slots"][length].update(values)

    slots = [slot for detail in recording_audits.values() for slot in detail["slots"].values()]
    denominators = {}
    for name, population in (
        ("all_slots", slots),
        ("manuscript_usable_slots", [slot for slot in slots if slot["manuscript_usable"]]),
    ):
        denominators[name] = dict(
            trajectories=len(population), fly_frames=sum(slot["total_frames"] for slot in population),
            loss_screen_evaluated_frames=sum(slot["evaluated_frames"] for slot in population),
            **{
                scope: {key: sum(slot[scope][key] for slot in population) for key in LENGTH_FIELDS}
                for scope in ("all_original_lengths", "within_batch_ranges")
            },
        )

    rejections = []
    if proposal_counts["skipped:conflicting_centers"]:
        rejections.append("conflicting_centers")
    if proposal_counts["release_count_mismatch"]:
        rejections.append("released_slot_counts_mismatch")
    if len(selected) == len(first.jobs):
        for batch in batches:
            counts = source_totals[str(batch.root)]
            if counts["released_rows"] != batch.provenance["source_released_rows"]:
                rejections.append(f"batch_status_release_count_mismatch: {batch.root}")

    manifest = out / "tracking.json"
    audit = dict(
        schema_version=1, source_batches=[batch.provenance for batch in batches],
        selected_recording_ids=list(selected.values()), recordings=len(selected),
        manuscript_usable_definition=(
            "Existing classical loss screen: physical trajectory_index with no_trajectory=False "
            "and exceeds_60_pct=False. This denominator precedes panel and paired-fly inclusion."
        ),
        gap_definition=(
            "Maximal contiguous runs of paired missing classical centers, including edge runs. "
            "Fully restored means every frame in the original run has a backup center. "
            "Within-batch denominators include every original run in the union of source length "
            "ranges, including runs with no eligible or released proposals."
        ),
        reconciliation=(
            "released_rows = applied_centers + duplicate_rows + skipped:* summed over reasons. "
            "Identical overlaps are credited to their first source in command-line order. "
            "not_released:* counts source decisions outside this equation."
        ),
        classical_loss_screen=inventory_identity, denominators=denominators,
        original_gap_lengths={name: dict(sorted(values.items())) for name, values in by_length.items()},
        proposal_counts=proposal_counts, proposal_counts_by_batch=source_totals,
        proposal_issues="proposal-issues.jsonl", gap_lengths_by_fly="gap-lengths-by-fly.csv",
        by_recording=recording_audits, build_rejections=rejections,
        strict_manifest_resolutions_verified=0,
    )
    if rejections:
        write_json(out / "audit.json", audit)
        raise ValueError(f"Manifest withheld ({', '.join(rejections)}). See {out / 'audit.json'}")

    pending = out / ".tracking.pending.json"
    write_json(pending, dict(schema_version=1, recordings=manifest_entries))
    try:
        verify_manifest(pending, manifest_entries)
        audit["strict_manifest_resolutions_verified"] = len(manifest_entries) * len(VARIANTS)
        audit["tracking_manifest_sha256"] = sha256(pending)
        write_json(out / "audit.json", audit)
        pending.rename(manifest)
    finally:
        pending.unlink(missing_ok=True)
    return manifest, proposal_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, action="append", required=True,
                        help="Completed proposal batch directory. Repeat for a combined build.")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory.")
    parser.add_argument("--recording-id", action="append", default=[],
                        help="First-batch recording ID for smoke testing. Repeat to select a subset.")
    args = parser.parse_args()
    try:
        manifest, counts = build(args.batch, args.out, args.recording_id)
    except (OSError, ValueError, KeyError, TypeError, pickle.UnpicklingError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"{manifest} ({counts['applied_centers']:,} applied centers)")


if __name__ == "__main__":
    main()
