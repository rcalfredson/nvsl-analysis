import csv
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.build_hybrid_tracking_manifest import RELEASED, build, fingerprint
from src.utils.tracking_selection import file_identity, load_tracking_data


FIELDS = ("video", "companion", "fly", "frame", "decision", "backup_x", "backup_y",
          "timestamp", "start", "stop_exclusive")


@pytest.fixture
def proposal_batches(tmp_path):
    sources = {}
    for name in ("active", "zero"):
        video = tmp_path / f"{name}.avi"
        video.touch()
        data = video.with_suffix(".data")
        data.write_bytes(pickle.dumps({}))
        original = video.with_suffix(".trx")
        trx = {key: np.ones((1, 24)) for key in ("x", "y", "w", "h", "theta")}
        trx["ts"] = np.arange(24) / 8
        original.write_bytes(pickle.dumps(trx))
        source = {key: file_identity(path) for key, path in
                  (("video", video), ("trx", original), ("data", data))}
        if name == "active":
            for key in ("x", "y", "w", "h", "theta"):
                trx[key][0, 2:4] = np.nan
                trx[key][0, 5:21] = np.nan
        trx["tracking_metadata"] = {"source_recording": source.copy()}
        offline = tmp_path / f"{name}.classical.trx"
        offline.write_bytes(pickle.dumps(trx))
        source["offline"] = fingerprint(offline)
        sources[name] = source

    inventory = tmp_path / "trajectories.csv"
    with inventory.open("w", newline="") as stream:
        columns = ["video", "companion", "trajectory_index", "fly", "role",
                   "evaluated_frames", "no_trajectory", "exceeds_60_pct"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for name, source in sources.items():
            writer.writerow(dict(
                video=source["video"]["path"], companion=source["offline"]["path"],
                trajectory_index=0, fly=0, role="exp", evaluated_frames=24,
                no_trajectory=False, exceeds_60_pct=name == "active",
            ))

    def batch(name, ranges, rows, reverse=False):
        root = tmp_path / name
        jobs = []
        names = list(sources)
        for recording_id, key in enumerate(reversed(names) if reverse else names, start=1):
            recording_id = str(recording_id)
            source = sources[key]
            video, offline = source["video"]["path"], source["offline"]["path"]
            jobs.append(dict(id=recording_id, video=video, companion=source["offline"]))
            directory = root / "recordings" / recording_id
            directory.mkdir(parents=True)
            recording_rows = rows if key == "active" else []
            with (directory / "proposals.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                for frame, x, decision, start, stop in recording_rows:
                    writer.writerow(dict(
                        video=video, companion=offline, fly=0, frame=frame, decision=decision,
                        backup_x=x, backup_y=40, timestamp=frame / 8, start=start,
                        stop_exclusive=stop,
                    ))
            released = sum(row[2] == RELEASED for row in recording_rows)
            (directory / "summary.json").write_text(json.dumps(dict(
                id=recording_id, video=video, sources=source,
                slots={"0": dict(total_frames=24, offline_missing=18 if key == "active" else 0,
                                 released_for_evaluation=released)},
            )))
        (root / "plan.json").write_text(json.dumps(dict(inputs=dict(
            recordings=jobs, gap_range=ranges, inventory=fingerprint(inventory),
        ))))
        (root / "status.json").write_text(json.dumps(dict(
            recordings=2, complete=2, pending=0, failed=0, failures={},
            processed={RELEASED: sum(row[2] == RELEASED for row in rows)},
        )))
        return root

    return batch, sources


def test_disjoint_batches_and_zero_release_recording(tmp_path, proposal_batches):
    batch, sources = proposal_batches
    short = batch("short", [1, 15], [(2, 30, RELEASED, 2, 4), (3, 31, "held_motion", 2, 4),
                                    (4, 32, RELEASED, 4, 5), (25, 50, RELEASED, 25, 26)])
    long = batch("long", [16, 30], [(f, 100 + f, RELEASED, 5, 21) for f in range(5, 21)],
                 reverse=True)
    out = tmp_path / "combined"
    manifest, counts = build([short, long], out)
    assert counts["released_rows"] == 19
    assert counts["applied_centers"] == 17
    assert counts["not_released:held_motion"] == 1
    assert counts["skipped:classical_center_present"] == 1
    assert counts["skipped:unmatched_slot_or_frame"] == 1

    def unpickle(path):
        return pickle.loads(Path(path).read_bytes())

    for name, source in sources.items():
        opts = SimpleNamespace(tracking_variant="hybrid-centers", tracking_manifest=manifest,
                               tracking_hybrid_behavior=True)
        _, hybrid, selection = load_tracking_data(
            *(source[key]["path"] for key in ("video", "data", "trx")), opts, {}, unpickle,
        )
        assert selection["resolved_variant"] == "hybrid-centers"
        classical = unpickle(source["offline"]["path"])
        for field in ("x", "y", "w", "h", "theta", "ts"):
            np.testing.assert_array_equal(hybrid[field], classical[field])
        applied = np.flatnonzero(np.isfinite(hybrid["backup_x"][0])).tolist()
        assert applied == ([2, *range(5, 21)] if name == "active" else [])
    audit = json.loads((out / "audit.json").read_text())
    lengths = audit["original_gap_lengths"]["all_slots"]
    assert lengths["2"]["partially_restored_gaps"] == 1
    assert lengths["2"]["fully_restored_gaps"] == 0
    assert lengths["16"]["fully_restored_gaps"] == 1
    assert audit["denominators"]["manuscript_usable_slots"]["trajectories"] == 1
    assert audit["denominators"]["manuscript_usable_slots"]["within_batch_ranges"]["applied_centers"] == 0
    assert audit["strict_manifest_resolutions_verified"] == 4


def test_shared_proposals_and_conflicts(tmp_path, proposal_batches):
    batch, _ = proposal_batches
    first = batch("first", [1, 15], [(2, 30, RELEASED, 2, 4), (3, 31, RELEASED, 2, 4)])
    same = batch("same", [1, 15], [(2, 30, RELEASED, 2, 4)])
    out = tmp_path / "deduplicated"
    _, counts = build([first, same], out)
    assert counts["applied_centers"] == 2
    assert counts["duplicate_rows"] == 1
    assert json.loads((out / "proposal-issues.jsonl").read_text())["reason"] == "identical_overlap"

    conflict = batch("conflict", [1, 15], [(2, 42, RELEASED, 2, 4)])
    out = tmp_path / "conflicted"
    with pytest.raises(ValueError, match="conflicting_centers"):
        build([first, conflict], out)
    assert not (out / "tracking.json").exists()
    audit = json.loads((out / "audit.json").read_text())
    assert audit["proposal_counts"]["skipped:conflicting_centers"] == 2
    issue = json.loads((out / "proposal-issues.jsonl").read_text())
    assert issue["reason"] == "conflicting_centers"
    assert [p["center"] for p in issue["proposals"]] == [[30, 40], [42, 40]]


def test_rejects_mismatched_classical_provenance(tmp_path, proposal_batches):
    batch, _ = proposal_batches
    first = batch("first", [1, 15], [])
    second = batch("second", [16, 30], [])
    summary = second / "recordings/1/summary.json"
    content = json.loads(summary.read_text())
    content["sources"]["offline"]["sha256"] = "0" * 64
    summary.write_text(json.dumps(content))
    out = tmp_path / "mismatched"
    with pytest.raises(ValueError, match="offline identity differs"):
        build([first, second], out)
    assert not (out / "tracking.json").exists()
