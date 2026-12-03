import json

import pytest

from tests.test_media import make_video
from vlm_trash.evaluation import (
    decoded_pts,
    load_cases,
    plan_windows,
    summarize,
    temporal_fields,
    wilson,
)


def case(total=60, start=31, point=31):
    return {
        "case_id": "7",
        "total_frames": total,
        "release_start_frame": start,
        "release_point_frame": point,
        "width": 2592,
        "height": 1944,
        "litter_diagonal_px": 30.0,
        "has_person_actor": False,
        "has_vehicle_actor": True,
    }


def test_plan_uses_decoded_pts_and_derives_pre_release_window():
    pts = [i / 10 for i in range(60)]
    plan = plan_windows(case(), pts)
    assert plan["release_point_sec"] == pytest.approx(3.1)
    full, pre = plan["windows"]
    assert full["uses_annotated_timing"] is False and full["end_sec"] > pts[-1]
    assert pre["label"] == "derived_negative" and pre["end_sec"] == pytest.approx(2.6)


def test_plan_skips_short_pre_release_and_rejects_frame_mismatch():
    pts = [i / 10 for i in range(60)]
    assert len(plan_windows(case(start=12, point=12), pts)["windows"]) == 1
    with pytest.raises(ValueError, match="decoded 59"):
        plan_windows(case(), pts[:-1])


def test_decoded_pts_matches_written_video(tmp_path):
    video = tmp_path / "v.mp4"
    make_video(video)
    assert decoded_pts(video) == pytest.approx([i / 10 for i in range(20)])


def test_load_cases_rejects_out_of_range_release(tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos/a.mp4").write_bytes(b"x")
    row = {
        "case_id": 1,
        "review_state": "reviewed",
        "source": {"local_link": "videos/a.mp4"},
        "reviewed_video_metadata": {"total_frames": 10, "width": 4, "height": 3},
        "event_annotation": {
            "event_label": "litter",
            "release_start_frame": 2,
            "release_point_frame": 3,
            "litter_bbox": {"diagonal": 5.0},
            "person_id": None,
            "vehicle_id": "vehicle_1",
        },
    }
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert load_cases(path)[0]["litter_diagonal_px"] == 5.0
    row["event_annotation"]["release_point_frame"] = 10
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="outside"):
        load_cases(path)


def item(run, label, verdict, cited=(), release=3.1, times=(0.0, 3.0, 5.0)):
    frames = [{"id": f"f{i:03d}", "timestamp_sec": t} for i, t in enumerate(times)]
    row = {
        **case(),
        "run": run,
        "label": label,
        "verdict": verdict,
        "frames": frames,
        "review": {"evidence_frame_ids": list(cited)} if verdict == "present" else None,
        "release_point_sec": release,
    }
    if label == "positive":
        row["temporal"] = temporal_fields(row)
    return row


def test_summary_keeps_errors_in_denominator_and_checks_citations():
    rows = [
        item("full", "positive", "present", cited=["f001"]),
        item("full", "positive", "present", cited=["f002"]),
        item("full", "positive", "error"),
        item("full", "positive", "uncertain", release=9.0),
        item("neg", "derived_negative", "present"),
        item("neg", "derived_negative", "absent"),
    ]
    report = summarize(rows)["runs"]
    full = report["full"]
    assert full["n"] == 4 and full["recall_present"]["count"] == 2
    assert full["recall_present"]["rate"] == 0.5
    assert full["present_with_citation_near_release"]["count"] == 1
    assert full["release_sampled"]["count"] == 3
    assert report["neg"]["false_present"]["rate"] == 0.5


def test_wilson_bounds():
    assert wilson(0, 0) is None
    low, high = wilson(29, 58)
    assert 0.37 < low < 0.5 < high < 0.63


def test_lenient_fields_flag_violations_without_repairing():
    from vlm_trash.evaluation import lenient_fields

    raw = json.dumps(
        {"verdict": "absent", "evidence_frame_ids": [], "observation": "", "plate": "ABC-1"}
    )
    out = lenient_fields(raw)
    assert out["lenient_verdict"] == "absent"
    assert set(out["violations"]) == {
        "plate_filled",
        "empty_observation",
        "definite_without_frames",
    }
    assert lenient_fields("not json")["lenient_verdict"] == "unparseable"
    assert lenient_fields(json.dumps({"verdict": "yes"}))["lenient_verdict"] == "unparseable"
