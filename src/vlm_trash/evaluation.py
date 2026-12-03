"""Reviewed-case evaluation planning and scoring, independent of model and GPU libraries.

Ground truth comes from the human-reviewed case manifest. Model answers are never truth.
Windows that use annotated timing are labelled as such; the blind condition uses none.
"""

import json
import math
from collections import Counter
from pathlib import Path

PRE_RELEASE_MARGIN_SEC = 0.5
PRE_RELEASE_MIN_SEC = 1.0
TEMPORAL_TOLERANCE_SEC = 1.0
EVENT_HALF_WINDOW_SEC = 2.0
ROI_PAD_FRACTION = 0.5
ROI_MIN_SIDE_PX = 640

CONDITIONS = {
    "full_clip": "positive",
    "pre_release": "derived_negative",
    "event_full": "positive",
    "event_roi": "positive",
    "pre_event_full": "derived_negative",
    "pre_event_roi": "derived_negative",
}


def load_cases(path: Path) -> list[dict]:
    """Read the reviewed-58 JSONL into the small set of fields the evaluation needs."""
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        event, meta = row["event_annotation"], row["reviewed_video_metadata"]
        if row["review_state"] != "reviewed" or event["event_label"] != "litter":
            raise ValueError(f"case {row['case_id']} is not a reviewed litter event")
        total = meta["total_frames"]
        frames = [event["release_start_frame"], event["release_point_frame"]]
        if any(not 0 <= f < total for f in frames) or frames[0] > frames[1]:
            raise ValueError(f"case {row['case_id']} release frames outside the video")
        bbox = event.get("litter_bbox") or {}
        actors = {a["actor_id"]: a for a in row["actor_annotations"]}
        # The person releases the object when annotated; otherwise the vehicle is the thrower.
        thrower = actors.get(event["person_id"]) or actors.get(event["vehicle_id"])
        cases.append(
            {
                "case_id": str(row["case_id"]),
                "video": (path.parent / row["source"]["local_link"]).resolve(strict=True),
                "total_frames": total,
                "width": meta["width"],
                "height": meta["height"],
                "release_start_frame": event["release_start_frame"],
                "release_point_frame": event["release_point_frame"],
                "litter_diagonal_px": bbox.get("diagonal"),
                "has_person_actor": event["person_id"] is not None,
                "has_vehicle_actor": event["vehicle_id"] is not None,
                "thrower_box": box_of(thrower["bbox"]) if thrower else None,
                "litter_box": box_of(bbox) if bbox else None,
                "release_xy": (event.get("release_x"), event.get("release_y")),
            }
        )
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("duplicate case IDs")
    return cases


def box_of(b: dict) -> tuple[float, float, float, float]:
    return (b["x1"], b["y1"], b["x2"], b["y2"])


def roi_box(case: dict) -> tuple[int, int, int, int] | None:
    """Thrower box united with the litter box (or release point), padded, at least
    ROI_MIN_SIDE_PX per side, clamped to the frame. Uses annotations: oracle location."""
    boxes = [b for b in (case["thrower_box"], case["litter_box"]) if b]
    x, y = case["release_xy"]
    if x is not None and y is not None:
        boxes.append((x, y, x, y))
    if not boxes:
        return None
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    pad = ROI_PAD_FRACTION * max(x2 - x1, y2 - y1)
    x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    W, H = case["width"], case["height"]

    def grow(lo, hi, limit):
        side = min(max(hi - lo, ROI_MIN_SIDE_PX), limit)
        centre = (lo + hi) / 2
        lo = min(max(centre - side / 2, 0), limit - side)
        return int(round(lo)), int(round(lo + side))

    x1, x2 = grow(x1, x2, W)
    y1, y2 = grow(y1, y2, H)
    return x1, y1, x2, y2


def plan_event_windows(case: dict, plan: dict, clip_end: float) -> list[dict]:
    """Oracle-timed windows: release ±EVENT_HALF_WINDOW_SEC and a same-length window ending
    PRE_RELEASE_MARGIN_SEC before the release starts. Full frame and ROI variants share times."""
    point, start = plan["release_point_sec"], plan["release_start_sec"]
    event = (max(0.0, point - EVENT_HALF_WINDOW_SEC), min(clip_end, point + EVENT_HALF_WINDOW_SEC))
    pre_end = start - PRE_RELEASE_MARGIN_SEC
    pre = (pre_end - 2 * EVENT_HALF_WINDOW_SEC, pre_end)
    crop = roi_box(case)
    windows = []
    for name, (lo, hi), label in (("event", event, "positive"), ("pre_event", pre, None)):
        if lo < 0:
            continue
        for variant, box in (("full", None), ("roi", crop)):
            if variant == "roi" and box is None:
                continue
            windows.append(
                {
                    "condition": f"{name}_{variant}",
                    "label": label or "derived_negative",
                    "uses_annotated_timing": True,
                    "uses_annotated_location": variant == "roi",
                    "start_sec": lo,
                    "end_sec": hi,
                    "crop": box,
                }
            )
    return windows


def decoded_pts(video: Path) -> list[float]:
    """Presentation timestamps of every decoded frame, relative to stream start."""
    import av

    times = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        origin = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("video frame has no PTS")
            times.append(float(frame.pts * frame.time_base) - origin)
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("non-monotonic presentation timestamps")
    return times


def plan_windows(case: dict, pts: list[float]) -> dict:
    """Map annotated frame indices to decoded PTS and define evaluation windows.

    Annotated frame indices are treated as 0-based decode order of the source video; the
    source audit found matching frame counts. Returns timing plus a list of windows.
    """
    if len(pts) != case["total_frames"]:
        raise ValueError(
            f"case {case['case_id']}: decoded {len(pts)} frames, reviewed {case['total_frames']}"
        )
    release_start = pts[case["release_start_frame"]]
    release_point = pts[case["release_point_frame"]]
    frame_step = (pts[-1] - pts[0]) / max(len(pts) - 1, 1)
    # end is exclusive of any later frame; add a sub-frame epsilon so the last frame is usable.
    end = pts[-1] + frame_step / 2
    windows = [
        {
            "condition": "full_clip",
            "label": "positive",
            "uses_annotated_timing": False,
            "uses_annotated_location": False,
            "start_sec": 0.0,
            "end_sec": end,
        }
    ]
    pre_end = release_start - PRE_RELEASE_MARGIN_SEC
    if pre_end >= PRE_RELEASE_MIN_SEC:
        windows.append(
            {
                "condition": "pre_release",
                "label": "derived_negative",
                "uses_annotated_timing": True,
                "uses_annotated_location": False,
                "start_sec": 0.0,
                "end_sec": pre_end,
            }
        )
    windows += plan_event_windows(
        case, {"release_point_sec": release_point, "release_start_sec": release_start}, end
    )
    return {
        "release_start_sec": release_start,
        "release_point_sec": release_point,
        "frame_step_sec": frame_step,
        "windows": windows,
    }


def wilson(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def rate(successes: int, n: int) -> dict:
    return {
        "count": successes,
        "n": n,
        "rate": round(successes / n, 4) if n else None,
        "wilson95": wilson(successes, n),
    }


def lenient_fields(raw: str | None) -> dict:
    """Diagnostic only: the verdict field of parseable JSON, plus contract violations.

    This never becomes a valid review or a strict metric; it separates "the model could not
    follow the contract" from "the model saw no littering".
    """
    try:
        value = json.loads(raw) if raw else None
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, dict):
        return {"lenient_verdict": "unparseable", "violations": ["not_json_object"]}
    verdict = value.get("verdict")
    violations = []
    if verdict not in ("present", "absent", "uncertain"):
        verdict = "unparseable"
        violations.append("bad_verdict")
    for field in ("actor_id", "vehicle_id", "plate"):
        if value.get(field) not in (None, ""):
            violations.append(f"{field}_filled")
    if not str(value.get("observation") or "").strip():
        violations.append("empty_observation")
    if verdict in ("present", "absent") and not value.get("evidence_frame_ids"):
        violations.append("definite_without_frames")
    return {"lenient_verdict": verdict, "violations": violations}


def temporal_fields(item: dict) -> dict:
    """Whether sampled / cited frames lie near the annotated release (positives only)."""
    frames = {f["id"]: f["timestamp_sec"] for f in item["frames"]}
    target = item["release_point_sec"]
    nearest = min(abs(t - target) for t in frames.values())
    review = item.get("review") or {}
    cited = [frames[i] for i in review.get("evidence_frame_ids", []) if i in frames]
    return {
        "nearest_sampled_frame_sec": round(nearest, 4),
        "release_sampled": nearest <= TEMPORAL_TOLERANCE_SEC,
        "cited_near_release": any(abs(t - target) <= TEMPORAL_TOLERANCE_SEC for t in cited),
    }


def summarize(items: list[dict]) -> dict:
    """Score per-window results. Errors and invalid outputs stay in every denominator."""
    by_run = {}
    for item in items:
        by_run.setdefault(item["run"], []).append(item)
    report = {"temporal_tolerance_sec": TEMPORAL_TOLERANCE_SEC, "runs": {}}
    for run, rows in sorted(by_run.items()):
        verdicts = Counter(r["verdict"] for r in rows)
        n = len(rows)
        entry = {"n": n, "verdicts": dict(sorted(verdicts.items()))}
        positive = rows[0]["label"] == "positive"
        present = verdicts.get("present", 0)
        definite = verdicts.get("present", 0) + verdicts.get("absent", 0)
        entry["coverage"] = rate(definite, n)
        if positive:
            entry["recall_present"] = rate(present, n)
            entry["miss_absent"] = rate(verdicts.get("absent", 0), n)
            entry["recall_among_definite"] = rate(present, definite)
            sampled = [r for r in rows if r["temporal"]["release_sampled"]]
            unsampled = [r for r in rows if not r["temporal"]["release_sampled"]]
            hits = [r for r in rows if r["verdict"] == "present"]
            entry["release_sampled"] = rate(len(sampled), n)
            entry["recall_when_release_sampled"] = rate(
                sum(r["verdict"] == "present" for r in sampled), len(sampled)
            )
            entry["recall_when_release_not_sampled"] = rate(
                sum(r["verdict"] == "present" for r in unsampled), len(unsampled)
            )
            entry["present_with_citation_near_release"] = rate(
                sum(r["temporal"]["cited_near_release"] for r in hits), len(hits)
            )
            entry["strata"] = strata(rows)
        else:
            entry["false_present"] = rate(present, n)
            entry["specificity_absent"] = rate(verdicts.get("absent", 0), n)
        lenient = Counter(r.get("lenient_verdict", "unparseable") for r in rows)
        entry["lenient_diagnostic"] = {
            "verdicts": dict(sorted(lenient.items())),
            "present": rate(lenient.get("present", 0), n),
            "violations": dict(
                sorted(Counter(v for r in rows for v in r.get("violations", [])).items())
            ),
        }
        report["runs"][run] = entry
    return report


def strata(rows: list[dict]) -> dict:
    def size(r):
        d = r.get("litter_diagonal_px")
        if d is None:
            return "unknown"
        return "<40px" if d < 40 else ("40-60px" if d < 60 else ">=60px")

    groups = {
        "litter_size": size,
        "resolution": lambda r: f"{r['width']}x{r['height']}",
        "person_actor": lambda r: "person" if r["has_person_actor"] else "vehicle_only",
    }
    out = {}
    for name, key in groups.items():
        buckets = {}
        for r in rows:
            buckets.setdefault(key(r), []).append(r)
        out[name] = {
            k: rate(sum(r["verdict"] == "present" for r in v), len(v))
            for k, v in sorted(buckets.items())
        }
    return out
