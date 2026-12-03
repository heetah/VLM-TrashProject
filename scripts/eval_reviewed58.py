"""Explicit GPU evaluation of the pinned VLM on the human-reviewed litter cases.

Run with the GPU environment from the repository root. Each execution needs a new output
directory. Every window stays in the denominator: preparation errors, CUDA failures and
invalid model output are scored as such, never dropped. --prepare-only is CPU-only.

Runs are CONDITION@MAX_PIXELS. Conditions:
  full_clip       whole source clip, uniform PTS sampling, no annotated timing (positive)
  pre_release     clip start to (annotated release start - margin): derived negative,
                  not independently reviewed for absence of other events
  event_full      annotated release +/- 2 s, full frame (oracle timing, positive)
  event_roi       same window, original-pixel crop around annotated thrower and litter
                  (oracle timing and location, positive)
  pre_event_full  same-length window ending before release start (derived negative)
  pre_event_roi   same window and crop as event_roi (derived negative)
"""

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

from vlm_trash.evaluation import (
    CONDITIONS,
    PRE_RELEASE_MARGIN_SEC,
    PRE_RELEASE_MIN_SEC,
    decoded_pts,
    lenient_fields,
    load_cases,
    plan_windows,
    summarize,
    temporal_fields,
)
from vlm_trash.evidence import load_packet, prepare, sha256, write_json
from vlm_trash.models import MODELS

DEFAULT_RUNS = "full_clip@262144,pre_release@262144,full_clip@1048576"
CASE_FIELDS = (
    "case_id",
    "width",
    "height",
    "litter_diagonal_px",
    "has_person_actor",
    "has_vehicle_actor",
)


def log(message: str):
    print(f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}", flush=True)


def parse_runs(text: str) -> list[tuple[str, int]]:
    runs = []
    for spec in text.split(","):
        condition, _, pixels = spec.partition("@")
        if condition not in CONDITIONS or not pixels.isdigit():
            raise ValueError(f"bad run spec: {spec}")
        runs.append((condition, int(pixels)))
    return runs


def markdown(summary: dict, manifest: dict) -> str:
    lines = [
        "# Reviewed-58 VLM evaluation",
        "",
        f"- model: `{manifest['model']['repo_id']}` @ `{manifest['model']['revision']}`",
        f"- git: `{manifest['git_commit']}` dirty={manifest['git_dirty']}",
        f"- frames per window: {manifest['frames']}; prompt {manifest['prompt_version']} "
        f"sha256 `{manifest['prompt_sha256']}`",
        f"- temporal tolerance: ±{summary['temporal_tolerance_sec']} s",
        "",
        "Strict verdicts (schema-valid reviews only):",
        "",
        "| run | n | present | absent | uncertain | invalid | error | key rate (95% Wilson) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run, e in summary["runs"].items():
        v = e["verdicts"]
        key = e.get("recall_present") or e.get("false_present")
        name = "recall" if "recall_present" in e else "false-present"
        lines.append(
            f"| {run} | {e['n']} | {v.get('present', 0)} | {v.get('absent', 0)} | "
            f"{v.get('uncertain', 0)} | {v.get('invalid_output', 0)} | {v.get('error', 0)} | "
            f"{name} {key['rate']} {key['wilson95']} |"
        )
    lines += [
        "",
        "Lenient diagnostic (verdict field of parseable JSON; not a valid review):",
        "",
        "| run | present | absent | uncertain | unparseable | present rate | violations |",
        "|---|---|---|---|---|---|---|",
    ]
    for run, e in summary["runs"].items():
        d = e["lenient_diagnostic"]
        v = d["verdicts"]
        lines.append(
            f"| {run} | {v.get('present', 0)} | {v.get('absent', 0)} | {v.get('uncertain', 0)} | "
            f"{v.get('unparseable', 0)} | {d['present']['rate']} {d['present']['wilson95']} | "
            f"{d['violations']} |"
        )
    lines += ["", "Full metrics, strata and temporal checks: `summary.json`."]
    return "\n".join(lines) + "\n"


def find_packet(sources: list[Path], case: dict, window: dict) -> Path | None:
    for source in sources:
        path = source / "packets" / window["condition"] / f"case_{case['case_id']}" / "packet.json"
        if path.exists():
            return path.resolve()
    return None


def verify_reused(path: Path, case: dict, window: dict, frames: int):
    """A reused packet must be the same evidence the planner would have produced now."""
    packet = load_packet(path, verify_media=True)
    crop = window.get("crop")
    packet_crop = packet.crop
    expected = (
        packet.case_id == f"{case['case_id']}:{window['condition']}",
        abs(packet.start_sec - window["start_sec"]) < 1e-9,
        abs(packet.end_sec - window["end_sec"]) < 1e-9,
        len(packet.frames) <= frames,
        (packet_crop is None and crop is None)
        or (
            packet_crop is not None
            and crop is not None
            and (packet_crop.x1, packet_crop.y1, packet_crop.x2, packet_crop.y2) == tuple(crop)
        ),
        packet.source_sha256 == sha256(case["video"]),
    )
    if not all(expected):
        raise ValueError(f"reused packet does not match planned window: {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("data/reviewed_58/cases_58.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", default="models/hub")
    parser.add_argument("--model", choices=MODELS, default="qwen3-vl-4b")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--runs", default=DEFAULT_RUNS)
    parser.add_argument("--case-ids", help="comma-separated subset, for smoke runs only")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prompt", choices=("v1", "v2"), default="v1")
    parser.add_argument(
        "--packets-from",
        type=Path,
        action="append",
        default=[],
        help="earlier run directory whose packets/<condition>/case_<id> are reused after "
        "hash, window and crop verification",
    )
    args = parser.parse_args()
    runs = parse_runs(args.runs)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cases = load_cases(args.cases)
    if args.case_ids:
        wanted = set(args.case_ids.split(","))
        cases = [c for c in cases if c["case_id"] in wanted]
        if len(cases) != len(wanted):
            parser.error("unknown case id in --case-ids")

    # 1. Plan windows and prepare evidence packets (CPU). Failures are kept as errors.
    conditions = sorted({c for c, _ in runs})
    windows, plan_rows = [], []
    for case in cases:
        try:
            plan = plan_windows(case, decoded_pts(case["video"]))
        except Exception as exc:  # noqa: BLE001 - recorded, case stays in denominator
            plan_rows.append({"case_id": case["case_id"], "error": repr(exc)})
            for condition in conditions:
                windows.append({"case": case, "condition": condition, "error": repr(exc)})
            continue
        plan_rows.append({"case_id": case["case_id"], **plan})
        for window in plan["windows"]:
            if window["condition"] not in conditions:
                continue
            folder = root / "packets" / window["condition"] / f"case_{case['case_id']}"
            entry = {"case": case, "plan": plan, **window, "packet": folder / "packet.json"}
            reused = find_packet(args.packets_from, case, window)
            if reused is not None:
                try:
                    verify_reused(reused, case, window, args.frames)
                    entry["packet"] = reused
                except Exception as exc:  # noqa: BLE001 - mismatch is an error, not a fallback
                    entry["error"] = f"reused packet rejected: {exc!r}"
                windows.append(entry)
                log(f"reused case {case['case_id']} {window['condition']}")
                continue
            try:
                prepare(
                    case["video"],
                    folder,
                    f"{case['case_id']}:{window['condition']}",
                    window["start_sec"],
                    window["end_sec"],
                    args.frames,
                    crop=window.get("crop"),
                )
            except Exception as exc:  # noqa: BLE001
                entry["error"] = repr(exc)
            windows.append(entry)
            log(f"prepared case {case['case_id']} {window['condition']}")
    write_json(root / "plan.json", {"cases": plan_rows})

    from vlm_trash.inference import PROMPTS

    prompt = PROMPTS[args.prompt]

    manifest = {
        "schema_version": "1.0",
        "started_at": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "python": platform.python_version(),
        "cases_path": str(args.cases),
        "cases_sha256": sha256(args.cases),
        "case_count": len(cases),
        "runs": [f"{c}@{p}" for c, p in runs],
        "frames": args.frames,
        "max_new_tokens": args.max_new_tokens,
        "pre_release_margin_sec": PRE_RELEASE_MARGIN_SEC,
        "pre_release_min_sec": PRE_RELEASE_MIN_SEC,
        "model": MODELS[args.model],
        "prompt_version": args.prompt,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "packets_from": [str(p.resolve()) for p in args.packets_from],
        "packets_reused": sum(
            str(w.get("packet", "")).startswith(str(root)) is False
            for w in windows
            if "error" not in w
        ),
        "evaluation_sha256": sha256(Path(__file__)),
    }
    if args.prepare_only:
        write_json(root / "manifest.json", manifest)
        log(f"prepared {len(windows)} windows; prepare-only, no model loaded")
        return

    # 2. Load the model once, review each (run, window).
    from vlm_trash.inference import environment, git_state, load_model, review_packet

    manifest.update(git_state())
    processor, model, identity, load_seconds = load_model(args.model, args.cache_dir)
    manifest["model_load_seconds"] = load_seconds
    manifest["runtime"] = environment()
    log(f"model loaded in {load_seconds:.1f}s")
    items = []
    for condition, pixels in runs:
        run = f"{condition}@{pixels}"
        for w in (w for w in windows if w["condition"] == condition):
            case = w["case"]
            item = {k: case[k] for k in CASE_FIELDS}
            label = CONDITIONS[condition]
            item.update({"run": run, "condition": condition, "label": label})
            record = {"run": run, "case_id": case["case_id"], "status": "error"}
            if "error" not in w:
                started = time.perf_counter()
                try:
                    reviewed = review_packet(
                        processor, model, w["packet"], args.max_new_tokens, pixels, prompt
                    )
                    packet = reviewed.pop("packet")
                    record.update(reviewed, packet=packet.model_dump())
                except Exception as exc:  # noqa: BLE001 - CUDA OOM etc. stay in scoring
                    import torch

                    torch.cuda.empty_cache()
                    record["error"] = repr(exc)
                    record["traceback"] = traceback.format_exc()
                record["wall_seconds"] = time.perf_counter() - started
            else:
                record["error"] = w["error"]
            if record["status"] == "valid":
                item["verdict"] = record["review"]["verdict"]
            else:
                item["verdict"] = record["status"]
            item.update(lenient_fields(record.get("raw_output")))
            frames = load_packet(w["packet"]).frames if "error" not in w else []
            item["frames"] = [f.model_dump() for f in frames]
            item["review"] = record.get("review")
            if label == "positive":
                item["release_point_sec"] = w["plan"]["release_point_sec"] if frames else None
                item["temporal"] = (
                    temporal_fields(item)
                    if frames
                    else {
                        "nearest_sampled_frame_sec": None,
                        "release_sampled": False,
                        "cited_near_release": False,
                    }
                )
            record["window"] = {
                k: w.get(k)
                for k in (
                    "start_sec",
                    "end_sec",
                    "uses_annotated_timing",
                    "uses_annotated_location",
                    "crop",
                )
            }
            write_json(root / "results" / run / f"case_{case['case_id']}.json", record)
            items.append(item)
            log(f"{run} case {case['case_id']}: {item['verdict']}")

    summary = summarize(items)
    manifest["completed_at"] = datetime.now(UTC).isoformat()
    write_json(root / "manifest.json", manifest)
    write_json(root / "summary.json", summary)
    with (root / "items.jsonl").open("x", encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    (root / "summary.md").write_text(markdown(summary, manifest), encoding="utf-8")
    log(f"done: {root / 'summary.md'}")


if __name__ == "__main__":
    main()
