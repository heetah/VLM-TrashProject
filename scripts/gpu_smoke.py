"""Explicit synthetic GPU smoke; never an event-accuracy benchmark.

Run with the GPU environment from the repository root. --prepare-only is CPU-only.
Each execution requires a new output directory and preserves logs and failure status.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from vlm_trash.evidence import prepare, sha256, write_json
from vlm_trash.models import MODELS


def synthetic_video(path: Path):
    import av
    from PIL import Image, ImageDraw

    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.width, stream.height = 320, 240
        stream.pix_fmt = "yuv420p"
        for index in range(4):
            image = Image.new("RGB", (320, 240), (190, 210, 230))
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 180, 319, 239), fill=(100, 110, 100))
            draw.rectangle((230, 140, 270, 180), fill=(40, 110, 50))
            draw.ellipse((80 + index * 5, 100, 100 + index * 5, 120), fill=(80, 60, 50))
            draw.rectangle((82 + index * 5, 120, 98 + index * 5, 179), fill=(40, 60, 120))
            frame = av.VideoFrame.from_image(image)
            frame.pts, frame.time_base = index, Fraction(1, 2)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def command_output(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except OSError as exc:
        return {"returncode": None, "stdout": "", "stderr": str(exc)}
    return {
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("models/hub"))
    parser.add_argument(
        "--weight-verification",
        type=Path,
        default=Path("outputs/qwen4b-download-verification.json"),
    )
    parser.add_argument("--max-pixels", type=int, default=65536)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.max_pixels <= 1048576 or not 1 <= args.max_new_tokens <= 2048:
        parser.error("pixel or generation budget out of bounds")
    # These choices apply to synthetic smoke only, not research dataset defaults.
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = root / "synthetic.mp4"
    synthetic_video(source)
    prepare(source, root / "packet", "synthetic-runtime-smoke", 0.0, 2.0, 2)
    packet = root / "packet/packet.json"
    command = [
        sys.executable,
        "-m",
        "vlm_trash.cli",
        "infer",
        str(packet),
        "--model",
        "qwen3-vl-4b",
        "--cache-dir",
        str(args.cache_dir.resolve()),
        "--max-pixels",
        str(args.max_pixels),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--output",
        str(root / "result.json"),
    ]
    packages = {}
    for package in ("torch", "torchvision", "transformers", "accelerate", "av", "pydantic"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    verification = None
    if args.weight_verification.is_file():
        document = json.loads(args.weight_verification.read_text())
        if document["revision"] != MODELS["qwen3-vl-4b"]["revision"]:
            raise ValueError("weight verification belongs to a different revision")
        verification = {
            "report_sha256": sha256(args.weight_verification),
            "previous_verification": document,
            "note": "Previously verified weights; not rehashed by smoke runner",
        }
    diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"])
    import hashlib

    manifest = {
        "schema_version": "1.0",
        "started_at": datetime.now(UTC).isoformat(),
        "scope": "synthetic runtime smoke only; no accuracy or production-readiness claim",
        "input_origin": "generated shapes, no real surveillance data or reviewed labels",
        "command": command,
        "cwd": str(Path.cwd()),
        "python": platform.python_version(),
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--short"]),
        "git_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "runner_sha256": sha256(Path(__file__)),
        "packages": packages,
        "source_sha256": sha256(source),
        "packet_sha256": sha256(packet),
        "model": MODELS["qwen3-vl-4b"],
        "weight_verification": verification,
        "gpu_inventory": command_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv",
            ]
        ),
        "environment_overrides": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        "seed": None,
        "determinism": "greedy generation; no bitwise guarantee",
        "split": "synthetic smoke; not a development or test benchmark split",
        "prepare_only": args.prepare_only,
    }
    write_json(root / "manifest.json", manifest)
    if args.prepare_only:
        print(root / "manifest.json")
        return
    started = time.perf_counter()
    env = os.environ.copy() | manifest["environment_overrides"]
    with (root / "stdout.log").open("w") as stdout, (root / "stderr.log").open("w") as stderr:
        process = subprocess.run(command, env=env, stdout=stdout, stderr=stderr)
    result_path = root / "result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else None
    succeeded = process.returncode == 0 and result is not None and result.get("status") == "valid"
    write_json(
        root / "execution.json",
        {
            "finished_at": datetime.now(UTC).isoformat(),
            "returncode": process.returncode,
            "wall_seconds": time.perf_counter() - started,
            "status": "smoke_pass" if succeeded else "smoke_failed",
            "output_status": result.get("status") if result else "missing_result",
            "accuracy_evaluated": False,
        },
    )
    print(root / "execution.json")
    if not succeeded:
        raise SystemExit(process.returncode or 1)


if __name__ == "__main__":
    main()
