import json
import os
import subprocess
import sys
from pathlib import Path

from vlm_trash.evidence import load_packet

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_smoke_preparation_needs_no_model_or_gpu(tmp_path):
    output = tmp_path / "smoke"
    command = [
        sys.executable,
        str(ROOT / "scripts/gpu_smoke.py"),
        "--output",
        str(output),
        "--prepare-only",
        "--cache-dir",
        str(tmp_path / "missing-model-cache"),
        "--weight-verification",
        str(tmp_path / "missing-report.json"),
    ]
    env = os.environ.copy() | {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    completed = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["prepare_only"] and manifest["weight_verification"] is None
    assert "no accuracy" in manifest["scope"]
    assert manifest["environment_overrides"]["HF_HUB_OFFLINE"] == "1"
    assert len(load_packet(output / "packet/packet.json", verify_media=True).frames) == 2
    assert not (output / "execution.json").exists()
    assert not (tmp_path / "missing-model-cache").exists()
    repeated = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert json.loads((output / "manifest.json").read_text()) == manifest
