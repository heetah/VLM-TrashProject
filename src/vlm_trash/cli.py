import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

from .evidence import load_packet, prepare
from .models import MODELS, download_model


def main():
    parser = argparse.ArgumentParser(description="Offline VLM research utilities")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    download = commands.add_parser("download")
    download.add_argument("--model", choices=MODELS, default="qwen3-vl-4b")
    download.add_argument("--cache-dir")
    download.add_argument("--execute", action="store_true", help="Actually download weights")
    prep = commands.add_parser("prepare")
    prep.add_argument("--video", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--case-id", required=True)
    prep.add_argument("--start", type=float, required=True)
    prep.add_argument("--end", type=float, required=True)
    prep.add_argument("--frames", type=int, default=16)
    validate = commands.add_parser("validate")
    validate.add_argument("packet", type=Path)
    infer = commands.add_parser("infer")
    infer.add_argument("packet", type=Path)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--model", choices=MODELS, default="qwen3-vl-4b")
    infer.add_argument("--max-new-tokens", type=int, default=512)
    infer.add_argument("--max-pixels", type=int, default=262144)
    infer.add_argument("--cache-dir")
    args = parser.parse_args()
    if args.command == "doctor":
        result = {"python": platform.python_version(), "packages": {}}
        for package in ("torch", "torchvision", "transformers", "pydantic", "av"):
            try:
                result["packages"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                result["packages"][package] = None
        if result["packages"]["torch"]:
            import torch

            result["cuda_available"] = torch.cuda.is_available()
            result["cuda_build"] = torch.version.cuda
            if torch.cuda.is_available():
                result["gpu"] = torch.cuda.get_device_name()
                result["capability"] = torch.cuda.get_device_capability()
                result["compiled_arches"] = torch.cuda.get_arch_list()
                # Execute a small kernel, not just a device enumeration.
                result["cuda_smoke"] = float(torch.ones(4, device="cuda").sum().item()) == 4
        print(json.dumps(result, indent=2))
    elif args.command == "download":
        print(json.dumps(MODELS[args.model], indent=2))
        if args.execute:
            print(download_model(args.model, args.cache_dir))
        else:
            print("Plan only. Add --execute to download the pinned snapshot.")
    elif args.command == "prepare":
        packet = prepare(args.video, args.output, args.case_id, args.start, args.end, args.frames)
        print(f"Prepared {len(packet.frames)} frames: {args.output / 'packet.json'}")
    elif args.command == "validate":
        packet = load_packet(args.packet, verify_media=True)
        print(f"Validated {packet.case_id}: {len(packet.frames)} frames")
    else:
        from .inference import run

        result = run(
            args.packet,
            args.output,
            args.model,
            args.max_new_tokens,
            args.max_pixels,
            args.cache_dir,
        )
        print(result["status"])
        if result["status"] != "valid":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
