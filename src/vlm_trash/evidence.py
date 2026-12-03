"""Bounded frame extraction using decoded presentation timestamps, including VFR."""

import hashlib
import json
from pathlib import Path

from .contracts import Crop, EvidencePacket, Frame


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(
    video: Path,
    output: Path,
    case_id: str,
    start: float,
    end: float,
    count: int,
    crop: tuple[int, int, int, int] | None = None,
):
    import math

    import av

    if not all(math.isfinite(v) for v in (start, end)) or not 0 <= start < end:
        raise ValueError("require finite 0 <= start < end")
    if not 2 <= count <= 64:
        raise ValueError("frames must be between 2 and 64")
    if output.exists():
        raise FileExistsError("use a new output directory to preserve existing evidence")
    video = video.resolve(strict=True)
    selected = []
    # First available frame at/after each target. Record actual PTS, not target time.
    # Decode from start for correctness; seeking is a future performance optimization.
    targets = [start + (end - start) * i / count for i in range(count)]
    target_index = 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        origin = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("video frame has no PTS")
            timestamp = float(frame.pts * frame.time_base) - origin
            if timestamp > end:
                break
            if timestamp < targets[target_index]:
                continue
            if selected and timestamp <= selected[-1][0]:
                raise ValueError("non-monotonic presentation timestamps")
            image = frame.to_image()
            if crop is not None:
                box = Crop(
                    x1=crop[0],
                    y1=crop[1],
                    x2=crop[2],
                    y2=crop[3],
                    source_width=image.width,
                    source_height=image.height,
                )
                image = image.crop(crop)
            selected.append((timestamp, image))
            while target_index < count and targets[target_index] <= timestamp:
                target_index += 1
            if target_index == count:
                break
    if len(selected) < 2:
        raise ValueError("fewer than two distinct frames in interval; check duration and PTS")
    output.mkdir(parents=True)
    frames = []
    for index, (timestamp, image) in enumerate(selected):
        filename = f"frame_{index:03d}.png"
        image.save(output / filename)
        frames.append(
            Frame(
                id=f"f{index:03d}",
                path=filename,
                timestamp_sec=timestamp,
                sha256=sha256(output / filename),
            )
        )
    packet = EvidencePacket(
        case_id=case_id,
        source_video=str(video),
        source_sha256=sha256(video),
        start_sec=start,
        end_sec=end,
        frames=frames,
        crop=box if crop is not None else None,
    )
    (output / "packet.json").write_text(packet.model_dump_json(indent=2) + "\n")
    return packet


def load_packet(path: Path, *, verify_media: bool = False) -> EvidencePacket:
    packet = EvidencePacket.model_validate_json(path.read_text())
    if verify_media:
        for frame in packet.frames:
            image_path = (path.parent / frame.path).resolve(strict=True)
            if not image_path.is_relative_to(path.parent.resolve()):
                raise ValueError("frame path escapes evidence directory")
            if sha256(image_path) != frame.sha256:
                raise ValueError(f"frame hash mismatch: {frame.id}")
    return packet


def write_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: never silently overwrite a research run.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
