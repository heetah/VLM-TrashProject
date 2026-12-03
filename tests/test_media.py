from fractions import Fraction

import av
import pytest
from PIL import Image

from vlm_trash.evidence import load_packet, prepare
from vlm_trash.inference import build_content


def make_video(path, timestamps=None):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i, pts in enumerate(timestamps if timestamps is not None else range(20)):
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), (i * 10, 0, 0)))
            frame.pts = pts
            frame.time_base = Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_real_decode_hashes_and_prompt_order(tmp_path):
    video = tmp_path / "source.mp4"
    make_video(video)
    folder = tmp_path / "evidence"
    packet = prepare(video, folder, "synthetic", 0.2, 1.6, 4)
    assert len(packet.frames) == 4
    manifest = folder / "packet.json"
    assert load_packet(manifest, verify_media=True) == packet
    content = build_content(packet, manifest)
    assert sum(item["type"] == "image" for item in content) == 4
    assert "f000" in content[1]["text"]
    with pytest.raises(FileExistsError):
        prepare(video, folder, "synthetic", 0.2, 1.6, 4)
    (folder / packet.frames[0].path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_packet(manifest, verify_media=True)


def test_empty_interval_and_bad_budget(tmp_path):
    video = tmp_path / "source.mp4"
    make_video(video)
    with pytest.raises(ValueError, match="fewer than two"):
        prepare(video, tmp_path / "missing", "synthetic", 10.0, 11.0, 4)
    assert not (tmp_path / "missing").exists()
    with pytest.raises(ValueError, match="frames must"):
        prepare(video, tmp_path / "bad", "synthetic", 0.0, 1.0, 200)


def test_variable_frame_intervals_preserve_actual_pts(tmp_path):
    video = tmp_path / "vfr.mp4"
    make_video(video, [0, 1, 2, 7, 8, 14, 18])
    packet = prepare(video, tmp_path / "vfr", "synthetic-vfr", 0.0, 1.8, 4)
    # Targets 0, .45, .90, 1.35 map to existing frames; missed targets don't duplicate frames.
    assert [f.timestamp_sec for f in packet.frames] == pytest.approx([0.0, 0.7, 1.4])


def test_crop_is_recorded_and_applied(tmp_path):
    video = tmp_path / "source.mp4"
    make_video(video)
    packet = prepare(video, tmp_path / "roi", "synthetic", 0.0, 1.0, 2, crop=(8, 16, 40, 48))
    assert packet.crop.x2 == 40 and packet.crop.source_width == 64
    with Image.open(tmp_path / "roi" / packet.frames[0].path) as image:
        assert image.size == (32, 32)
    with pytest.raises(ValueError, match="inside the source frame"):
        prepare(video, tmp_path / "bad", "synthetic", 0.0, 1.0, 2, crop=(0, 0, 65, 10))


def test_prompt_v2_is_selectable_and_omits_identity_fields(tmp_path):
    from vlm_trash.inference import PROMPT, PROMPTS

    video = tmp_path / "source.mp4"
    make_video(video)
    packet = prepare(video, tmp_path / "e", "synthetic", 0.0, 1.0, 2)
    content = build_content(packet, tmp_path / "e" / "packet.json", PROMPTS["v2"])
    assert content[0]["text"] == PROMPTS["v2"] != PROMPT
    assert "plate" not in PROMPTS["v2"].split("Reply with")[1]
    assert '"observation"' in PROMPTS["v2"] and "\\\n" not in PROMPTS["v2"]


def test_reused_packet_must_match_planned_window(tmp_path):
    from scripts.eval_reviewed58 import verify_reused

    video = tmp_path / "source.mp4"
    make_video(video)
    case = {"case_id": "1", "video": video}
    window = {"condition": "event_roi", "start_sec": 0.0, "end_sec": 1.0, "crop": (0, 0, 32, 32)}
    prepare(video, tmp_path / "p", "1:event_roi", 0.0, 1.0, 4, crop=(0, 0, 32, 32))
    verify_reused(tmp_path / "p" / "packet.json", case, window, 4)
    for changed in ({"end_sec": 1.5}, {"crop": (0, 0, 16, 16)}, {"crop": None}):
        with pytest.raises(ValueError, match="does not match"):
            verify_reused(tmp_path / "p" / "packet.json", case, window | changed, 4)
