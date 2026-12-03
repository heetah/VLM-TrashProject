import json

import pytest

from vlm_trash.contracts import EvidencePacket, parse_review


@pytest.fixture
def packet():
    return EvidencePacket.model_validate(
        {
            "case_id": "synthetic",
            "source_sha256": "a" * 64,
            "source_video": "synthetic.mp4",
            "start_sec": 0.0,
            "end_sec": 2.0,
            "frames": [
                {"id": f"f{i}", "path": f"f{i}.png", "timestamp_sec": float(i), "sha256": "b" * 64}
                for i in range(2)
            ],
        }
    )


def response(**changes):
    value = {
        "verdict": "uncertain",
        "evidence_frame_ids": [],
        "observation": "Release is not visible",
        "uncertainty": "Sparse frames",
    }
    return json.dumps(value | changes)


def test_uncertain_is_preserved(packet):
    result = parse_review(response(), packet)
    assert result.actor_id is None and result.review_required


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence_frame_ids": ["invented"]},
        {"verdict": "present"},
        {"actor_id": "person:7"},
        {"plate": "ABC1234"},
        {"review_required": False},
        {"uncertainty": ""},
        {"confidence": 0.99},
        {"evidence_frame_ids": ["f0", "f0"]},
    ],
)
def test_unsupported_claims_rejected(packet, changes):
    with pytest.raises(ValueError):
        parse_review(response(**changes), packet)


@pytest.mark.parametrize("raw", ["not json", "```json\n{}\n```", "{}"])
def test_bad_json_not_silently_repaired(packet, raw):
    with pytest.raises(ValueError):
        parse_review(raw, packet)


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), -1.0, 3.0, 0.0])
def test_invalid_frame_times(packet, timestamp):
    value = packet.model_dump()
    value["frames"][1]["timestamp_sec"] = timestamp
    with pytest.raises(ValueError):
        EvidencePacket.model_validate(value)
