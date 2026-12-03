"""Strict evidence contracts, independent of model and GPU libraries."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Frame(StrictModel):
    id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class Crop(StrictModel):
    """Original-pixel region taken from every frame; never resampled before cropping."""

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(gt=0)
    y2: int = Field(gt=0)
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)

    @model_validator(mode="after")
    def check_box(self):
        if not (self.x1 < self.x2 <= self.source_width and self.y1 < self.y2 <= self.source_height):
            raise ValueError("crop must be a non-empty box inside the source frame")
        return self


class EvidencePacket(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    case_id: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_video: str = Field(min_length=1)
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    frames: list[Frame] = Field(min_length=2, max_length=64)
    crop: Crop | None = None
    # IDs alone are not visual grounding. Attribution is reserved for a future adapter.
    task: Literal["litter_event_review"] = "litter_event_review"

    @model_validator(mode="after")
    def check_timeline(self):
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must exceed start_sec")
        times = [f.timestamp_sec for f in self.frames]
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("frame PTS must be strictly increasing")
        if times[0] < self.start_sec or times[-1] > self.end_sec:
            raise ValueError("frame PTS must lie within the requested interval")
        if len({f.id for f in self.frames}) != len(self.frames):
            raise ValueError("frame IDs must be unique")
        return self


class Review(StrictModel):
    verdict: Literal["present", "absent", "uncertain"]
    evidence_frame_ids: list[str]
    observation: str = Field(min_length=1)
    uncertainty: str
    actor_id: None = None
    vehicle_id: None = None
    plate: None = None
    review_required: Literal[True] = True


def parse_review(raw: str, packet: EvidencePacket) -> Review:
    """Reject malformed responses rather than repairing them into a positive finding."""
    review = Review.model_validate_json(raw)
    known = {frame.id for frame in packet.frames}
    if not set(review.evidence_frame_ids) <= known:
        raise ValueError("model cited a frame that was not supplied")
    if len(set(review.evidence_frame_ids)) != len(review.evidence_frame_ids):
        raise ValueError("duplicate evidence references")
    if review.verdict != "uncertain" and not review.evidence_frame_ids:
        raise ValueError("a definite verdict requires frame references")
    if review.verdict == "uncertain" and not review.uncertainty.strip():
        raise ValueError("uncertainty must explain missing evidence")
    return review
