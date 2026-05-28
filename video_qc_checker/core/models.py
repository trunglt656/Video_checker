from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PASS = "PASS"
FAIL = "FAIL"
NEED_MANUAL_REVIEW = "NEED_MANUAL_REVIEW"
PRODUCT_MATCH = "MATCH"
PRODUCT_NOT_MATCH = "NOT_MATCH"


@dataclass(frozen=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


@dataclass(frozen=True)
class FrameRef:
    frame_index: int
    timestamp_sec: float


@dataclass(frozen=True)
class ProductFrameScore:
    frame_index: int
    timestamp_sec: float
    score: float
    metrics: dict[str, float | str] = field(default_factory=dict)
    evidence_path: str | None = None


@dataclass(frozen=True)
class ProductMatchResult:
    method: str
    score: float
    max_score: float
    top_k_avg_score: float
    coverage: float
    pass_threshold: float
    fail_threshold: float
    frame_positive_threshold: float
    matches_reference: bool | None = None
    verdict: str = NEED_MANUAL_REVIEW
    conclusion: str = ""
    top_frames: list[ProductFrameScore] = field(default_factory=list)
    low_frames: list[ProductFrameScore] = field(default_factory=list)


@dataclass(frozen=True)
class TextObservation:
    frame_index: int
    timestamp_sec: float
    text: str
    confidence: float | None = None


@dataclass(frozen=True)
class DetectionEvidence:
    kind: str
    frame_index: int
    timestamp_sec: float
    text: str
    confidence: float | None = None
    evidence_path: str | None = None


@dataclass(frozen=True)
class TextScanResult:
    ocr_available: bool
    ocr_engine: str
    watermark_detected: bool
    contact_detected: bool
    watermark_evidence: list[DetectionEvidence] = field(default_factory=list)
    contact_evidence: list[DetectionEvidence] = field(default_factory=list)
    observations: list[TextObservation] = field(default_factory=list)


@dataclass(frozen=True)
class QCReport:
    video_path: str
    reference_image_path: str
    product_name: str | None
    product_keywords: list[str]
    status: str
    reasons: list[str]
    video_metadata: VideoMetadata
    sampled_frames: int
    product_match: ProductMatchResult
    text_scan: TextScanResult
    evidence_frames: list[str]
    json_report_path: str | None = None
    excel_report_path: str | None = None
    upload_allowed: bool = False
    qc_decision: str = "KHONG_DAT"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


def normalize_path(path: str | Path) -> str:
    return str(Path(path).resolve())
