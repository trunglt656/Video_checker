from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import load_config
from .history_db import save_report_history
from .models import (
    FAIL,
    NEED_MANUAL_REVIEW,
    PASS,
    DetectionEvidence,
    PRODUCT_MATCH,
    PRODUCT_NOT_MATCH,
    ProductFrameScore,
    QCReport,
    normalize_path,
)
from .ocr_engine import scan_text
from .product_matcher import match_product
from .qr_detector import scan_qr_codes
from .report_writer import write_excel_report, write_json_report
from .text_detectors import analyze_text_observations
from .video_sampler import SampledFrame, sample_video_frames, save_frame
from .watermark_detector import scan_visual_watermarks


def _run_name(video_path: str | Path) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{Path(video_path).stem}_{timestamp}"


def _find_frame(frames: list[SampledFrame], frame_index: int, timestamp_sec: float) -> SampledFrame | None:
    for frame in frames:
        if frame.frame_index == frame_index:
            return frame
    return min(frames, key=lambda frame: abs(frame.timestamp_sec - timestamp_sec), default=None)


def _save_detection_evidence(
    evidence: list[DetectionEvidence],
    frames: list[SampledFrame],
    evidence_dir: Path,
) -> list[DetectionEvidence]:
    saved: list[DetectionEvidence] = []
    seen: set[tuple[str, int, str]] = set()
    for item in evidence:
        key = (item.kind, item.frame_index, item.text)
        if key in seen:
            continue
        seen.add(key)

        frame = _find_frame(frames, item.frame_index, item.timestamp_sec)
        evidence_path = None
        if frame is not None:
            safe_kind = item.kind.replace(" ", "_")
            output = evidence_dir / f"{safe_kind}_frame_{item.frame_index}_{frame.timestamp_sec:.2f}s.jpg"
            evidence_path = save_frame(frame, output)
        saved.append(replace(item, evidence_path=evidence_path))
    return saved


def _save_product_score_evidence(
    items: list[ProductFrameScore],
    frames: list[SampledFrame],
    evidence_dir: Path,
    prefix: str,
) -> list[ProductFrameScore]:
    saved: list[ProductFrameScore] = []
    for item in items:
        frame = _find_frame(frames, item.frame_index, item.timestamp_sec)
        evidence_path = item.evidence_path
        if frame is not None:
            output = evidence_dir / f"{prefix}_frame_{item.frame_index}_{frame.timestamp_sec:.2f}s.jpg"
            evidence_path = save_frame(frame, output)
        saved.append(replace(item, evidence_path=evidence_path))
    return saved


def _save_product_evidence(
    report: QCReport,
    frames: list[SampledFrame],
    evidence_dir: Path,
    include_top: bool,
    include_low: bool,
) -> QCReport:
    saved_top_frames = (
        _save_product_score_evidence(report.product_match.top_frames, frames, evidence_dir, "product_top")
        if include_top
        else list(report.product_match.top_frames)
    )
    saved_low_frames = (
        _save_product_score_evidence(report.product_match.low_frames, frames, evidence_dir, "product_low")
        if include_low
        else list(report.product_match.low_frames)
    )

    product_match = replace(
        report.product_match,
        top_frames=saved_top_frames,
        low_frames=saved_low_frames,
    )
    evidence_frames = list(report.evidence_frames)
    for item in [*saved_top_frames, *saved_low_frames]:
        if item.evidence_path and item.evidence_path not in evidence_frames:
            evidence_frames.append(item.evidence_path)

    return replace(report, product_match=product_match, evidence_frames=evidence_frames)


def _format_score(value: float) -> str:
    return f"{value:.3f}"


def _qc_decision(status: str) -> str:
    if status == PASS:
        return "DAT"
    if status == NEED_MANUAL_REVIEW:
        return "CAN_XEM_THU_CONG"
    return "KHONG_DAT"


def _product_match_opencv_manual(product_match, config: dict[str, Any]) -> bool:
    product_config = config.get("product_matching", {})
    match_mode = str(product_config.get("match_mode", "same_type")).lower()
    thresholds = config.get("thresholds", {}).get("opencv_product_match", {})
    opencv_hard_fail = float(thresholds.get("hard_fail", product_match.fail_threshold))
    return (
        product_match.method == "opencv_orb_hist"
        and match_mode in {"same_type", "category", "loose"}
        and product_match.score >= opencv_hard_fail
    )


def _with_product_match_conclusion(product_match, config: dict[str, Any]):
    min_coverage = float(config["product_matching"].get("min_coverage", 0.08))
    score = _format_score(product_match.score)
    pass_threshold = _format_score(product_match.pass_threshold)
    fail_threshold = _format_score(product_match.fail_threshold)
    coverage = f"{product_match.coverage:.1%}"
    min_coverage_text = f"{min_coverage:.1%}"

    if product_match.coverage < min_coverage:
        return replace(
            product_match,
            matches_reference=None,
            verdict=NEED_MANUAL_REVIEW,
            conclusion=(
                "Can xem thu cong: chua du bang chung san pham xuat hien trong video "
                f"(coverage {coverage} < {min_coverage_text})."
            ),
        )

    if product_match.score >= product_match.pass_threshold:
        return replace(
            product_match,
            matches_reference=True,
            verdict=PRODUCT_MATCH,
            conclusion=(
                "Video dung voi anh san pham tham chieu "
                f"(score {score} >= pass {pass_threshold}, coverage {coverage})."
            ),
        )

    if product_match.score < product_match.fail_threshold and not _product_match_opencv_manual(product_match, config):
        return replace(
            product_match,
            matches_reference=False,
            verdict=PRODUCT_NOT_MATCH,
            conclusion=(
                "Video khong dung voi anh san pham tham chieu "
                f"(score {score} < fail {fail_threshold})."
            ),
        )

    if _product_match_opencv_manual(product_match, config):
        conclusion = (
            "Can xem thu cong: OpenCV fallback chua du chac de ket luan voi san pham cung loai "
            f"(score {score}, pass {pass_threshold})."
        )
    else:
        conclusion = (
            "Can xem thu cong: diem khop san pham nam trong vung can kiem tra lai "
            f"(score {score} < pass {pass_threshold})."
        )

    return replace(
        product_match,
        matches_reference=None,
        verdict=NEED_MANUAL_REVIEW,
        conclusion=conclusion,
    )


def _decide_status(
    product_match,
    text_scan,
    config: dict[str, Any],
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    hard_failure = False
    rules = config.get("rules", {})

    if text_scan.contact_detected:
        reasons.append(
            "Contact/off-platform/QR/bank information detected "
            f"({len(text_scan.contact_evidence)} evidence item(s))."
        )
        hard_failure = hard_failure or bool(rules.get("fail_on_contact", True))
    if text_scan.watermark_detected:
        reasons.append(
            "Off-platform watermark/logo or username detected "
            f"({len(text_scan.watermark_evidence)} evidence item(s))."
        )
        hard_failure = hard_failure or bool(rules.get("fail_on_watermark", True))

    opencv_same_type_manual = _product_match_opencv_manual(product_match, config)

    if product_match.score < product_match.fail_threshold:
        reasons.append(
            "Product visual match score is below fail threshold "
            f"({_format_score(product_match.score)} < {_format_score(product_match.fail_threshold)})."
        )
        if opencv_same_type_manual:
            reasons.append(
                "OpenCV fallback is not reliable enough to reject same-type products; use CLIP/OpenCLIP or manual review."
            )
        else:
            hard_failure = True
    elif product_match.score < product_match.pass_threshold:
        reasons.append(
            "Product visual match score is in the manual review range "
            f"({_format_score(product_match.score)} < {_format_score(product_match.pass_threshold)})."
        )

    min_coverage = float(config["product_matching"].get("min_coverage", 0.08))
    if product_match.coverage < min_coverage:
        reasons.append(
            "Product appears in too few sampled frames "
            f"({_format_score(product_match.coverage)} < {_format_score(min_coverage)})."
        )
        hard_failure = hard_failure or (
            bool(rules.get("fail_on_low_product_coverage", True))
            and not opencv_same_type_manual
        )

    if hard_failure:
        return FAIL, reasons

    if reasons:
        return NEED_MANUAL_REVIEW, reasons

    if (
        not text_scan.ocr_available
        and bool(config.get("rules", {}).get("manual_review_when_ocr_unavailable", True))
    ):
        return NEED_MANUAL_REVIEW, ["OCR engine unavailable; watermark/contact checks were not verified."]

    return PASS, ["All configured QC checks passed."]


def run_qc(
    video_path: str | Path,
    reference_image_path: str | Path,
    product_name: str | None = None,
    product_keywords: list[str] | None = None,
    config_path: str | Path | None = None,
    output_dir: str | Path = "reports",
) -> QCReport:
    config = load_config(config_path)
    output_root = Path(output_dir)
    run_dir = output_root / _run_name(video_path)
    evidence_dir = run_dir / "evidence"
    run_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    sampling = config.get("sampling", {})
    metadata, frames = sample_video_frames(
        video_path,
        interval_sec=float(sampling.get("interval_sec", 2.0)),
        max_frames=int(sampling.get("max_frames", 24)),
    )

    product_match = _with_product_match_conclusion(match_product(reference_image_path, frames, config), config)
    ocr_result = scan_text(frames, config)
    text_scan = analyze_text_observations(
        ocr_result.observations,
        ocr_available=ocr_result.available,
        ocr_engine=ocr_result.engine_name,
        config=config,
    )
    visual_watermark_evidence = scan_visual_watermarks(frames, config)
    if visual_watermark_evidence:
        text_scan = replace(
            text_scan,
            watermark_detected=True,
            watermark_evidence=[*text_scan.watermark_evidence, *visual_watermark_evidence],
        )
    qr_evidence = scan_qr_codes(frames, config)
    if qr_evidence:
        text_scan = replace(
            text_scan,
            contact_detected=True,
            contact_evidence=[*text_scan.contact_evidence, *qr_evidence],
        )

    watermark_evidence = _save_detection_evidence(text_scan.watermark_evidence, frames, evidence_dir)
    contact_evidence = _save_detection_evidence(text_scan.contact_evidence, frames, evidence_dir)
    text_scan = replace(
        text_scan,
        watermark_evidence=watermark_evidence,
        contact_evidence=contact_evidence,
    )

    evidence_frames = [
        item.evidence_path
        for item in [*watermark_evidence, *contact_evidence]
        if item.evidence_path
    ]

    status, reasons = _decide_status(product_match, text_scan, config)
    report = QCReport(
        video_path=normalize_path(video_path),
        reference_image_path=normalize_path(reference_image_path),
        product_name=product_name,
        product_keywords=product_keywords or [],
        status=status,
        reasons=reasons,
        video_metadata=metadata,
        sampled_frames=len(frames),
        product_match=product_match,
        text_scan=text_scan,
        evidence_frames=evidence_frames,
        upload_allowed=status == PASS,
        qc_decision=_qc_decision(status),
    )

    evidence_config = config.get("evidence", {})
    min_coverage = float(config["product_matching"].get("min_coverage", 0.08))
    product_needs_evidence = (
        product_match.score < product_match.pass_threshold
        or product_match.coverage < min_coverage
    )
    include_top = bool(
        evidence_config.get(
            "save_product_top_frames_on_pass" if status == PASS else "save_product_top_frames_on_non_pass",
            status != PASS,
        )
    )
    include_low = status != PASS and product_needs_evidence
    if include_top or include_low:
        report = _save_product_evidence(
            report,
            frames,
            evidence_dir,
            include_top=include_top,
            include_low=include_low,
        )

    json_path = write_json_report(report, run_dir / "report.json")
    excel_path = write_excel_report(report, run_dir / "report.xlsx")
    report = replace(report, json_report_path=json_path, excel_report_path=excel_path)
    write_json_report(report, json_path)
    write_excel_report(report, excel_path)

    if bool(config.get("history", {}).get("enabled", True)):
        save_report_history(report, output_root / "history.sqlite")

    return report
