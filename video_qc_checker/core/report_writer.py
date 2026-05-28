from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook

from .models import QCReport


def write_json_report(report: QCReport, output_path: str | Path) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, ensure_ascii=False, indent=2)
    return str(path.resolve())


def write_excel_report(report: QCReport, output_path: str | Path) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "QC Result"

    rows = [
        ("Video", report.video_path),
        ("Reference Image", report.reference_image_path),
        ("Product Name", report.product_name or ""),
        ("Product Keywords", ", ".join(report.product_keywords)),
        ("Status", report.status),
        ("Upload Allowed", report.upload_allowed),
        ("QC Decision", report.qc_decision),
        ("Reasons", "; ".join(report.reasons)),
        ("Product Match Method", report.product_match.method),
        ("Product Matches Reference", report.product_match.matches_reference),
        ("Product Match Verdict", report.product_match.verdict),
        ("Product Match Conclusion", report.product_match.conclusion),
        ("Product Match Score", report.product_match.score),
        ("Product Max Score", report.product_match.max_score),
        ("Product Top-K Average", report.product_match.top_k_avg_score),
        ("Product Coverage", report.product_match.coverage),
        ("OCR Available", report.text_scan.ocr_available),
        ("OCR Engine", report.text_scan.ocr_engine),
        ("Watermark Detected", report.text_scan.watermark_detected),
        ("Contact Detected", report.text_scan.contact_detected),
        ("Sampled Frames", report.sampled_frames),
        ("Evidence Frames", "\n".join(report.evidence_frames)),
    ]
    for row in rows:
        sheet.append(row)

    top_sheet = workbook.create_sheet("Product Top Frames")
    top_sheet.append(["Frame Index", "Timestamp Sec", "Score", "Evidence Path"])
    for item in report.product_match.top_frames:
        top_sheet.append([item.frame_index, item.timestamp_sec, item.score, item.evidence_path or ""])

    low_sheet = workbook.create_sheet("Product Low Frames")
    low_sheet.append(["Frame Index", "Timestamp Sec", "Score", "Evidence Path"])
    for item in report.product_match.low_frames:
        low_sheet.append([item.frame_index, item.timestamp_sec, item.score, item.evidence_path or ""])

    detection_sheet = workbook.create_sheet("Detections")
    detection_sheet.append(["Kind", "Frame Index", "Timestamp Sec", "Confidence", "Text", "Evidence Path"])
    for item in [*report.text_scan.watermark_evidence, *report.text_scan.contact_evidence]:
        detection_sheet.append(
            [
                item.kind,
                item.frame_index,
                item.timestamp_sec,
                item.confidence,
                item.text,
                item.evidence_path or "",
            ]
        )

    text_sheet = workbook.create_sheet("OCR Text")
    text_sheet.append(["Frame Index", "Timestamp Sec", "Confidence", "Text"])
    for item in report.text_scan.observations:
        text_sheet.append([item.frame_index, item.timestamp_sec, item.confidence, item.text])

    workbook.save(path)
    return str(path.resolve())
