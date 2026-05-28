from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
from pathlib import Path
import sys
import warnings

from .core.qc_engine import run_qc


SUPPRESSED_STDERR_PATTERNS = [
    "HF_TOKEN",
    "unauthenticated requests",
    "higher rate limits",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check whether a product video passes QC rules.")
    parser.add_argument("--video", required=True, help="Path to the product video.")
    parser.add_argument("--image", required=True, help="Path to the reference product image.")
    parser.add_argument("--product-name", default=None, help="Optional product name.")
    parser.add_argument(
        "--keywords",
        default="",
        help="Optional comma-separated product keywords.",
    )
    parser.add_argument("--config", default=None, help="Optional YAML config override.")
    parser.add_argument("--output-dir", default="reports", help="Output report directory.")
    return parser


def _configure_terminal_noise_filters() -> None:
    warnings.filterwarnings("ignore", message=r".*urllib3.*chardet.*")
    warnings.filterwarnings("ignore", message=r".*HF_TOKEN.*")
    warnings.filterwarnings("ignore", message=r".*unauthenticated requests.*")
    for logger_name in [
        "huggingface_hub",
        "huggingface_hub.file_download",
        "huggingface_hub.utils._http",
    ]:
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.ERROR)
        logger.propagate = False


def _is_suppressed_stderr_line(line: str) -> bool:
    return any(pattern in line for pattern in SUPPRESSED_STDERR_PATTERNS)


def _run_qc_for_cli(**kwargs):
    captured_stderr = io.StringIO()
    with contextlib.redirect_stderr(captured_stderr):
        report = run_qc(**kwargs)
    for line in captured_stderr.getvalue().splitlines():
        if not _is_suppressed_stderr_line(line):
            print(line, file=sys.stderr)
    return report


def main() -> int:
    _configure_terminal_noise_filters()

    args = build_parser().parse_args()
    keywords = [item.strip() for item in args.keywords.split(",") if item.strip()]
    report = _run_qc_for_cli(
        video_path=Path(args.video),
        reference_image_path=Path(args.image),
        product_name=args.product_name,
        product_keywords=keywords,
        config_path=args.config,
        output_dir=args.output_dir,
    )

    summary = {
        "status": report.status,
        "is_pass": report.upload_allowed,
        "qc_decision": report.qc_decision,
        "reasons": report.reasons,
        "product_matches_reference": report.product_match.matches_reference,
        "product_match_verdict": report.product_match.verdict,
        "product_match_conclusion": report.product_match.conclusion,
        "product_match_score": report.product_match.score,
        "product_coverage": report.product_match.coverage,
        "product_match_method": report.product_match.method,
        "watermark_detected": report.text_scan.watermark_detected,
        "contact_detected": report.text_scan.contact_detected,
        "ocr_available": report.text_scan.ocr_available,
        "json_report_path": report.json_report_path,
        "excel_report_path": report.excel_report_path,
        "evidence_frames": report.evidence_frames,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
