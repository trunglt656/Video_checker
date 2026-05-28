from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import QCReport


SCHEMA = """
CREATE TABLE IF NOT EXISTS qc_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    video_path TEXT NOT NULL,
    reference_image_path TEXT NOT NULL,
    product_name TEXT,
    status TEXT NOT NULL,
    product_score REAL NOT NULL,
    watermark_detected INTEGER NOT NULL,
    contact_detected INTEGER NOT NULL,
    json_report_path TEXT,
    report_json TEXT NOT NULL
);
"""


def save_report_history(report: QCReport, db_path: str | Path) -> str:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()

    with sqlite3.connect(path) as conn:
        conn.execute(SCHEMA)
        conn.execute(
            """
            INSERT INTO qc_history (
                created_at,
                video_path,
                reference_image_path,
                product_name,
                status,
                product_score,
                watermark_detected,
                contact_detected,
                json_report_path,
                report_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.created_at,
                report.video_path,
                report.reference_image_path,
                report.product_name,
                report.status,
                report.product_match.score,
                int(report.text_scan.watermark_detected),
                int(report.text_scan.contact_detected),
                report.json_report_path,
                json.dumps(payload, ensure_ascii=False),
            ),
        )
        conn.commit()

    return str(path.resolve())
