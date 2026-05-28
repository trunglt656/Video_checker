from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .models import DetectionEvidence
from .video_sampler import SampledFrame


def _image_variants(image: np.ndarray):
    yield image
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        yield gray
    else:
        gray = image

    height, width = gray.shape[:2]
    short_side = min(height, width)
    if short_side and short_side < 900:
        scale = min(2.5, 900 / short_side)
        resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        yield resized


def _detect_qr_payloads(detector: cv2.QRCodeDetector, image: np.ndarray) -> list[str | None]:
    payloads: list[str | None] = []

    try:
        ok, decoded_info, points, _ = detector.detectAndDecodeMulti(image)
        if ok and points is not None:
            for index, _point_set in enumerate(points):
                payload = None
                if decoded_info and index < len(decoded_info) and decoded_info[index]:
                    payload = str(decoded_info[index])
                payloads.append(payload)
    except cv2.error:
        pass

    if payloads:
        return payloads

    try:
        decoded, points, _ = detector.detectAndDecode(image)
        if points is not None:
            payloads.append(str(decoded) if decoded else None)
    except cv2.error:
        pass

    return payloads


def scan_qr_codes(frames: list[SampledFrame], config: dict[str, Any]) -> list[DetectionEvidence]:
    qr_config = config.get("qr_detection", {})
    if not bool(qr_config.get("enabled", True)):
        return []

    detector = cv2.QRCodeDetector()
    max_evidence = max(1, int(qr_config.get("max_evidence_frames", 5)))
    require_decodable = bool(qr_config.get("require_decodable", True))
    undecoded_confidence = float(qr_config.get("undecoded_confidence", 0.75))
    detections: list[DetectionEvidence] = []
    seen_frames: set[int] = set()

    for frame in frames:
        if frame.frame_index in seen_frames:
            continue
        payloads: list[str | None] = []
        for image in _image_variants(frame.image):
            payloads = _detect_qr_payloads(detector, image)
            if payloads:
                break
        if not payloads:
            continue

        decoded_payloads = [payload for payload in payloads if payload]
        if require_decodable and not decoded_payloads:
            continue

        seen_frames.add(frame.frame_index)
        if decoded_payloads:
            text = f"QR code detected; decoded={decoded_payloads[0][:120]}"
            confidence = 1.0
        else:
            text = "QR code detected"
            confidence = undecoded_confidence
        detections.append(
            DetectionEvidence(
                kind="qr_code",
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
                text=text,
                confidence=confidence,
            )
        )
        if len(detections) >= max_evidence:
            break

    return detections
