from __future__ import annotations

import contextlib
from dataclasses import dataclass
import io
import logging
import os
from typing import Any
import warnings

import numpy as np

from .models import TextObservation
from .video_sampler import SampledFrame


@dataclass(frozen=True)
class OcrReadResult:
    available: bool
    engine_name: str
    observations: list[TextObservation]


class BaseOcrEngine:
    engine_name = "unavailable"

    @property
    def available(self) -> bool:
        return False

    def read_frame(self, frame: SampledFrame) -> list[TextObservation]:
        return []


class NoOcrEngine(BaseOcrEngine):
    pass


class PaddleOcrEngine(BaseOcrEngine):
    engine_name = "paddleocr"

    def __init__(self, config: dict[str, Any]) -> None:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("GLOG_minloglevel", "2")
        os.environ.setdefault("FLAGS_minloglevel", "2")
        logging.getLogger("paddlex").setLevel(logging.ERROR)
        logging.getLogger("paddleocr").setLevel(logging.ERROR)
        warnings.filterwarnings("ignore", message=r".*urllib3.*chardet.*")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from paddleocr import PaddleOCR

        ocr_config = config.get("ocr", {})
        lang = ocr_config.get("lang", "en")
        use_gpu = bool(ocr_config.get("use_gpu", False))
        det_model = ocr_config.get("text_detection_model_name", "PP-OCRv5_mobile_det")
        rec_model = ocr_config.get("text_recognition_model_name", "en_PP-OCRv5_mobile_rec")
        self._min_confidence = float(ocr_config.get("min_confidence", 0.30))

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self._ocr = PaddleOCR(
                        lang=lang,
                        text_detection_model_name=det_model,
                        text_recognition_model_name=rec_model,
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=False,
                    )
            self._api_version = 3
        except (TypeError, ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self._ocr = PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=use_gpu)
            self._api_version = 2

    @property
    def available(self) -> bool:
        return True

    def read_frame(self, frame: SampledFrame) -> list[TextObservation]:
        rgb = np.ascontiguousarray(frame.image[:, :, ::-1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                if self._api_version >= 3 and hasattr(self._ocr, "predict"):
                    raw_result = self._ocr.predict(rgb)
                else:
                    raw_result = self._ocr.ocr(rgb, cls=True)
        observations: list[TextObservation] = []

        if self._api_version >= 3:
            for page in raw_result or []:
                if not isinstance(page, dict):
                    continue
                texts = page.get("rec_texts") or []
                scores = page.get("rec_scores") or []
                for index, text_value in enumerate(texts):
                    text = str(text_value).strip()
                    if not text:
                        continue
                    confidence = None
                    if index < len(scores):
                        try:
                            confidence = float(scores[index])
                        except (TypeError, ValueError):
                            confidence = None
                    if confidence is not None and confidence < self._min_confidence:
                        continue
                    observations.append(
                        TextObservation(
                            frame_index=frame.frame_index,
                            timestamp_sec=frame.timestamp_sec,
                            text=text,
                            confidence=confidence,
                        )
                    )
            return observations

        for group in raw_result or []:
            for line in group or []:
                if len(line) < 2:
                    continue
                payload = line[1]
                if not isinstance(payload, (list, tuple)) or len(payload) < 2:
                    continue
                text = str(payload[0]).strip()
                if not text:
                    continue
                try:
                    confidence = float(payload[1])
                except (TypeError, ValueError):
                    confidence = None
                if confidence is not None and confidence < self._min_confidence:
                    continue
                observations.append(
                    TextObservation(
                        frame_index=frame.frame_index,
                        timestamp_sec=frame.timestamp_sec,
                        text=text,
                        confidence=confidence,
                    )
                )

        return observations


def build_ocr_engine(config: dict[str, Any]) -> BaseOcrEngine:
    preferred = str(config.get("ocr", {}).get("engine", "paddleocr")).lower()
    if preferred == "none":
        return NoOcrEngine()

    try:
        import paddleocr  # noqa: F401
    except Exception:
        return NoOcrEngine()

    try:
        return PaddleOcrEngine(config)
    except Exception:
        return NoOcrEngine()


def scan_text(frames: list[SampledFrame], config: dict[str, Any]) -> OcrReadResult:
    engine = build_ocr_engine(config)
    observations: list[TextObservation] = []
    if engine.available:
        ocr_config = config.get("ocr", {})
        max_frames = int(ocr_config.get("max_frames", len(frames)))
        if max_frames > 0 and len(frames) > max_frames:
            indexes = np.linspace(0, len(frames) - 1, num=max_frames, dtype=int)
            selected_frames = [frames[i] for i in sorted(set(indexes.tolist()))]
        else:
            selected_frames = frames
        for frame in selected_frames:
            observations.extend(engine.read_frame(frame))

    return OcrReadResult(
        available=engine.available,
        engine_name=engine.engine_name,
        observations=observations,
    )
