from __future__ import annotations

import contextlib
import io
import logging
from pathlib import Path
from statistics import mean
from typing import Any
import warnings

import cv2
import numpy as np

from .models import ProductFrameScore, ProductMatchResult
from .video_sampler import SampledFrame


class ProductMatchError(RuntimeError):
    pass


def _resize_max(image: np.ndarray, max_dim: int) -> np.ndarray:
    height, width = image.shape[:2]
    largest = max(height, width)
    if largest <= max_dim:
        return image
    scale = max_dim / largest
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _histogram_score(reference: np.ndarray, frame: np.ndarray) -> float:
    ref = _resize_max(reference, 512)
    img = _resize_max(frame, 512)
    ref_hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    ref_hist = cv2.calcHist([ref_hsv], [0, 1, 2], None, [24, 24, 24], [0, 180, 0, 256, 0, 256])
    img_hist = cv2.calcHist([img_hsv], [0, 1, 2], None, [24, 24, 24], [0, 180, 0, 256, 0, 256])
    cv2.normalize(ref_hist, ref_hist)
    cv2.normalize(img_hist, img_hist)

    corr = cv2.compareHist(ref_hist, img_hist, cv2.HISTCMP_CORREL)
    bhattacharyya = cv2.compareHist(ref_hist, img_hist, cv2.HISTCMP_BHATTACHARYYA)
    corr_norm = max(0.0, min(1.0, (corr + 1.0) / 2.0))
    bhat_norm = max(0.0, min(1.0, 1.0 - bhattacharyya))
    return (0.45 * corr_norm) + (0.55 * bhat_norm)


def _orb_score(reference: np.ndarray, frame: np.ndarray) -> tuple[float, dict[str, float]]:
    ref = _resize_max(reference, 800)
    img = _resize_max(frame, 800)
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=2200, fastThreshold=8)
    ref_keypoints, ref_descriptors = orb.detectAndCompute(ref_gray, None)
    img_keypoints, img_descriptors = orb.detectAndCompute(img_gray, None)

    if (
        ref_descriptors is None
        or img_descriptors is None
        or not ref_keypoints
        or not img_keypoints
    ):
        return 0.0, {"orb_good_matches": 0.0, "orb_inliers": 0.0, "orb_keypoint_ratio": 0.0}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(ref_descriptors, img_descriptors, k=2)

    good_matches = []
    for pair in pairs:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance < 0.75 * second.distance:
            good_matches.append(first)

    denominator = max(1, min(len(ref_keypoints), len(img_keypoints)))
    keypoint_ratio = len(good_matches) / denominator

    inliers = 0
    if len(good_matches) >= 8:
        src = np.float32([ref_keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst = np.float32([img_keypoints[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = int(mask.sum())

    match_component = min(1.0, keypoint_ratio * 8.0)
    inlier_component = min(1.0, inliers / 40.0)
    score = (0.55 * match_component) + (0.45 * inlier_component)
    return score, {
        "orb_good_matches": float(len(good_matches)),
        "orb_inliers": float(inliers),
        "orb_keypoint_ratio": float(keypoint_ratio),
    }


class OpenCvProductMatcher:
    method = "opencv_orb_hist"

    def _candidate_crops(self, reference: np.ndarray, frame: np.ndarray):
        ref_height, ref_width = reference.shape[:2]
        frame_height, frame_width = frame.shape[:2]
        if ref_height <= 0 or ref_width <= 0 or frame_height <= 0 or frame_width <= 0:
            yield "full", frame
            return

        yield "full", frame

        aspect = ref_width / ref_height
        candidates = [
            ("center_90", 0.90, 0.50, 0.50),
            ("center_70", 0.70, 0.50, 0.50),
            ("upper_70", 0.70, 0.50, 0.35),
            ("lower_70", 0.70, 0.50, 0.65),
            ("left_65", 0.65, 0.35, 0.50),
            ("right_65", 0.65, 0.65, 0.50),
        ]

        seen: set[tuple[int, int, int, int]] = set()
        for name, scale, x_bias, y_bias in candidates:
            crop_w = int(frame_width * scale)
            crop_h = int(crop_w / aspect)
            if crop_h > frame_height:
                crop_h = int(frame_height * scale)
                crop_w = int(crop_h * aspect)

            crop_w = max(24, min(frame_width, crop_w))
            crop_h = max(24, min(frame_height, crop_h))
            left = int(round((frame_width - crop_w) * x_bias))
            top = int(round((frame_height - crop_h) * y_bias))
            left = max(0, min(frame_width - crop_w, left))
            top = max(0, min(frame_height - crop_h, top))
            box = (left, top, crop_w, crop_h)
            if box in seen:
                continue
            seen.add(box)
            yield name, frame[top : top + crop_h, left : left + crop_w]

    def score_frame(self, reference: np.ndarray, frame: np.ndarray) -> tuple[float, dict[str, float | str]]:
        best_score = 0.0
        best_metrics: dict[str, float | str] = {}
        best_crop = "full"
        candidate_count = 0

        for crop_name, crop in self._candidate_crops(reference, frame):
            candidate_count += 1
            hist = _histogram_score(reference, crop)
            orb, metrics = _orb_score(reference, crop)
            score = (0.70 * orb) + (0.30 * hist)
            if score > best_score:
                best_score = score
                best_crop = crop_name
                best_metrics = metrics
                best_metrics["histogram_score"] = float(hist)
                best_metrics["orb_score"] = float(orb)

        best_metrics["candidate_count"] = float(candidate_count)
        best_metrics["best_crop"] = best_crop
        return float(max(0.0, min(1.0, best_score))), best_metrics


class OpenClipProductMatcher:
    method = "openclip_image_similarity"

    def __init__(self, config: dict[str, Any]) -> None:
        for logger_name in [
            "huggingface_hub",
            "huggingface_hub.file_download",
            "huggingface_hub.utils._http",
        ]:
            logger = logging.getLogger(logger_name)
            logger.setLevel(logging.ERROR)
            logger.propagate = False
        import open_clip
        import torch
        from PIL import Image

        clip_config = config.get("openclip", {})
        device_config = str(clip_config.get("device", "auto")).lower()
        if device_config == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = device_config

        model_name = clip_config.get("model", "ViT-B-32")
        pretrained = clip_config.get("pretrained", "laion2b_s34b_b79k")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                model, _, preprocess = open_clip.create_model_and_transforms(
                    model_name,
                    pretrained=pretrained,
                )
        model.eval()
        model.to(device)

        self._torch = torch
        self._image_cls = Image
        self._device = device
        self._model = model
        self._preprocess = preprocess
        self._reference_embedding = None

    def _embed(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = self._image_cls.fromarray(rgb)
        tensor = self._preprocess(image).unsqueeze(0).to(self._device)
        with self._torch.no_grad():
            features = self._model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def set_reference(self, reference: np.ndarray) -> None:
        self._reference_embedding = self._embed(reference)

    def score_frame(self, reference: np.ndarray, frame: np.ndarray) -> tuple[float, dict[str, float | str]]:
        if self._reference_embedding is None:
            self.set_reference(reference)
        frame_embedding = self._embed(frame)
        cosine = float((self._reference_embedding @ frame_embedding.T).item())
        score = max(0.0, min(1.0, (cosine + 1.0) / 2.0))
        return score, {"clip_cosine": cosine}


def _build_matcher(config: dict[str, Any]):
    engine = str(config.get("product_matching", {}).get("engine", "auto")).lower()
    if engine in {"auto", "openclip", "clip"}:
        try:
            return OpenClipProductMatcher(config)
        except Exception:
            if engine in {"openclip", "clip"}:
                raise

    return OpenCvProductMatcher()


def match_product(
    reference_image_path: str | Path,
    frames: list[SampledFrame],
    config: dict[str, Any],
) -> ProductMatchResult:
    reference = cv2.imread(str(reference_image_path))
    if reference is None:
        raise ProductMatchError(f"Cannot read reference image: {reference_image_path}")

    matcher = _build_matcher(config)
    scores: list[ProductFrameScore] = []
    for frame in frames:
        score, metrics = matcher.score_frame(reference, frame.image)
        scores.append(
            ProductFrameScore(
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
                score=score,
                metrics=metrics,
            )
        )

    if not scores:
        raise ProductMatchError("No frame scores were produced.")

    threshold_key = "clip_product_match" if matcher.method.startswith("openclip") else "opencv_product_match"
    thresholds = config["thresholds"][threshold_key]
    top_k = max(1, int(config["product_matching"].get("top_k", 5)))
    evidence_k = max(1, int(config.get("evidence", {}).get("product_frame_count", top_k)))
    sorted_scores = sorted(scores, key=lambda item: item.score, reverse=True)
    top_scores = sorted_scores[:top_k]
    low_scores = sorted(scores, key=lambda item: item.score)[:evidence_k]

    max_score = sorted_scores[0].score
    top_k_avg = mean(item.score for item in top_scores)
    positive_threshold = float(thresholds["frame_positive"])
    coverage = sum(1 for item in scores if item.score >= positive_threshold) / len(scores)
    final_score = (0.75 * top_k_avg) + (0.25 * max_score)

    return ProductMatchResult(
        method=matcher.method,
        score=float(final_score),
        max_score=float(max_score),
        top_k_avg_score=float(top_k_avg),
        coverage=float(coverage),
        pass_threshold=float(thresholds["pass"]),
        fail_threshold=float(thresholds["fail"]),
        frame_positive_threshold=positive_threshold,
        top_frames=top_scores,
        low_frames=low_scores,
    )
