from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np

from .models import DetectionEvidence
from .video_sampler import SampledFrame


DEFAULT_LOGO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TIKTOK_LOGO_PATH = Path(__file__).resolve().parents[1] / "logo_tiktok.png"
DEFAULT_LOGO_GLOB = "logo_*.*"
SUPPORTED_LOGO_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_MASKED_COLOR_LOGOS = ["facebook"]
LOGO_PRIORITY = [
    "tiktok",
    "douyin",
    "capcut",
    "zalo",
    "facebook",
    "instagram",
    "threads",
]


@dataclass(frozen=True)
class LogoTemplate:
    name: str
    path: Path
    color: np.ndarray
    gray: np.ndarray
    mask: np.ndarray
    edges: np.ndarray


@dataclass(frozen=True)
class RoiCandidate:
    name: str
    image: np.ndarray
    gray: np.ndarray
    edges: np.ndarray


@dataclass(frozen=True)
class LogoMatch:
    platform: str
    label: str
    score: float
    roi_name: str


def _edge_image(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Canny(blurred, 40, 120)


def _crop_logo_content(template: np.ndarray) -> np.ndarray:
    mask = (template < 245).astype("uint8")
    coords = cv2.findNonZero(mask)
    if coords is None:
        return template

    x, y, width, height = cv2.boundingRect(coords)
    margin = max(2, int(0.04 * max(width, height)))
    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(template.shape[1], x + width + margin)
    y1 = min(template.shape[0], y + height + margin)
    return template[y0:y1, x0:x1]


def _logo_name_from_path(template_path: str | Path) -> str:
    name = Path(template_path).stem.casefold()
    if name.startswith("logo_"):
        name = name[5:]
    name = re.sub(r"(?<=[a-z])(\d+)$", r" \1", name)
    return name.replace("_", " ") or "logo"


def _read_logo_image(template_path: str | Path) -> np.ndarray | None:
    image = cv2.imread(str(template_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        bgr = image[:, :, :3]
        alpha = image[:, :, 3].astype("float32") / 255.0
        white = np.full_like(bgr, 255)
        composed = (bgr.astype("float32") * alpha[:, :, None]) + (
            white.astype("float32") * (1.0 - alpha[:, :, None])
        )
        return composed.astype("uint8")
    return image[:, :, :3]


def _load_logo_template(template_path: str | Path) -> LogoTemplate | None:
    template = _read_logo_image(template_path)
    if template is None:
        return None
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    content_gray = _crop_logo_content(template_gray)
    mask = (content_gray < 245).astype("uint8") * 255
    content_color = template[
        :,
        :,
    ]
    coords = cv2.findNonZero((template_gray < 245).astype("uint8"))
    if coords is not None:
        x, y, width, height = cv2.boundingRect(coords)
        margin = max(2, int(0.04 * max(width, height)))
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(template.shape[1], x + width + margin)
        y1 = min(template.shape[0], y + height + margin)
        content_color = template[y0:y1, x0:x1]
        content_gray = template_gray[y0:y1, x0:x1]
        mask = (content_gray < 245).astype("uint8") * 255
    edges = _edge_image(content_gray)
    if not np.any(edges):
        return None
    return LogoTemplate(
        name=_logo_name_from_path(template_path),
        path=Path(template_path),
        color=content_color,
        gray=content_gray,
        mask=mask,
        edges=edges,
    )


def _resolve_template_path(template_path: str | Path) -> Path:
    path = Path(template_path)
    if path.is_absolute():
        return path
    candidates = [
        DEFAULT_LOGO_DIR / path,
        DEFAULT_LOGO_DIR.parent / path,
        Path.cwd() / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _configured_template_paths(watermark_config: dict[str, Any]) -> list[Path]:
    configured_paths = watermark_config.get("template_paths")
    if configured_paths:
        return [_resolve_template_path(path) for path in configured_paths if str(path).strip()]

    legacy_path = watermark_config.get("template_path")
    if legacy_path:
        return [_resolve_template_path(legacy_path)]

    configured_dir = watermark_config.get("template_dir")
    if configured_dir:
        logo_dir = Path(configured_dir)
        if not logo_dir.is_absolute():
            package_relative = DEFAULT_LOGO_DIR / logo_dir
            project_relative = DEFAULT_LOGO_DIR.parent / logo_dir
            logo_dir = package_relative if package_relative.exists() else project_relative
    else:
        logo_dir = DEFAULT_LOGO_DIR
    logo_glob = str(watermark_config.get("template_glob") or DEFAULT_LOGO_GLOB)
    paths = [
        path
        for path in sorted(logo_dir.glob(logo_glob))
        if path.is_file() and path.suffix.casefold() in SUPPORTED_LOGO_EXTENSIONS
    ]
    return paths or [DEFAULT_TIKTOK_LOGO_PATH]


def _load_logo_templates(watermark_config: dict[str, Any]) -> list[LogoTemplate]:
    templates: list[LogoTemplate] = []
    seen: set[Path] = set()
    for template_path in _configured_template_paths(watermark_config):
        resolved = template_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        loaded = _load_logo_template(resolved)
        if loaded is not None:
            templates.append(loaded)
    return sorted(templates, key=_logo_template_sort_key)


def _logo_template_sort_key(logo_template: LogoTemplate) -> tuple[int, str]:
    for index, prefix in enumerate(LOGO_PRIORITY):
        if logo_template.name.startswith(prefix):
            return index, logo_template.name
    return len(LOGO_PRIORITY), logo_template.name


def _canonical_platform_name(logo_name: str) -> str:
    folded = logo_name.casefold().strip()
    for platform in LOGO_PRIORITY:
        if folded.startswith(platform):
            return platform
    return folded or "platform"


def _platform_priority(platform: str) -> int:
    canonical = _canonical_platform_name(platform)
    for index, priority_platform in enumerate(LOGO_PRIORITY):
        if canonical == priority_platform:
            return index
    return len(LOGO_PRIORITY)


def _logo_match_sort_key(logo_match: LogoMatch) -> tuple[int, float, str]:
    return (_platform_priority(logo_match.platform), -logo_match.score, logo_match.label)


def _logo_threshold(logo_name: str, config: dict[str, Any], default_threshold: float) -> float:
    platform_thresholds = config.get("platform_thresholds", {})
    if not isinstance(platform_thresholds, dict):
        return default_threshold

    canonical = _canonical_platform_name(logo_name)
    for candidate in [logo_name.casefold(), canonical]:
        if candidate in platform_thresholds:
            return float(platform_thresholds[candidate])
    return default_threshold


def _corner_rois(frame: np.ndarray, roi_width_ratio: float, roi_height_ratio: float):
    height, width = frame.shape[:2]
    roi_width = max(64, int(width * roi_width_ratio))
    roi_height = max(64, int(height * roi_height_ratio))
    roi_width = min(width, roi_width)
    roi_height = min(height, roi_height)

    boxes = [
        ("top_left", 0, 0),
        ("top_right", width - roi_width, 0),
        ("bottom_left", 0, height - roi_height),
        ("bottom_right", width - roi_width, height - roi_height),
    ]
    for name, left, top in boxes:
        yield name, left, top, frame[top : top + roi_height, left : left + roi_width]


def _candidate_rois(frame: np.ndarray, config: dict[str, Any]):
    height, width = frame.shape[:2]
    roi_width_ratio = float(config.get("roi_width_ratio", 0.46))
    roi_height_ratio = float(config.get("roi_height_ratio", 0.28))
    seen: set[tuple[int, int, int, int]] = set()

    def add_roi(name: str, left: int, top: int, roi_width: int, roi_height: int):
        left = max(0, min(width - 1, left))
        top = max(0, min(height - 1, top))
        roi_width = max(1, min(width - left, roi_width))
        roi_height = max(1, min(height - top, roi_height))
        key = (left, top, roi_width, roi_height)
        if key in seen:
            return
        seen.add(key)
        yield name, left, top, frame[top : top + roi_height, left : left + roi_width]

    for roi in _corner_rois(frame, roi_width_ratio, roi_height_ratio):
        name, left, top, image = roi
        key = (left, top, image.shape[1], image.shape[0])
        if key not in seen:
            seen.add(key)
            yield roi

    if bool(config.get("scan_side_regions", True)):
        side_width = max(96, int(width * float(config.get("side_roi_width_ratio", 0.52))))
        side_height = max(96, int(height * float(config.get("side_roi_height_ratio", 0.76))))
        side_top = max(0, (height - side_height) // 2)
        for roi in add_roi("left_side", 0, side_top, side_width, side_height):
            yield roi
        for roi in add_roi("right_side", width - side_width, side_top, side_width, side_height):
            yield roi

    if bool(config.get("scan_center_region", True)):
        center_width = max(96, int(width * float(config.get("center_roi_width_ratio", 0.72))))
        center_height = max(96, int(height * float(config.get("center_roi_height_ratio", 0.72))))
        center_left = max(0, (width - center_width) // 2)
        center_top = max(0, (height - center_height) // 2)
        for roi in add_roi("center", center_left, center_top, center_width, center_height):
            yield roi

    if bool(config.get("scan_full_frame", True)):
        for roi in add_roi("full_frame", 0, 0, width, height):
            yield roi


def _template_sizes(frame: np.ndarray, template: np.ndarray, config: dict[str, Any]) -> list[tuple[int, int]]:
    height, width = frame.shape[:2]
    short_side = max(1, min(height, width))
    min_ratio = float(config.get("min_logo_size_ratio", 0.035))
    max_ratio = float(config.get("max_logo_size_ratio", 0.18))
    min_side_px = int(config.get("min_logo_side_px", 18))
    min_size = max(min_side_px, int(short_side * min_ratio))
    max_size = max(min_size, int(short_side * max_ratio))
    max_side_px = int(config.get("max_logo_side_px", 260))
    if max_side_px > 0:
        max_size = min(max_size, max_side_px)
    steps = max(3, int(config.get("scale_steps", 8)))

    aspect = template.shape[1] / max(1, template.shape[0])
    sizes: list[tuple[int, int]] = []
    for size in np.linspace(min_size, max_size, steps, dtype=int).tolist():
        tpl_width = max(8, int(size * aspect))
        tpl_height = max(8, int(size))
        if (tpl_width, tpl_height) not in sizes:
            sizes.append((tpl_width, tpl_height))
    return sizes


def _prepared_roi_candidates(frame: np.ndarray, config: dict[str, Any]) -> list[RoiCandidate]:
    use_edge_score = bool(config.get("use_edge_score", False))
    candidates: list[RoiCandidate] = []
    for roi_name, _, _, roi in _candidate_rois(frame, config):
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        candidates.append(
            RoiCandidate(
                name=roi_name,
                image=roi,
                gray=roi_gray,
                edges=_edge_image(roi_gray) if use_edge_score else np.empty((0, 0), dtype=np.uint8),
            )
        )
    return candidates


def _best_logo_match(
    frame: np.ndarray,
    logo_template: LogoTemplate,
    roi_candidates: list[RoiCandidate],
    config: dict[str, Any],
) -> tuple[float, str]:
    best_score = 0.0
    best_roi = ""
    logo_gray = logo_template.gray
    logo_edges = logo_template.edges
    template_sizes = _template_sizes(frame, logo_gray, config)
    use_edge_score = bool(config.get("use_edge_score", False))
    masked_color_logos = [
        str(name).casefold()
        for name in config.get("masked_color_logos", DEFAULT_MASKED_COLOR_LOGOS)
    ]
    use_masked_color_score = bool(config.get("use_masked_color_score", False)) and any(
        logo_template.name.startswith(name) for name in masked_color_logos
    )
    masked_color_accept_threshold = float(config.get("masked_color_accept_threshold", 0.98))

    for roi_candidate in roi_candidates:
        roi_gray = roi_candidate.gray
        roi_edges = roi_candidate.edges
        for tpl_width, tpl_height in template_sizes:
            if tpl_width > roi_gray.shape[1] or tpl_height > roi_gray.shape[0]:
                continue

            resized_gray = cv2.resize(logo_gray, (tpl_width, tpl_height), interpolation=cv2.INTER_AREA)
            gray_result = cv2.matchTemplate(roi_gray, resized_gray, cv2.TM_CCOEFF_NORMED)
            _, gray_score, _, _ = cv2.minMaxLoc(gray_result)

            edge_score = 0.0
            gray_component = max(0.0, float(gray_score))
            score = gray_component
            if use_masked_color_score and np.any(logo_template.mask):
                resized_color = cv2.resize(
                    logo_template.color,
                    (tpl_width, tpl_height),
                    interpolation=cv2.INTER_AREA,
                )
                resized_mask = cv2.resize(
                    logo_template.mask,
                    (tpl_width, tpl_height),
                    interpolation=cv2.INTER_NEAREST,
                )
                try:
                    color_result = cv2.matchTemplate(
                        roi_candidate.image,
                        resized_color,
                        cv2.TM_CCORR_NORMED,
                        mask=resized_mask,
                    )
                    color_result = np.nan_to_num(color_result, nan=0.0, posinf=0.0, neginf=0.0)
                    _, color_score, _, _ = cv2.minMaxLoc(color_result)
                    color_component = max(0.0, float(color_score))
                    if color_component >= masked_color_accept_threshold:
                        score = max(score, color_component)
                except cv2.error:
                    pass
            if use_edge_score:
                edge_width = max(8, int(tpl_width * logo_edges.shape[1] / max(1, logo_gray.shape[1])))
                edge_height = max(8, int(tpl_height * logo_edges.shape[0] / max(1, logo_gray.shape[0])))
                if edge_width <= roi_edges.shape[1] and edge_height <= roi_edges.shape[0]:
                    resized_edges = cv2.resize(logo_edges, (edge_width, edge_height), interpolation=cv2.INTER_AREA)
                    if np.any(resized_edges):
                        edge_result = cv2.matchTemplate(roi_edges, resized_edges, cv2.TM_CCOEFF_NORMED)
                        _, edge_score, _, _ = cv2.minMaxLoc(edge_result)
                edge_component = max(0.0, float(edge_score))
                gray_weight = float(config.get("gray_score_weight", 0.90))
                edge_weight = 1.0 - gray_weight
                weighted_score = gray_weight * gray_component + edge_weight * edge_component
                edge_only_threshold = float(config.get("edge_only_threshold", 0.88))
                score = max(weighted_score, edge_component if edge_component >= edge_only_threshold else 0.0)
            if score > best_score:
                best_score = score
                best_roi = roi_candidate.name

    return best_score, best_roi


def _best_template_match(
    frame: np.ndarray,
    logo_templates: list[LogoTemplate],
    config: dict[str, Any],
) -> tuple[LogoTemplate | None, float, str]:
    best_template: LogoTemplate | None = None
    best_score = 0.0
    best_roi = ""
    roi_candidates = _prepared_roi_candidates(frame, config)
    early_accept_threshold = float(config.get("early_accept_threshold", 0.95))

    for logo_template in logo_templates:
        score, roi_name = _best_logo_match(frame, logo_template, roi_candidates, config)
        if score > best_score:
            best_template = logo_template
            best_score = score
            best_roi = roi_name
        if best_score >= early_accept_threshold:
            break

    return best_template, best_score, best_roi


def _matched_logo_templates(
    frame: np.ndarray,
    logo_templates: list[LogoTemplate],
    config: dict[str, Any],
    default_threshold: float,
) -> list[LogoMatch]:
    roi_candidates = _prepared_roi_candidates(frame, config)
    matches_by_platform: dict[str, LogoMatch] = {}

    for logo_template in logo_templates:
        score, roi_name = _best_logo_match(frame, logo_template, roi_candidates, config)
        threshold = _logo_threshold(logo_template.name, config, default_threshold)
        if score < threshold:
            continue

        platform = _canonical_platform_name(logo_template.name)
        logo_match = LogoMatch(
            platform=platform,
            label=platform,
            score=score,
            roi_name=roi_name,
        )
        previous = matches_by_platform.get(platform)
        if previous is None or logo_match.score > previous.score:
            matches_by_platform[platform] = logo_match

    return sorted(matches_by_platform.values(), key=_logo_match_sort_key)


def _detect_facebook_blue_logo(
    frame: np.ndarray,
    config: dict[str, Any],
) -> tuple[float, str]:
    facebook_config = config.get("facebook_color_detection", {})
    if not bool(facebook_config.get("enabled", True)):
        return 0.0, ""

    min_size_ratio = float(facebook_config.get("min_size_ratio", 0.055))
    max_size_ratio = float(facebook_config.get("max_size_ratio", 0.18))
    min_circularity = float(facebook_config.get("min_circularity", 0.20))
    min_blue_fill = float(facebook_config.get("min_blue_fill", 0.36))
    max_blue_fill = float(facebook_config.get("max_blue_fill", 0.76))
    min_blue_saturation = float(facebook_config.get("min_blue_saturation", 170.0))
    min_blue_value = float(facebook_config.get("min_blue_value", 170.0))
    min_white_ratio = float(facebook_config.get("min_white_ratio", 0.08))
    min_center_white_ratio = float(facebook_config.get("min_center_white_ratio", 0.22))
    min_score = float(facebook_config.get("min_score", 0.72))
    height, width = frame.shape[:2]
    short_side = max(1, min(height, width))
    min_side = max(10, int(short_side * min_size_ratio))
    max_side = max(min_side, int(short_side * max_size_ratio))
    best_score = 0.0
    best_roi = ""

    for roi_name, _, _, roi in _candidate_rois(frame, config):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, np.array([90, 70, 70]), np.array([125, 255, 255]))
        kernel = np.ones((3, 3), dtype=np.uint8)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area <= 0:
                continue
            x, y, contour_width, contour_height = cv2.boundingRect(contour)
            side = max(contour_width, contour_height)
            if side < min_side or side > max_side:
                continue
            aspect = contour_width / max(1, contour_height)
            if not 0.72 <= aspect <= 1.38:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            circularity = min(1.0, (4.0 * np.pi * area) / (perimeter * perimeter))
            if circularity < min_circularity:
                continue
            fill_ratio = float(np.count_nonzero(blue_mask[y : y + contour_height, x : x + contour_width])) / max(
                1,
                contour_width * contour_height,
            )
            if fill_ratio < min_blue_fill or fill_ratio > max_blue_fill:
                continue
            crop_hsv = hsv[y : y + contour_height, x : x + contour_width]
            crop_blue_mask = blue_mask[y : y + contour_height, x : x + contour_width]
            _, mean_blue_saturation, mean_blue_value, _ = cv2.mean(crop_hsv, mask=crop_blue_mask)
            if mean_blue_saturation < min_blue_saturation or mean_blue_value < min_blue_value:
                continue
            white_mask = cv2.inRange(crop_hsv, np.array([0, 0, 145]), np.array([179, 95, 255]))
            white_ratio = float(np.count_nonzero(white_mask)) / max(1, contour_width * contour_height)
            center_left = max(0, int(contour_width * 0.30))
            center_right = max(center_left + 1, int(contour_width * 0.75))
            center_white_mask = white_mask[:, center_left:center_right]
            center_area = max(1, center_white_mask.shape[0] * center_white_mask.shape[1])
            center_white_ratio = float(np.count_nonzero(center_white_mask)) / center_area
            if white_ratio < min_white_ratio or center_white_ratio < min_center_white_ratio:
                continue
            score = min(1.0, 0.82 + (0.18 * min(1.0, fill_ratio / max_blue_fill)))
            if score > best_score:
                best_score = score
                best_roi = roi_name

    if best_score < min_score:
        return 0.0, ""
    return best_score, best_roi


def _detection_frame_image(frame: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    max_short_side = int(config.get("max_scan_short_side", 0))
    if max_short_side <= 0:
        return frame
    height, width = frame.shape[:2]
    short_side = min(height, width)
    if short_side <= max_short_side:
        return frame
    scale = max_short_side / short_side
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _selected_frames(frames: list[SampledFrame], config: dict[str, Any]) -> list[SampledFrame]:
    max_frames = int(config.get("max_frames", len(frames)))
    if max_frames <= 0 or len(frames) <= max_frames:
        return frames
    indexes = np.linspace(0, len(frames) - 1, num=max_frames, dtype=int)
    return [frames[index] for index in sorted(set(indexes.tolist()))]


def _detection_platform(evidence: DetectionEvidence) -> str:
    match = re.search(r"watermark:\s*([^;]+)", evidence.text, flags=re.IGNORECASE)
    if match:
        return _canonical_platform_name(match.group(1))
    return "platform"


def _select_visual_detections(
    detections: list[DetectionEvidence],
    max_evidence: int,
) -> list[DetectionEvidence]:
    if len(detections) <= max_evidence:
        return sorted(detections, key=lambda item: item.timestamp_sec)

    ranked = sorted(
        detections,
        key=lambda item: (
            _platform_priority(_detection_platform(item)),
            -(item.confidence or 0.0),
            item.timestamp_sec,
        ),
    )
    selected: list[DetectionEvidence] = []
    selected_platforms: set[str] = set()

    for item in ranked:
        platform = _detection_platform(item)
        if platform in selected_platforms:
            continue
        selected.append(item)
        selected_platforms.add(platform)
        if len(selected) >= max_evidence:
            return sorted(selected, key=lambda evidence: evidence.timestamp_sec)

    for item in ranked:
        if item in selected:
            continue
        selected.append(item)
        if len(selected) >= max_evidence:
            break

    return sorted(selected, key=lambda evidence: evidence.timestamp_sec)


def scan_visual_watermarks(
    frames: list[SampledFrame],
    config: dict[str, Any],
) -> list[DetectionEvidence]:
    watermark_config = config.get("watermark", {}).get("visual_detection", {})
    if not bool(watermark_config.get("enabled", True)):
        return []

    logo_templates = _load_logo_templates(watermark_config)
    if not logo_templates:
        return []

    threshold = float(watermark_config.get("threshold", 0.78))
    max_evidence = max(1, int(watermark_config.get("max_evidence_frames", 5)))
    detections: list[DetectionEvidence] = []

    for frame in _selected_frames(frames, watermark_config):
        detection_image = _detection_frame_image(frame.image, watermark_config)
        frame_matches: dict[str, LogoMatch] = {}

        facebook_score, facebook_roi = _detect_facebook_blue_logo(detection_image, watermark_config)
        if facebook_score >= threshold:
            frame_matches["facebook"] = LogoMatch(
                platform="facebook",
                label="facebook",
                score=facebook_score,
                roi_name=facebook_roi,
            )

        for logo_match in _matched_logo_templates(detection_image, logo_templates, watermark_config, threshold):
            previous = frame_matches.get(logo_match.platform)
            if previous is None or logo_match.score > previous.score:
                frame_matches[logo_match.platform] = logo_match

        for logo_match in sorted(frame_matches.values(), key=_logo_match_sort_key):
            detections.append(
                DetectionEvidence(
                    kind="watermark_visual",
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    text=(
                        f"Off-platform logo visual watermark: {logo_match.label}; "
                        f"score={logo_match.score:.3f}; roi={logo_match.roi_name}"
                    ),
                    confidence=logo_match.score,
                )
            )

    return _select_visual_detections(detections, max_evidence)
