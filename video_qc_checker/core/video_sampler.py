from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import FrameRef, VideoMetadata


@dataclass
class SampledFrame:
    frame_index: int
    timestamp_sec: float
    image: np.ndarray

    @property
    def ref(self) -> FrameRef:
        return FrameRef(frame_index=self.frame_index, timestamp_sec=self.timestamp_sec)


class VideoReadError(RuntimeError):
    pass


def read_video_metadata(video_path: str | Path) -> VideoMetadata:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoReadError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / fps if fps > 0 else 0.0
    cap.release()
    return VideoMetadata(width=width, height=height, fps=fps, frame_count=frame_count, duration_sec=duration)


def _sample_times(duration_sec: float, interval_sec: float, max_frames: int) -> list[float]:
    if duration_sec <= 0:
        return [0.0]

    interval = max(interval_sec, 0.25)
    times = [0.0]
    current = interval
    while current < duration_sec:
        times.append(current)
        current += interval

    last = max(0.0, duration_sec - 0.1)
    if all(abs(t - last) > 0.5 for t in times):
        times.append(last)

    if len(times) > max_frames:
        indexes = np.linspace(0, len(times) - 1, num=max_frames, dtype=int)
        times = [times[i] for i in sorted(set(indexes.tolist()))]

    return times


def sample_video_frames(
    video_path: str | Path,
    interval_sec: float = 2.0,
    max_frames: int = 24,
) -> tuple[VideoMetadata, list[SampledFrame]]:
    metadata = read_video_metadata(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoReadError(f"Cannot open video: {video_path}")

    frames: list[SampledFrame] = []
    for timestamp_sec in _sample_times(metadata.duration_sec, interval_sec, max_frames):
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        frame_index = int(round(timestamp_sec * metadata.fps)) if metadata.fps > 0 else len(frames)
        frames.append(SampledFrame(frame_index=frame_index, timestamp_sec=timestamp_sec, image=frame))

    cap.release()
    if not frames:
        raise VideoReadError(f"No frames could be sampled from: {video_path}")

    return metadata, frames


def save_frame(frame: SampledFrame, output_path: str | Path) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), frame.image)
    return str(path.resolve())
