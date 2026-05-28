from __future__ import annotations

import unittest

import cv2
import numpy as np

from video_qc_checker.core.qr_detector import scan_qr_codes
from video_qc_checker.core.video_sampler import SampledFrame
from video_qc_checker.core.watermark_detector import DEFAULT_LOGO_DIR, DEFAULT_TIKTOK_LOGO_PATH, scan_visual_watermarks


def watermark_config() -> dict:
    return {
        "watermark": {
            "visual_detection": {
                "enabled": True,
                "threshold": 0.86,
                "min_logo_size_ratio": 0.035,
                "min_logo_side_px": 24,
                "max_logo_size_ratio": 0.24,
                "max_logo_side_px": 260,
                "max_scan_short_side": 420,
                "max_frames": 16,
                "scale_steps": 14,
                "scan_side_regions": True,
                "scan_center_region": True,
                "scan_full_frame": False,
            }
        }
    }


def paste_logo(frame: np.ndarray, logo: np.ndarray, top: int, left: int) -> None:
    height, width = logo.shape[:2]
    roi = frame[top : top + height, left : left + width]
    if logo.ndim == 2:
        roi[:] = cv2.cvtColor(logo, cv2.COLOR_GRAY2BGR)
        return
    if logo.shape[2] == 4:
        alpha = logo[:, :, 3].astype("float32") / 255.0
        bgr = logo[:, :, :3].astype("float32")
        blended = bgr * alpha[:, :, None] + roi.astype("float32") * (1.0 - alpha[:, :, None])
        roi[:] = blended.astype("uint8")
        return
    roi[:] = logo


def draw_facebook_circle(frame: np.ndarray, center: tuple[int, int], radius: int) -> None:
    facebook_blue = (242, 119, 24)
    x, y = center
    cv2.circle(frame, center, radius, facebook_blue, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(frame, (x - 2, y - radius + 8), (x + 9, y + radius), (255, 255, 255), -1)
    cv2.rectangle(frame, (x - radius // 2, y - 4), (x + 9, y + 7), (255, 255, 255), -1)
    cv2.rectangle(frame, (x + 5, y - radius + 8), (x + radius // 2, y - radius + 18), (255, 255, 255), -1)


class VisualDetectorTests(unittest.TestCase):
    def test_detects_tiktok_logo_outside_corners(self) -> None:
        logo = cv2.imread(str(DEFAULT_TIKTOK_LOGO_PATH), cv2.IMREAD_COLOR)
        self.assertIsNotNone(logo)
        logo = cv2.resize(logo, (72, 72), interpolation=cv2.INTER_AREA)
        frame = np.full((720, 405, 3), 245, dtype=np.uint8)
        frame[300:372, 32:104] = logo

        detections = scan_visual_watermarks(
            [SampledFrame(frame_index=30, timestamp_sec=1.0, image=frame)],
            watermark_config(),
        )

        self.assertTrue(detections)
        self.assertEqual("watermark_visual", detections[0].kind)
        self.assertGreaterEqual(detections[0].confidence or 0.0, 0.78)

    def test_detects_non_tiktok_logo_template(self) -> None:
        logo_path = DEFAULT_LOGO_DIR / "logo_capcut.png"
        if not logo_path.exists():
            self.skipTest("CapCut logo fixture is unavailable")
        logo = cv2.imread(str(logo_path), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(logo)
        logo = cv2.resize(logo, (84, 84), interpolation=cv2.INTER_AREA)
        frame = np.full((720, 405, 3), 245, dtype=np.uint8)
        paste_logo(frame, logo, 300, 32)

        detections = scan_visual_watermarks(
            [SampledFrame(frame_index=30, timestamp_sec=1.0, image=frame)],
            watermark_config(),
        )

        self.assertTrue(detections)
        self.assertEqual("watermark_visual", detections[0].kind)
        self.assertIn("capcut", detections[0].text)
        self.assertGreaterEqual(detections[0].confidence or 0.0, 0.78)

    def test_detects_facebook_logo_when_it_appears_between_sampled_frames(self) -> None:
        logo_path = DEFAULT_LOGO_DIR / "logo_facebook.png"
        if not logo_path.exists():
            self.skipTest("Facebook logo fixture is unavailable")
        logo = cv2.imread(str(logo_path), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(logo)
        logo = cv2.resize(logo, (72, 72), interpolation=cv2.INTER_AREA)
        frames = [
            SampledFrame(frame_index=index * 60, timestamp_sec=float(index * 2), image=np.full((720, 405, 3), 245, dtype=np.uint8))
            for index in range(17)
        ]
        paste_logo(frames[5].image, logo, 300, 32)
        config = watermark_config()
        config["watermark"]["visual_detection"]["max_frames"] = 16

        detections = scan_visual_watermarks(frames, config)

        self.assertTrue(detections)
        self.assertEqual("watermark_visual", detections[0].kind)
        self.assertIn("facebook", detections[0].text)
        self.assertEqual(300, detections[0].frame_index)

    def test_detects_facebook_circle_without_white_background(self) -> None:
        frame = np.full((720, 405, 3), 210, dtype=np.uint8)
        draw_facebook_circle(frame, center=(360, 70), radius=26)

        detections = scan_visual_watermarks(
            [SampledFrame(frame_index=360, timestamp_sec=12.0, image=frame)],
            watermark_config(),
        )

        self.assertTrue(detections)
        self.assertIn("facebook", detections[0].text)

    def test_detects_multiple_platform_logos_in_same_frame(self) -> None:
        logo = cv2.imread(str(DEFAULT_TIKTOK_LOGO_PATH), cv2.IMREAD_COLOR)
        self.assertIsNotNone(logo)
        logo = cv2.resize(logo, (72, 72), interpolation=cv2.INTER_AREA)
        frame = np.full((720, 405, 3), 245, dtype=np.uint8)
        frame[300:372, 32:104] = logo
        draw_facebook_circle(frame, center=(360, 70), radius=26)

        detections = scan_visual_watermarks(
            [SampledFrame(frame_index=30, timestamp_sec=1.0, image=frame)],
            watermark_config(),
        )

        texts = [detection.text for detection in detections]
        self.assertTrue(any("tiktok" in text for text in texts))
        self.assertTrue(any("facebook" in text for text in texts))

    def test_ignores_blue_object_without_facebook_mark(self) -> None:
        frame = np.full((720, 405, 3), 245, dtype=np.uint8)
        cv2.circle(frame, (60, 280), 28, (242, 119, 24), -1, lineType=cv2.LINE_AA)

        detections = scan_visual_watermarks(
            [SampledFrame(frame_index=720, timestamp_sec=24.0, image=frame)],
            watermark_config(),
        )

        self.assertEqual([], detections)

    def test_detects_large_instagram_logo(self) -> None:
        logo_path = DEFAULT_LOGO_DIR / "logo_instagram.jpg"
        if not logo_path.exists():
            self.skipTest("Instagram logo fixture is unavailable")
        logo = cv2.imread(str(logo_path), cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(logo)
        logo = cv2.resize(logo, (132, 132), interpolation=cv2.INTER_AREA)
        frame = np.full((1024, 576, 3), 245, dtype=np.uint8)
        paste_logo(frame, logo, 120, 390)

        detections = scan_visual_watermarks(
            [SampledFrame(frame_index=480, timestamp_sec=16.0, image=frame)],
            watermark_config(),
        )

        self.assertTrue(detections)
        self.assertEqual("watermark_visual", detections[0].kind)
        self.assertIn("instagram", detections[0].text)

    def test_does_not_detect_logo_on_blank_frame(self) -> None:
        frame = np.full((720, 405, 3), 245, dtype=np.uint8)

        detections = scan_visual_watermarks(
            [SampledFrame(frame_index=30, timestamp_sec=1.0, image=frame)],
            watermark_config(),
        )

        self.assertEqual([], detections)

    def test_detects_qr_code_visual(self) -> None:
        if not hasattr(cv2, "QRCodeEncoder_create"):
            self.skipTest("OpenCV QRCodeEncoder is unavailable")

        encoder = cv2.QRCodeEncoder_create()
        qr = encoder.encode("https://example.com/pay")
        qr = cv2.resize(qr, (220, 220), interpolation=cv2.INTER_NEAREST)
        frame = np.full((600, 600, 3), 255, dtype=np.uint8)
        frame[180:400, 180:400] = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)

        detections = scan_qr_codes(
            [SampledFrame(frame_index=0, timestamp_sec=0.0, image=frame)],
            {"qr_detection": {"enabled": True}},
        )

        self.assertTrue(detections)
        self.assertEqual("qr_code", detections[0].kind)
        self.assertIn("example.com", detections[0].text)


if __name__ == "__main__":
    unittest.main()
