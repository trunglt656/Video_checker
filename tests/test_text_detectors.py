from __future__ import annotations

import unittest

from video_qc_checker.core.models import TextObservation
from video_qc_checker.core.text_detectors import analyze_text_observations


def scan_texts(*texts: str):
    observations = [
        TextObservation(frame_index=index, timestamp_sec=float(index), text=text, confidence=0.95)
        for index, text in enumerate(texts)
    ]
    return analyze_text_observations(observations, ocr_available=True, ocr_engine="unit-test")


class TextDetectorTests(unittest.TestCase):
    def assert_contact_kind(self, texts: list[str], kind: str) -> None:
        result = scan_texts(*texts)
        self.assertTrue(result.contact_detected)
        self.assertIn(kind, {item.kind for item in result.contact_evidence})

    def test_detects_tiktok_text_and_visible_handle(self) -> None:
        result = scan_texts("TikTok @seller_video")

        self.assertTrue(result.watermark_detected)
        self.assertIn("watermark_text", {item.kind for item in result.watermark_evidence})
        self.assertIn("watermark_handle", {item.kind for item in result.watermark_evidence})

    def test_detects_phone_zalo_and_off_platform_phrase(self) -> None:
        result = scan_texts("Inbox Zalo 0912 345 678 de dat hang")

        self.assertTrue(result.contact_detected)
        kinds = {item.kind for item in result.contact_evidence}
        self.assertIn("contact_phone", kinds)
        self.assertIn("contact_keyword", kinds)
        self.assertIn("off_platform_navigation", kinds)

    def test_detects_ocr_confused_phone_number(self) -> None:
        self.assert_contact_kind(["SDT O9I2.345.678"], "contact_phone")

    def test_detects_plain_overlay_phone_number(self) -> None:
        self.assert_contact_kind(["0842057095"], "contact_phone")

    def test_detects_zalo_id_and_address(self) -> None:
        result = scan_texts(
            "Zalo: shop_abc",
            "Dia chi: 12 Nguyen Trai, Quan 1, TP HCM",
        )

        self.assertTrue(result.contact_detected)
        kinds = {item.kind for item in result.contact_evidence}
        self.assertIn("contact_social_id", kinds)
        self.assertIn("contact_address", kinds)

    def test_detects_tiktok_id_and_capcut_text(self) -> None:
        result = scan_texts("TikTok ID: shopreview123", "Made with Cap Cut")

        self.assertTrue(result.watermark_detected)
        kinds = {item.kind for item in result.watermark_evidence}
        self.assertIn("watermark_tiktok_id", kinds)
        self.assertIn("platform_text", kinds)

    def test_detects_facebook_redirect_phrase(self) -> None:
        self.assert_contact_kind(["Dat qua Facebook de nhan uu dai"], "off_platform_navigation")

    def test_detects_external_website_with_buying_context_but_allows_shopee_domains(self) -> None:
        result = scan_texts("Dat hang tai www.badshop.com", "Mua tai shopee.vn/shop/dkharvest")

        self.assertTrue(result.contact_detected)
        self.assertIn("external_website", {item.kind for item in result.contact_evidence})
        self.assertFalse(any("shopee.vn" in item.text for item in result.contact_evidence))

    def test_detects_spaced_external_website_but_allows_spaced_shopee_domain(self) -> None:
        result = scan_texts("Dat hang tai www . badshop . com", "Mua tai shopee . vn/shop/dkharvest")

        self.assertTrue(result.contact_detected)
        self.assertIn("external_website", {item.kind for item in result.contact_evidence})
        self.assertFalse(any("shopee.vn" in item.text for item in result.contact_evidence))

    def test_ignores_product_packaging_text_that_looks_like_contact_noise(self) -> None:
        result = scan_texts(
            "KHONG CHAT BAO QUAN",
            "Chat beo bao hoa/Saturated Fat 0.5g",
            "DK HARVEST WWW.DKHARVEST.COM KHOI LUONG TINH 500g",
        )

        self.assertFalse(result.contact_detected)

    def test_detects_bank_transfer_and_account_number(self) -> None:
        self.assert_contact_kind(
            ["Chuyen khoan truc tiep STK 123456789012 MB Bank"],
            "bank_account",
        )

    def test_detects_bank_account_split_across_same_frame(self) -> None:
        observations = [
            TextObservation(frame_index=10, timestamp_sec=2.0, text="STK", confidence=0.9),
            TextObservation(frame_index=10, timestamp_sec=2.0, text="123456789012", confidence=0.9),
        ]
        result = analyze_text_observations(observations, True, "unit-test")

        self.assertTrue(result.contact_detected)
        self.assertIn("bank_account", {item.kind for item in result.contact_evidence})

    def test_detects_qr_text_prompt(self) -> None:
        self.assert_contact_kind(["Quet ma QR de thanh toan"], "qr_code_text")


if __name__ == "__main__":
    unittest.main()
