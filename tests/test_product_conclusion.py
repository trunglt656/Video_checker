from __future__ import annotations

import unittest

from video_qc_checker.core.models import NEED_MANUAL_REVIEW, PRODUCT_MATCH, PRODUCT_NOT_MATCH, ProductMatchResult
from video_qc_checker.core.qc_engine import _with_product_match_conclusion


def config() -> dict:
    return {
        "product_matching": {
            "match_mode": "same_type",
            "min_coverage": 0.08,
        },
        "thresholds": {
            "opencv_product_match": {
                "hard_fail": 0.18,
            }
        },
    }


def product_match(score: float, coverage: float, method: str = "openclip_image_similarity") -> ProductMatchResult:
    return ProductMatchResult(
        method=method,
        score=score,
        max_score=score,
        top_k_avg_score=score,
        coverage=coverage,
        pass_threshold=0.72,
        fail_threshold=0.55,
        frame_positive_threshold=0.68,
    )


class ProductConclusionTests(unittest.TestCase):
    def test_marks_product_match_when_score_and_coverage_pass(self) -> None:
        result = _with_product_match_conclusion(product_match(0.80, 0.50), config())

        self.assertTrue(result.matches_reference)
        self.assertEqual(PRODUCT_MATCH, result.verdict)
        self.assertIn("Video dung voi anh san pham", result.conclusion)

    def test_marks_product_mismatch_when_score_fails(self) -> None:
        result = _with_product_match_conclusion(product_match(0.40, 0.50), config())

        self.assertFalse(result.matches_reference)
        self.assertEqual(PRODUCT_NOT_MATCH, result.verdict)
        self.assertIn("Video khong dung voi anh san pham", result.conclusion)

    def test_marks_manual_review_for_borderline_score(self) -> None:
        result = _with_product_match_conclusion(product_match(0.60, 0.50), config())

        self.assertIsNone(result.matches_reference)
        self.assertEqual(NEED_MANUAL_REVIEW, result.verdict)

    def test_marks_manual_review_for_low_coverage(self) -> None:
        result = _with_product_match_conclusion(product_match(0.80, 0.01), config())

        self.assertIsNone(result.matches_reference)
        self.assertEqual(NEED_MANUAL_REVIEW, result.verdict)
        self.assertIn("coverage", result.conclusion)


if __name__ == "__main__":
    unittest.main()
