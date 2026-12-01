"""Tests for standalone Tool 1 using the available model-level market summary."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pricing import estimate_phone_price


class EstimatePhonePriceTests(unittest.TestCase):
    def test_iphone_shorthand_and_storage_suffix_resolve(self):
        result = estimate_phone_price("iPhone 13 128GB")
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["matched_model"], "apple iphone 13")
        self.assertEqual(result["storage_gb_requested"], 128)
        self.assertIn(128, result["storage_options_gb"])
        self.assertEqual(result["confidence"]["level"], "medium")
        self.assertLessEqual(result["confidence"]["score"], 0.70)
        self.assertLessEqual(result["p15"], result["fair_price"])
        self.assertLessEqual(result["fair_price"], result["p85"])
        self.assertIsInstance(result["confidence"], dict)
        self.assertGreater(result["listing_count"], 0)

    def test_arabic_brand_model_resolves(self):
        result = estimate_phone_price("سامسونج A56")
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["matched_model"], "samsung a 56")

    def test_dict_inputs_are_accepted_and_unmodelled_fields_are_disclosed(self):
        result = estimate_phone_price({
            "model_name": "iphone 12 pro",
            "storage_gb": 128,
            "condition": 2,
            "battery_health": 86,
        })
        self.assertEqual(result["matched_model"], "apple iphone 12 pro")
        self.assertEqual(result["storage_gb_requested"], 128)
        self.assertEqual(len(result["unsupported_inputs"]), 3)
        self.assertEqual(result["estimate_method"], "model-level OOF market summary (CatBoost row inference unavailable)")

    def test_invalid_storage_returns_clarification_without_fabricated_price(self):
        result = estimate_phone_price("iPhone 13", storage_gb=999)
        self.assertEqual(result["status"], "needs_clarification")
        self.assertIsNone(result["fair_price"])
        self.assertIn(128, result["suggestions"])

    def test_unknown_model_returns_no_price(self):
        result = estimate_phone_price("imaginary phone model 9000")
        self.assertEqual(result["status"], "needs_clarification")
        self.assertIsNone(result["matched_model"])
        self.assertIsNone(result["fair_price"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
