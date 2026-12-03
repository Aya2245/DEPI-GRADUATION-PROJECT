"""Tests for the config-driven saved CatBoost + stack inference path."""
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_engineering import build_customer_feature_row, load_stack, normalize_condition
from src.market import estimate_phone_price, market_summary


class EstimatePhonePriceTests(unittest.TestCase):
    def inputs(self, model):
        return {"model_name": model, "storage_gb": 128, "ram_gb": 4,
                "condition": "used", "battery_health": "86%"}

    def test_exact_model_runs_saved_catboost_stack(self):
        result = estimate_phone_price(self.inputs("iPhone 13"))
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["resolution_tier"], "exact_model")
        self.assertEqual(result["matched_model_key"], "apple iphone 13")
        self.assertTrue(result["catboost_prediction_used"])
        self.assertFalse(result["exact_iter15_parity"])
        self.assertEqual(result["feature_audit"]["feature_count"], 38)
        self.assertEqual(result["feature_audit"]["categorical_feature_count"], 13)
        self.assertLessEqual(result["p15"], result["fair_price"])
        self.assertLessEqual(result["fair_price"], result["p85"])

    def test_specs_only_model_runs_without_market_summary(self):
        summary_keys = set(market_summary()["canonical_model_key"])
        model = "apple iphone 3g"
        self.assertNotIn(model, summary_keys)
        result = estimate_phone_price(self.inputs(model))
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["resolution_tier"], "specs_only_hierarchical_key")
        self.assertEqual(result["matched_model_key"], "apple|iphone|na|t1")
        self.assertTrue(result["catboost_prediction_used"])

    def test_unseen_model_runs_generic_hierarchical_fallback(self):
        result = estimate_phone_price(self.inputs("MysteryPhone 9000"))
        self.assertEqual(result["status"], "estimated")
        self.assertEqual(result["resolution_tier"], "unseen_model_hierarchical_fallback")
        self.assertEqual(result["matched_model_key"], "other|unknown|na|t0")
        self.assertTrue(result["catboost_prediction_used"])

    def test_missing_seller_slots_are_requested_without_prediction(self):
        result = estimate_phone_price({"model_name": "iPhone 13", "storage_gb": 128})
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(result["missing_fields"], ["ram_gb", "condition", "battery_health"])
        self.assertFalse(result["catboost_prediction_used"])

    def test_feature_schema_matches_config_order_and_string_categories(self):
        config = json.loads((ROOT / "inference_config4.json").read_text(encoding="utf-8-sig"))
        model, _, _ = load_stack()
        row, audit = build_customer_feature_row(
            model_key="apple iphone 13", model_key_feature="apple iphone 13", spec=None,
            storage_gb=128, ram_gb=4, condition="used", battery_health="86%",
        )
        self.assertEqual(row.columns.tolist(), config["feature_list"])
        self.assertEqual(len(config["feature_list"]), 38)
        self.assertEqual(audit["cat_feature_names"], config["cat_features"])
        self.assertTrue(all(isinstance(row.iloc[0][key], str) for key in config["cat_features"]))
        self.assertEqual(len(model.feature_names_), 38)
        self.assertEqual(audit["catboost_feature_order"], model.feature_names_)

    def test_condition_mapping_and_optional_seller_details_reach_stack(self):
        self.assertEqual(normalize_condition("نظيف جداً")[0], "Excellent")
        self.assertEqual(normalize_condition("حالة كويسة")[0], "Good")
        self.assertEqual(normalize_condition("فيه خدوش كتير")[0], "Fair")
        result = estimate_phone_price({**self.inputs("iPhone 13"), "condition": "نظيف جداً",
                                       "has_box": True, "has_warranty": True})
        self.assertEqual(result["feature_audit"]["condition_category"], "Excellent")
        self.assertIn("Excellent", result["feature_audit"]["text_stack_input"])
        self.assertIn("بالكرتونة", result["feature_audit"]["text_stack_input"])
        self.assertIn("بالضمان", result["feature_audit"]["text_stack_input"])
        self.assertNotIn("box", result["missing_ad_context"])
        self.assertNotIn("warranty", result["missing_ad_context"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
