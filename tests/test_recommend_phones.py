"""Acceptance tests for the model-level market-summary recommender."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.market import market_summary, recommend_phones
from src.ranker import rank_model_rows


class RecommendPhonesTests(unittest.TestCase):
    def test_budget_brand_top_k_and_min_listing_filter(self):
        result = recommend_phones(30000, brand="apple", top_k=5)
        self.assertGreater(result["count"], 0)
        self.assertLessEqual(result["count"], 5)
        for row in result["results"]:
            self.assertTrue(row["canonical_model_key"].startswith("apple "))
            self.assertLessEqual(row["median_asking_price_egp"], 30000)
            self.assertGreaterEqual(row["listings"], 5)

    def test_storage_filter_uses_available_spec_bound(self):
        result = recommend_phones(40000, min_storage=256, brand="آبل", top_k=10)
        self.assertGreater(result["count"], 0)
        for row in result["results"]:
            self.assertGreaterEqual(row["storage_max_gb"], 256)

    def test_dict_interface_remains_supported(self):
        result = recommend_phones({"budget_max_egp": 30000, "brand": "apple", "storage_min_gb": 128, "top_k": 3})
        self.assertLessEqual(result["count"], 3)
        self.assertTrue(all(row["storage_max_gb"] >= 128 for row in result["results"]))

    def test_compound_score_matches_documented_formula(self):
        raw = market_summary().copy()
        candidate = raw[raw["canonical_model_key"].eq("apple iphone 13")]
        ranked = rank_model_rows(candidate, min_listings=1)
        self.assertEqual(len(ranked), 1)
        row = ranked.iloc[0]
        expected_deal = (row["median_fair_price_oof_egp"] - row["median_asking_price_egp"]) / row["median_fair_price_oof_egp"]
        expected_rank = 0.5 * row["deal_component"] + 0.3 * row["specs_score"] + 0.2 * row["listing_count_score"]
        self.assertAlmostEqual(row["deal_score"], expected_deal)
        self.assertAlmostEqual(row["rank_score"], expected_rank)

    def test_budget_uses_asking_price_while_fair_price_only_scores_the_deal(self):
        row = market_summary().set_index("canonical_model_key").loc["apple iphone 13"]
        self.assertGreater(row["median_fair_price_oof_egp"], row["median_asking_price_egp"])
        result = recommend_phones(float(row["median_asking_price_egp"]), brand="apple", top_k=20)
        names = {item["canonical_model_key"] for item in result["results"]}
        self.assertIn("apple iphone 13", names)

    def test_deal_score_is_not_clipped_away_from_the_formula(self):
        raw = market_summary().copy()
        candidate = raw[raw["canonical_model_key"].eq("honor robot")]
        ranked = rank_model_rows(candidate, min_listings=1)
        row = ranked.iloc[0]
        expected = (row["median_fair_price_oof_egp"] - row["median_asking_price_egp"]) / row["median_fair_price_oof_egp"]
        self.assertLess(expected, -1)
        self.assertAlmostEqual(row["deal_score"], expected)

    def test_invalid_arguments_fail_clearly(self):
        for budget, storage, top_k in [(0, None, 5), (10000, 0, 5), (10000, None, 0), (10000, None, 21)]:
            with self.subTest(budget=budget, storage=storage, top_k=top_k):
                with self.assertRaises(ValueError):
                    recommend_phones(budget, min_storage=storage, top_k=top_k)

    def test_missing_budget_criteria_return_empty_results(self):
        result = recommend_phones(100, brand="apple", top_k=5)
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["results"], [])




if __name__ == "__main__":
    unittest.main(verbosity=2)
