"""Acceptance tests for the edited model-level ranker in src/ranker.py."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.market import load_frames, recommend_phones
from src.ranker import score_models


class EditedRankerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market, cls.specs = load_frames()

    def test_market_source_is_model_summary_not_individual_ads(self):
        self.assertEqual(len(self.market), 281)
        self.assertEqual(self.market["canonical_model_key"].nunique(), 281)
        self.assertEqual(int(self.market["listings"].sum()), 3922)

    def test_results_obey_budget_brand_storage_minimum_sample_and_order(self):
        budget = 30000
        min_storage = 128
        result = recommend_phones(
            self.market, self.specs, budget_max=budget, brand="apple",
            min_storage_gb=min_storage, min_listings=5, top_k=5,
        )
        self.assertEqual(len(result), 5)
        for row in result:
            self.assertEqual(row["brand"], "apple")
            self.assertLessEqual(row["median_asking_price_egp"], budget)
            self.assertGreaterEqual(row["specs"]["storage_options_gb"][1], min_storage)
            self.assertGreaterEqual(row["listings"], 5)
        scores = [row["rank_score"] for row in result]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_ram_filter_obeys_requested_minimum(self):
        result = recommend_phones(
            self.market, self.specs, budget_max=50000, brand="apple",
            min_storage_gb=128, min_ram_gb=6, top_k=10,
        )
        self.assertTrue(result)
        for row in result:
            self.assertGreaterEqual(row["specs"]["ram_max_gb"], 6)
            self.assertLessEqual(row["median_asking_price_egp"], 50000)
            self.assertEqual(row["brand"], "apple")

    def test_ram_filter_returns_empty_if_no_model_can_meet_it(self):
        result = recommend_phones(
            self.market, self.specs, budget_max=1000000, min_ram_gb=1000,
        )
        self.assertEqual(result, [])

    def test_invalid_ram_minimum_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "min_ram_gb must be positive"):
            recommend_phones(self.market, self.specs, budget_max=50000, min_ram_gb=0)

    def test_low_listing_models_are_removed_before_recommendation(self):
        result = recommend_phones(self.market, self.specs, 200000, top_k=20, min_listings=5)
        self.assertTrue(result)
        self.assertTrue(all(row["listings"] >= 5 for row in result))
        self.assertFalse(any(row["model"] == "honor robot" for row in result))

    def test_rank_score_uses_declared_weighted_components(self):
        scored = score_models(self.market, min_listings=5)
        expected = (
            0.5 * scored["deal_component"]
            + 0.3 * scored["specs_score"]
            + 0.2 * scored["listing_count_score"]
        )
        self.assertTrue((scored["rank_score"] - expected).abs().lt(1e-12).all())

    def test_impossible_budget_returns_no_recommendations(self):
        result = recommend_phones(self.market, self.specs, 100, brand="apple")
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
