"""Regression test for selecting one model after a completed buy search."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.conversation import ConversationManager
from src.schemas import CustomerSlots


class FakeLLM:
    def extract_slots(self, *args, **kwargs):
        raise AssertionError("A selected result should be handled without re-extracting slots")

    def compose_reply(self, message, result, intent, slots):
        row = result["selected_recommendation"]
        return f"اختيارك {row['model']} وسعره العادل المسجل {row['fair_price_egp']} جنيه."


class SellLLM:
    def extract_slots(self, *args, **kwargs):
        return CustomerSlots(
            intent="sell", model_name="Samsung A51", storage_gb=128, ram_gb=8,
            condition="مستعمل", battery_health="80%",
            provided_fields=["intent", "model_name", "storage_gb", "ram_gb", "condition", "battery_health"],
        )

    def compose_reply(self, *args, **kwargs):
        raise AssertionError("Completed selling prices must use the price-only template")


class ConversationSelectionTests(unittest.TestCase):
    def test_model_name_selects_only_that_previous_result(self):
        selected = {
            "model": "samsung a 07", "median_asking_price_egp": 7800,
            "fair_price_egp": 8888, "fair_range_egp": [6681, 11347], "listings": 21,
        }
        other = {"model": "samsung s 21 ultra", "fair_price_egp": 17874}
        state = {
            "slots": {"intent": "buy", "budget_max": 20000, "brand": "samsung",
                      "min_storage_gb": 128, "min_ram_gb": 8},
            "pending_field": None, "turns": 6, "asked": {}, "completed": True,
            "last_results": [selected, other],
        }
        manager = ConversationManager(llm=FakeLLM(), recommend_tool=lambda **_: [])
        turn = manager.turn("samsung a07", state)
        self.assertEqual(turn.status, "answered")
        self.assertEqual(turn.payload["selected_recommendation"]["model"], "samsung a 07")
        self.assertIn("samsung a 07", turn.reply_ar)
        self.assertNotIn("samsung s 21 ultra", turn.reply_ar)
        self.assertTrue(turn.llm_reply_used)
        self.assertEqual(len(turn.session_state["last_results"]), 2)

    def test_selling_reply_contains_only_price_and_range(self):
        manager = ConversationManager(
            llm=SellLLM(),
            price_tool=lambda _: {"status": "estimated", "fair_price": 12172, "p15": 9178, "p85": 15588},
            recommend_tool=lambda **_: [],
        )
        turn = manager.turn("عايزة أبيع Samsung A51 128GB رام 8 مستعمل والبطارية 80%")
        self.assertEqual(
            turn.reply_ar,
            "السعر التقديري للموبايل: 12172 جنيه تقريبًا\nالسعر ممكن يكون في حدود 9178 لـ 15588 جنيه.",
        )
        self.assertFalse(turn.llm_reply_used)


if __name__ == "__main__":
    unittest.main(verbosity=2)
