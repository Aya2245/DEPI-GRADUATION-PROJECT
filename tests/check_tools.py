"""Small smoke checks for the model-summary tools; no model training occurs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import feature_contract
from src.market import estimate_phone_price, market_summary, recommend_phones


def main():
    contract = feature_contract()
    assert contract["feature_count"] == 38
    assert len(contract["categorical_features"]) == 13
    assert not contract["config_feature_order_matches_model"]
    assert contract["model_api_inference_ready"]
    assert not contract["exact_iter15_parity"]
    summary = market_summary()
    assert len(summary) == 281

    estimate = estimate_phone_price({
        "model_name": "iPhone 13", "storage_gb": 128, "ram_gb": 4,
        "condition": "used", "battery_health": "86%",
    })
    assert estimate["matched_model"] == "apple iphone 13"
    assert estimate["catboost_prediction_used"] is True
    assert estimate["p15"] <= estimate["fair_price"] <= estimate["p85"]
    assert estimate["range_calibrated"] is False

    result = recommend_phones({"budget_max_egp": 30000, "brand": "apple", "top_k": 5})
    assert result["count"] == len(result["results"]) <= 5
    assert all(row["platform"] == "iphone" for row in result["results"])
    assert all(row["listings"] >= 5 for row in result["results"])
    assert all(row["median_fair_price_oof_egp"] <= 30000 for row in result["results"])
    import json
    print(json.dumps({
        "feature_count": contract["feature_count"],
        "cat_indices": contract["categorical_indices"],
        "missing_original_reference_paths": contract["missing_config_paths"],
        "model_count": len(summary),
        "estimate_example": estimate,
        "recommendation_count": result["count"],
        "top_recommendation": result["results"][0] if result["results"] else None,
    }, ensure_ascii=True, default=str))


if __name__ == "__main__":
    main()
