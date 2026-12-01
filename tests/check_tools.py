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
    assert "artifacts/final_hierarchical_maps.joblib" in contract["missing_config_paths"]
    summary = market_summary()
    assert len(summary) == 281

    estimate = estimate_phone_price("iPhone 13")
    assert estimate["phone_model"] == "apple iphone 13"
    assert estimate["p15"] <= estimate["median"] <= estimate["p85"]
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
        "missing_inference_artifacts": contract["missing_config_paths"],
        "model_count": len(summary),
        "estimate_example": estimate,
        "recommendation_count": result["count"],
        "top_recommendation": result["results"][0] if result["results"] else None,
    }, ensure_ascii=True, default=str))


if __name__ == "__main__":
    main()
