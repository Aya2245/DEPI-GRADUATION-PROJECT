"""Confirm that Tool 1 loads the saved stack and makes a 38-feature prediction."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import feature_contract
from src.pricing import estimate_phone_price


def main():
    contract = feature_contract()
    assert contract["model_api_inference_ready"]
    result = estimate_phone_price({
        "model_name": "iPhone 13",
        "storage_gb": 128,
        "ram_gb": 4,
        "condition": "used",
        "battery_health": "86%",
    })
    assert result["status"] == "estimated", result
    assert result["catboost_prediction_used"] is True, result
    assert result["exact_iter15_parity"] is False
    assert result["feature_audit"]["feature_count"] == 38
    assert result["feature_audit"]["categorical_feature_count"] == 13
    assert result["p15"] <= result["fair_price"] <= result["p85"]
    print(json.dumps({
        "status": result["status"],
        "matched_model": result["matched_model"],
        "estimator": result["estimate_method"],
        "catboost_prediction_used": result["catboost_prediction_used"],
        "fair_price": result["fair_price"],
        "p15": result["p15"],
        "p85": result["p85"],
        "feature_count": result["feature_audit"]["feature_count"],
        "cat_feature_count": result["feature_audit"]["categorical_feature_count"],
        "exact_iter15_parity": result["exact_iter15_parity"],
        "missing_ad_context": result["feature_audit"]["missing_ad_context"],
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
