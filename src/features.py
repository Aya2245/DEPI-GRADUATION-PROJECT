"""Model feature contract and checks for the preserved Iter 15 CatBoost file."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "inference_config4.json"


@lru_cache(maxsize=1)
def inference_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))


def feature_contract() -> dict:
    config = inference_config()
    model_path = ROOT / config["catboost_model"]
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    model_features = model.feature_names_
    config_features = config["feature_list"]
    if len(model_features) != len(config_features) or set(model_features) != set(config_features):
        raise ValueError("CatBoost and inference config feature names differ")
    model_cat_names = [model_features[i] for i in model.get_cat_feature_indices()]
    if model_cat_names != config["cat_features"]:
        raise ValueError("CatBoost categorical feature order differs from inference config")
    required_stack = [config["catboost_model"], config["hierarchical_maps"], config["ridge_stack"], config["phone_specs_clean"], config["phone_specs_reference"]]
    missing_stack = [path for path in required_stack if not (ROOT / path).is_file()]
    adapter_path = ROOT / "src" / "feature_engineering.py"
    contract_valid = (config.get("pipeline_version") == 4 and config.get("iteration") == 15
                      and config.get("feature_iteration") == 6 and config.get("offline_only") is True)
    prediction_ready = not missing_stack and adapter_path.is_file() and contract_valid
    return {
        "model_path": str(model_path.relative_to(ROOT)),
        "iteration": config["iteration"],
        "features": model_features,
        "categorical_features": config["cat_features"],
        "categorical_indices": model.get_cat_feature_indices(),
        "config_feature_order_matches_model": model_features == config_features,
        "feature_count": len(model_features),
        "config_paths": {
            "catboost_model": config["catboost_model"],
            "hierarchical_maps": config["hierarchical_maps"],
            "ridge_stack": config["ridge_stack"],
            "phone_specs_reference": config["phone_specs_reference"],
            "phone_specs_clean": config["phone_specs_clean"],
        },
        "missing_config_paths": [
            value for key, value in config.items()
            if key in {"catboost_model", "hierarchical_maps", "ridge_stack", "phone_specs_reference", "phone_specs_clean"}
            and not (ROOT / value).is_file()
        ],
        "model_api_inference_ready": prediction_ready,
        "exact_iter15_parity": False,
        "config_contract_valid": contract_valid,
        "missing_stack_paths": missing_stack,
        "reason": "Saved CatBoost and stack are executable through the customer-level adapter; original listing feature builder and raw ad inputs are absent, so exact Iter 15 parity is unverified.",
    }
