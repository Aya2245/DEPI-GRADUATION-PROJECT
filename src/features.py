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
        "model_api_inference_ready": False,
        "reason": "Feature builder and saved hierarchical/Ridge stack artifacts are required to reproduce all 38 inputs.",
    }
