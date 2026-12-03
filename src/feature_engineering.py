"""Config-driven customer inference adapter for the saved Iter 15 stack.

The original listing-level feature builder is not part of the delivered files.
This module therefore builds an explicitly approximate seller row, while using
the saved CatBoost, TF-IDF Ridge, target-encoding maps, and verified specs.
"""
from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.sparse import hstack

from .features import ROOT, inference_config


@lru_cache(maxsize=1)
def load_stack():
    config = inference_config()
    model = CatBoostRegressor()
    model.load_model(str(ROOT / config["catboost_model"]))
    ridge = joblib.load(ROOT / config["ridge_stack"])
    hierarchical = joblib.load(ROOT / config["hierarchical_maps"])
    if set(model.feature_names_) != set(config["feature_list"]) or len(model.feature_names_) != len(config["feature_list"]):
        raise ValueError("CatBoost feature names do not match inference_config4.json")
    cat_names = [model.feature_names_[i] for i in model.get_cat_feature_indices()]
    if cat_names != config["cat_features"]:
        raise ValueError("CatBoost categorical features do not match inference_config4.json")
    return model, ridge, hierarchical


def _as_float(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _battery_numeric(value):
    if value is None:
        return np.nan
    match = re.search(r"(?<!\d)(100|[1-9]?\d)(?:\s*%)?", str(value))
    return float(match.group(1)) if match else np.nan


def normalize_condition(value) -> tuple[str, str]:
    """Map seller wording to one of the model's documented training labels."""
    raw = str(value or "").strip()
    text = unicodedata.normalize("NFKD", raw.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).replace("ـ", "")
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    excellent = ("excellent", "like new", "like-new", "mint", "pristine", "brand new", "new", "جديد",
                 "نظيف جدا", "نضيف جدا", "ممتاز", "زي الجديد", "كالجديد", "بدون خدوش")
    fair = ("fair", "poor", "heavy scratch", "many scratches", "damaged", "broken", "needs repair",
            "خدوش كتير", "خدوش كثيرة", "مخدوش", "مكسور", "تالف", "محتاج صيانة", "حالة سيئة")
    good = ("good", "used", "normal", "نظيف", "نضيف", "جيد", "كويس", "مستعمل", "حالة جيدة", "خدوش بسيطة", "خدش بسيط")
    if not raw:
        return "unknown", ""
    if any(term in text for term in excellent):
        return "Excellent", raw
    if any(term in text for term in fair):
        return "Fair", raw
    if any(term in text for term in good):
        return "Good", raw
    return "Good", raw


def _family_parts(model_key: str, spec: pd.Series | None = None):
    values = spec.to_dict() if spec is not None else {}
    tokens = model_key.casefold().replace("|", " ").split()
    brand = str(values.get("brand") or (tokens[0] if tokens else "other")).casefold()
    family = str(values.get("family") or (tokens[1] if len(tokens) > 1 else "unknown")).casefold()
    series = str(values.get("series_stem") or family).casefold()
    generation = _as_float(values.get("gen_number"))
    if not math.isfinite(generation):
        generation = next((float(int(t)) for t in tokens[1:] if t.isdigit()), 0.0)
    if brand == "apple" and "iphone" in tokens:
        family = series = "iphone"
    elif brand == "samsung":
        family = "galaxy"
        for stem in ("a", "s", "m", "z", "note", "f"):
            if stem in tokens:
                series = f"galaxy_{stem}"
                break
    return brand, family, series, int(generation) if math.isfinite(generation) else 0


def _ridge_logprice(text: str, bundle: dict) -> float:
    word = bundle["word"].transform([text])
    char = bundle["char"].transform([text])
    return float(bundle["ridge"].predict(hstack([word, char], format="csr"))[0])


def _hierarchical_logprice(bundle, model_key, canonical_key, brand, family, series, generation, tier_rank,
                           form_factor, chip_tier, release_year, storage_gb):
    maps = bundle["maps"]
    rank = "nan" if not math.isfinite(tier_rank) else str(int(tier_rank))
    gen = str(int(generation))
    storage_keys = ["-1.0"] if not math.isfinite(storage_gb) else [f"{storage_gb:.1f}", str(int(storage_gb))]
    candidates = {
        6: [f"{key}|{storage}" for key in (canonical_key, model_key) for storage in storage_keys],
        5: [canonical_key, model_key],
        4: [f"{brand}|{family}|{gen}", f"{brand}|{series}|{gen}", f"{brand}|{family}|{rank}", f"{brand}|{series}|{rank}", f"{brand}|{family}", f"{brand}|{series}"],
        3: [f"{brand}|{family}|{gen}", f"{brand}|{series}|{gen}", f"{brand}|{family}|{rank}"],
        2: [f"{brand}|{rank}"],
        1: [rank],
    }
    for index in range(min(6, len(maps) - 1), 0, -1):
        for key in candidates.get(index, []):
            if key in maps[index]:
                return float(maps[index][key]), f"hierarchical_map_{index}"
    year = int(release_year) if math.isfinite(release_year) else None
    year_band = "yearpre2014" if year is not None and year < 2014 else "year2014_2017" if year is not None and year <= 2017 else "year2018_2020" if year is not None and year <= 2020 else "year2021_2023" if year is not None and year <= 2023 else "year2024_2026"
    if math.isfinite(chip_tier):
        for key in (f"{form_factor}|chip{chip_tier:.1f}|{year_band}", f"{form_factor}|chip-{chip_tier:.1f}|{year_band}"):
            if key in maps[0]:
                return float(maps[0][key]), "hardware_prior"
    return float(bundle["global"]), "global_prior"


def build_customer_feature_row(*, model_key: str, spec: pd.Series | None, storage_gb: int | None,
                               ram_gb: int | None, condition: str | None, battery_health,
                               model_key_feature: str | None = None, model_name: str | None = None,
                               has_box: bool | None = None, has_warranty: bool | None = None):
    model, ridge, hierarchy = load_stack()
    config = inference_config()
    values = spec.to_dict() if spec is not None else {}
    canonical_key = model_key
    feature_key = model_key_feature or model_key
    brand, family, series, generation = _family_parts(canonical_key, spec)
    form_factor = str(values.get("form_factor") or "unknown").casefold()
    tier_rank = _as_float(values.get("tier_rank"))
    chip_tier = _as_float(values.get("spec_chip_tier"))
    release_year = _as_float(values.get("spec_release_year", values.get("release_year")))
    chosen_storage, chosen_ram = _as_float(storage_gb), _as_float(ram_gb)
    if not math.isfinite(chosen_storage): chosen_storage = _as_float(values.get("base_storage_gb"))
    if not math.isfinite(chosen_ram): chosen_ram = _as_float(values.get("base_ram_gb"))
    condition_category, condition_detail = normalize_condition(condition)
    battery_value = _battery_numeric(battery_health)
    seller_text = " ".join(str(x) for x in (
        model_name or canonical_key,
        f"{int(chosen_storage)}GB" if math.isfinite(chosen_storage) else "",
        f"{int(chosen_ram)}GB RAM" if math.isfinite(chosen_ram) else "",
        condition_category if condition_category != "unknown" else "",
        condition_detail if condition_detail.casefold() != condition_category.casefold() else "",
        f"{int(battery_value)}% battery" if math.isfinite(battery_value) else "",
        "بالكرتونة box included" if has_box is True else "بدون كرتونة no box" if has_box is False else "",
        "بالضمان warranty included" if has_warranty is True else "بدون ضمان no warranty" if has_warranty is False else "",
    ) if str(x).strip())
    ridge_value = _ridge_logprice(seller_text, ridge)
    hierarchy_value, hierarchy_source = _hierarchical_logprice(
        hierarchy, feature_key, canonical_key, brand, family, series, generation, tier_rank,
        form_factor, chip_tier, release_year, chosen_storage)
    values_row = {
        "location": "unknown", "brand": brand, "family": family, "scope": "GENUINE_PHONE", "tax_status": "unknown",
        "condition_text": condition_category, "model_key": feature_key,
        "series_stem": series, "listing_type": "unknown", "loc_area": "unknown", "form_factor": form_factor,
        "chipsets": str(values.get("chipsets") or "unknown"), "use_case_tags": str(values.get("use_case_tags") or "unknown"),
        "gen_number": float(generation) if generation else np.nan, "tier_rank": tier_rank,
        "storage_safe_feature": chosen_storage, "ram_safe_feature": chosen_ram,
        "storage_missing": float(not math.isfinite(chosen_storage)), "ram_missing": float(not math.isfinite(chosen_ram)),
        "battery_health_text": _battery_numeric(battery_health), "has_5g_text": _as_float(values.get("spec_hw_5g")),
        # These are numeric CatBoost features in the saved model; unknown is
        # represented as NaN to respect the trained numeric schema.
        "warranty": 1.0 if has_warranty is True else 0.0 if has_warranty is False else np.nan,
        "box": 1.0 if has_box is True else 0.0 if has_box is False else np.nan,
        "exchange": np.nan, "dual_sim": np.nan,
        "spec_release_year": release_year, "device_age": _as_float(values.get("device_age")),
        "spec_chip_tier": chip_tier, "spec_chip_nm": _as_float(values.get("spec_chip_nm")),
        "spec_battery_mah": _as_float(values.get("spec_battery_mah", values.get("battery_mah"))),
        "spec_screen_in": _as_float(values.get("spec_screen_in", values.get("screen_in"))),
        "spec_hw_5g": _as_float(values.get("spec_hw_5g")),
        "ram_min_gb": _as_float(values.get("ram_min_gb")), "ram_max_gb": _as_float(values.get("ram_max_gb")),
        "storage_min_gb": _as_float(values.get("storage_min_gb")), "storage_max_gb": _as_float(values.get("storage_max_gb")),
        "hierarchical_te_logprice": hierarchy_value, "tfidf_ridge_logprice": ridge_value,
    }
    # Public feature frame follows config exactly; the CatBoost call below is
    # explicitly reordered to its saved model feature order by column name.
    frame = pd.DataFrame([{name: values_row.get(name, np.nan) for name in config["feature_list"]}], columns=config["feature_list"])
    for name in config["cat_features"]:
        frame[name] = frame[name].map(lambda x: "unknown" if pd.isna(x) else str(x))
    cats_are_strings = all(isinstance(frame.iloc[0][name], str) for name in config["cat_features"])
    if not cats_are_strings:
        raise TypeError("Categorical features must be strings")
    missing_context = ["location", "loc_area", "listing_type", "tax_status"]
    if has_warranty is None: missing_context.append("warranty")
    if has_box is None: missing_context.append("box")
    missing_context.extend(["exchange", "dual_sim"])
    audit = {
        "text_stack_input": seller_text, "condition_category": condition_category,
        "condition_input": condition, "ridge_logprice": ridge_value,
        "hierarchical_logprice": hierarchy_value, "hierarchical_source": hierarchy_source,
        "cat_feature_names": list(config["cat_features"]), "missing_ad_context": missing_context,
        "feature_order": list(config["feature_list"]), "catboost_feature_order": list(model.feature_names_),
        "feature_count": len(config["feature_list"]), "categorical_feature_count": len(config["cat_features"]),
        "categorical_values_are_strings": cats_are_strings,
    }
    return frame, audit


def predict_customer_price(**kwargs):
    model, _, _ = load_stack()
    frame, audit = build_customer_feature_row(**kwargs)
    pred_log = float(model.predict(frame.loc[:, model.feature_names_])[0])
    q = inference_config()["interval_log_residual_quantiles"]
    return {"pred_log_price": pred_log, "fair_price": float(math.exp(pred_log)),
            "p15": float(math.exp(pred_log + float(q["q15"]))),
            "p85": float(math.exp(pred_log + float(q["q85"]))), "feature_audit": audit}
