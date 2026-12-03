"""Transparent price and recommendation tools for the Iter 15 deliverables.

Pricing runs the saved CatBoost + Ridge + hierarchical stack on a customer-level
approximation, with explicit disclosure that the original listing feature
builder and raw ad context are unavailable. Recommendation remains model-level.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "inference_config4.json"
SUMMARY_PATH = ROOT / "data" / "model_market_summary4.csv"
SPECS_PATH = ROOT / "data" / "phone_specs_by_model_clean.csv"


class MarketDataError(RuntimeError):
    pass


class PhoneModelNotFound(LookupError):
    def __init__(self, query: str, suggestions: list[str] | None = None):
        self.query = query
        self.suggestions = suggestions or []
        super().__init__(f"Model not found in the supplied market summary: {query}")


def _normalize(value: object) -> str:
    text = str(value or "").lower().translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"))
    aliases = {
        "سامسونج": "samsung", "سامسنج": "samsung",
        "آيفون": "iphone", "ايفون": "iphone", "آبل": "apple", "ابل": "apple",
        "شاومي": "xiaomi", "شياومي": "xiaomi", "ريدمي": "redmi", "بوكو": "poco",
        "ريلمي": "realme", "هونر": "honor", "جوجل": "google", "بيكسل": "pixel",
        "انفينيكس": "infinix", "إنفينيكس": "infinix", "تكنو": "tecno", "هواوي": "huawei",
    }
    for source, target in aliases.items():
        text = text.replace(source, target)
    text = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


@lru_cache(maxsize=1)
def market_summary() -> pd.DataFrame:
    if not SUMMARY_PATH.is_file():
        raise MarketDataError(f"Market summary is missing: {SUMMARY_PATH.name}")
    frame = pd.read_csv(SUMMARY_PATH)
    required = {
        "canonical_model_key", "listings", "median_fair_price_oof_egp",
        "fair_price_p15_mean_egp", "fair_price_p85_mean_egp", "spec_match_status",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise MarketDataError(f"Market summary lacks required columns: {missing}")
    frame["canonical_model_key"] = frame["canonical_model_key"].fillna("").astype(str)
    for col in required - {"canonical_model_key", "spec_match_status"}:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


@lru_cache(maxsize=1)
def supported_brands() -> list[str]:
    """Brands with at least one model in the actual recommendation summary."""
    if not SPECS_PATH.is_file():
        return []
    specs = pd.read_csv(SPECS_PATH, encoding="utf-8-sig")
    market_keys = set(market_summary()["canonical_model_key"])
    matched = specs[specs["canonical_model_key"].isin(market_keys)]
    return sorted(matched["brand"].dropna().astype(str).str.strip().str.casefold().unique().tolist())


def resolve_model(query: str) -> pd.Series:
    q = _normalize(query)
    if not q:
        raise PhoneModelNotFound(query)
    frame = market_summary()
    keys = frame["canonical_model_key"].tolist()
    norm_keys = [_normalize(key) for key in keys]
    q_compact = q.replace(" ", "")
    key_compact = [key.replace(" ", "") for key in norm_keys]

    exact = [i for i, key in enumerate(norm_keys) if key == q]
    if not exact:
        # Accept common customer shorthand such as "iPhone 13 Pro" for
        # canonical "apple iphone 13 pro"; longest token match wins.
        tokens = set(q.split())
        if "iphone" in tokens:
            tokens.add("apple")
        candidates = []
        for i, key in enumerate(norm_keys):
            kt = set(key.split())
            if kt.issubset(tokens) and kt:
                candidates.append((len(kt), i))
        if candidates:
            best = max(length for length, _ in candidates)
            exact = [i for length, i in candidates if length == best]
    if not exact:
        partial = [i for i, key in enumerate(key_compact) if q_compact in key or key in q_compact]
        if partial:
            best = max(len(key_compact[i]) for i in partial if key_compact[i] in q_compact) if any(key_compact[i] in q_compact for i in partial) else -1
            exact = [i for i in partial if len(key_compact[i]) == best] if best >= 0 else partial
    if not exact:
        suggestions = [keys[i] for i in sorted(range(len(keys)), key=lambda i: _token_overlap(q, norm_keys[i]), reverse=True)[:5] if _token_overlap(q, norm_keys[i]) > 0]
        raise PhoneModelNotFound(query, suggestions)
    if len(exact) > 1:
        raise PhoneModelNotFound(query, [keys[i] for i in exact])
    return frame.iloc[exact[0]].copy()


def _token_overlap(left: str, right: str) -> int:
    return len(set(left.split()) & set(right.split()))


def _brand(key: str) -> str:
    return key.split()[0].lower() if key.split() else ""


def _normalize_brand(value: str) -> str:
    normalized = _normalize(value).replace(" ", "")
    aliases = {
        "آبل": "apple", "ابل": "apple", "ايفون": "apple", "آيفون": "apple", "iphone": "apple",
        "سامسونج": "samsung", "شاومي": "xiaomi", "شياومي": "xiaomi",
        "هونر": "honor", "ريلمي": "realme", "جوجل": "google",
    }
    return _normalize(aliases.get(value.strip().casefold(), normalized)).replace(" ", "")


def _model_payload(row: pd.Series) -> dict:
    result = {}
    for key, value in row.items():
        if pd.isna(value):
            value = None
        elif hasattr(value, "item"):
            value = value.item()
        result[key] = value
    return result


def pricing_readiness() -> dict:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    required = [config.get("catboost_model"), config.get("hierarchical_maps"), config.get("ridge_stack"),
                config.get("phone_specs_clean"), config.get("phone_specs_reference")]
    missing = [item for item in required if item and not (ROOT / item).is_file()]
    feature_builder = ROOT / "src" / "feature_engineering.py"
    if not feature_builder.is_file():
        missing.append("src/feature_engineering.py")
    contract_valid = (config.get("pipeline_version") == 4 and config.get("iteration") == 15
                      and config.get("feature_iteration") == 6 and config.get("offline_only") is True
                      and len(config.get("feature_list", [])) == 38 and len(config.get("cat_features", [])) == 13)
    return {
        "catboost_file_present": (ROOT / config["catboost_model"]).is_file(),
        "catboost_inference_ready": not missing and contract_valid,
        "exact_iter15_parity": False,
        "missing_components": missing,
        "config_contract_valid": contract_valid,
        "inference_mode": "customer-level approximation; original listing feature builder/raw ad rows unavailable",
        "pipeline_version": config.get("pipeline_version"),
        "iteration": config.get("iteration"),
        "feature_iteration": config.get("feature_iteration"),
        "offline_only": config.get("offline_only"),
        "feature_count": len(config.get("feature_list", [])),
    }


def _phone_specs_for(model_key: str) -> pd.Series | None:
    for path in (ROOT / json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))["phone_specs_clean"],
                 ROOT / json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))["phone_specs_reference"]):
        if not path.is_file():
            continue
        frame = pd.read_csv(path, encoding="utf-8-sig")
        key_col = "canonical_model_key" if "canonical_model_key" in frame else "model_key"
        matches = frame[frame[key_col].fillna("").astype(str).map(_normalize).eq(_normalize(model_key))]
        if not matches.empty:
            return matches.iloc[0]
    return None


@lru_cache(maxsize=1)
def _spec_tables() -> pd.DataFrame:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    merged = None
    for path_key in ("phone_specs_reference", "phone_specs_clean"):
        path = ROOT / config[path_key]
        if not path.is_file():
            continue
        frame = pd.read_csv(path, encoding="utf-8-sig")
        if "canonical_model_key" not in frame:
            frame["canonical_model_key"] = frame["model_key"].astype(str)
        frame["_norm_key"] = frame["canonical_model_key"].fillna("").astype(str).map(_normalize)
        if merged is None:
            merged = frame.drop_duplicates("_norm_key", keep="first").set_index("_norm_key")
        else:
            other = frame.drop_duplicates("_norm_key", keep="first").set_index("_norm_key")
            merged = merged.combine_first(other)
    return merged.reset_index() if merged is not None else pd.DataFrame()


def _resolve_seller_model(query: str) -> dict:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    known = set(config.get("known_model_keys", []))
    canonical = [key for key in known if "|" not in key]
    normalized = _normalize(query)
    exact = [key for key in canonical if _normalize(key) == normalized]
    if not exact:
        q_tokens = set(normalized.split())
        if "iphone" in q_tokens: q_tokens.add("apple")
        candidates = [key for key in canonical if set(_normalize(key).split()).issubset(q_tokens) and set(_normalize(key).split())]
        if candidates:
            max_len = max(len(_normalize(key).split()) for key in candidates)
            exact = [key for key in candidates if len(_normalize(key).split()) == max_len]
    if len(exact) == 1:
        key = exact[0]
        return {"canonical_key": key, "feature_key": key, "spec": _phone_specs_for(key), "tier": "exact_model"}

    specs = _spec_tables()
    if not specs.empty:
        matches = specs[specs["_norm_key"].eq(normalized)]
        if len(matches) == 1:
            spec = matches.iloc[0].drop(labels=["_norm_key"], errors="ignore")
            key = str(spec.get("canonical_model_key") or spec.get("model_key") or query)
            if key in known:
                return {"canonical_key": key, "feature_key": key, "spec": spec, "tier": "exact_model"}
            brand, _, series, _ = _fallback_parts(query, spec.get("brand"))
            choices = [f"{brand}|{series}|na|t1", f"{brand}|unknown|na|t0", "other|unknown|na|t0"]
            feature_key = next((item for item in choices if item in known), "other|unknown|na|t0")
            return {"canonical_key": key, "feature_key": feature_key, "spec": spec, "tier": "specs_only_hierarchical_key"}

    brand, _, series, _ = _fallback_parts(query)
    choices = [f"{brand}|{series}|na|t1", f"{brand}|unknown|na|t0", "other|unknown|na|t0"]
    feature_key = next((item for item in choices if item in known), "other|unknown|na|t0")
    return {"canonical_key": None, "feature_key": feature_key, "spec": None, "tier": "unseen_model_hierarchical_fallback"}


def _fallback_parts(query: str, brand_hint: str | None = None) -> tuple[str, str, str, int]:
    text = _normalize(query)
    tokens = text.split()
    aliases = {"iphone": "apple", "pixel": "google", "redmi": "xiaomi", "poco": "xiaomi"}
    brand = _normalize_brand(str(brand_hint)) if brand_hint and str(brand_hint).strip() else ""
    if not brand:
        brand = aliases.get(tokens[0], tokens[0]) if tokens else "other"
    supported = {"apple", "samsung", "xiaomi", "realme", "honor", "google", "oppo", "vivo", "huawei", "infinix", "tecno", "itel", "lenovo", "lg", "motorola", "nokia", "nothing", "oneplus", "sony", "zte"}
    if brand not in supported: brand = "other"
    family = "unknown"; series = "unknown"; generation = 0
    if brand == "apple" and "iphone" in tokens:
        series = "iphone"
        family = "iphone"
        generation = next((int(t) for t in tokens if t.isdigit()), 0)
    elif brand == "samsung":
        for stem in ("a", "s", "m", "z", "note", "f"):
            if stem in tokens:
                series = f"galaxy_{stem}"; family = "galaxy"
                try: generation = int(tokens[tokens.index(stem) + 1])
                except (ValueError, IndexError): pass
                break
    elif len(tokens) > 1:
        family = tokens[1]
        series = family
        generation = next((int(t) for t in tokens[1:] if t.isdigit()), 0)
    return brand, family, series, generation


def _storage_options(spec: pd.Series | None) -> list[int]:
    if spec is None:
        return []
    value = spec.get("storage_options_gb")
    if pd.isna(value):
        return []
    return sorted({int(float(item)) for item in re.findall(r"\d+(?:\.\d+)?", str(value))})


def _storage_from_name(model_name: str) -> int | None:
    digits = model_name.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")).casefold()
    tb = re.search(r"\b(1|2)\s*(?:tb|تيرا)\b", digits)
    if tb:
        return int(tb.group(1)) * 1024
    match = re.search(r"\b(16|32|64|128|256|512|1024)\s*(?:gb|g\b|جيجا|جيجابايت)\b", digits)
    return int(match.group(1)) if match else None


def _confidence(match_status: str, listings: int, storage_options: list[int], storage_gb: int | None) -> dict:
    status_scores = {
        "matched": 1.0,
        "web_filled": 0.85,
        "review_multiple_variants": 0.65,
        "web_filled_review": 0.55,
        "unmatched": 0.35,
    }
    match_score = status_scores.get(match_status, 0.5)
    sample_score = min(1.0, float(math.log1p(max(listings, 0)) / math.log1p(30)))
    score = 0.65 * match_score + 0.35 * sample_score
    reasons = [f"حالة مطابقة المواصفات: {match_status}", f"عدد الإعلانات المجمعة للموديل: {listings}"]
    if len(storage_options) > 1 and storage_gb is None:
        score *= 0.85
        reasons.append("للموديل أكثر من خيار تخزين ولم تُحدد النسخة")
    elif storage_gb is not None and storage_options and storage_gb not in storage_options:
        score *= 0.5
        reasons.append("سعة التخزين المطلوبة غير موجودة ضمن خيارات المواصفات")
    # The available price is a model-level summary without condition/battery
    # adjustment, so its instance-specific confidence cannot be marked high.
    score = min(score, 0.70)
    reasons.append("السعر ملخص للموديل ولا يتغير حسب الحالة أو صحة البطارية")
    level = "high" if score >= 0.8 else "medium" if score >= 0.58 else "low"
    return {"level": level, "score": round(score, 3), "basis": reasons, "calibrated_probability": False}


def estimate_phone_price(
    request: str | dict | object,
    storage_gb: int | None = None,
    condition: str | int | None = None,
    battery_health: str | float | None = None,
    ram_gb: int | None = None,
    has_box: bool | None = None,
    has_warranty: bool | None = None,
) -> dict:
    """Run saved CatBoost + Ridge + target-encoding inference without market gating."""
    if isinstance(request, str):
        model_name = request
    elif isinstance(request, dict):
        model_name = request.get("model_name") or request.get("phone_model")
        storage_gb = request.get("storage_gb", storage_gb)
        ram_gb = request.get("ram_gb", ram_gb)
        condition = request.get("condition", condition)
        battery_health = request.get("battery_health", battery_health)
        has_box = request.get("has_box", has_box)
        has_warranty = request.get("has_warranty", has_warranty)
    else:
        model_name = getattr(request, "model_name", None) or getattr(request, "phone_model", None)
        storage_gb = getattr(request, "storage_gb", storage_gb)
        ram_gb = getattr(request, "ram_gb", ram_gb)
        condition = getattr(request, "condition", condition)
        battery_health = getattr(request, "battery_health", battery_health)
        has_box = getattr(request, "has_box", has_box)
        has_warranty = getattr(request, "has_warranty", has_warranty)
    if not isinstance(model_name, str) or len(model_name.strip()) < 2:
        raise ValueError("model_name is required")
    if storage_gb is None: storage_gb = _storage_from_name(model_name)
    if storage_gb is not None and int(storage_gb) <= 0: raise ValueError("storage_gb must be positive")
    if ram_gb is not None and int(ram_gb) <= 0: raise ValueError("ram_gb must be positive")

    required = {
        "storage_gb": storage_gb is not None, "ram_gb": ram_gb is not None,
        "condition": condition is not None, "battery_health": battery_health is not None,
    }
    missing = [key for key, present in required.items() if not present]
    if missing:
        return {"status": "needs_clarification", "missing_fields": missing, "fair_price": None, "p15": None, "p85": None,
                "matched_model": None, "catboost_prediction_used": False, "exact_iter15_parity": False,
                "inference_scope": json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig")).get("inference_scope")}

    resolved = _resolve_seller_model(model_name)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    readiness = pricing_readiness()
    if not readiness["catboost_inference_ready"]:
        raise MarketDataError("Saved CatBoost inference stack is incomplete: " + ", ".join(readiness["missing_components"]))
    from .feature_engineering import predict_customer_price
    prediction = predict_customer_price(
        model_key=resolved["canonical_key"] or model_name, model_key_feature=resolved["feature_key"],
        model_name=model_name, spec=resolved["spec"], storage_gb=int(storage_gb), ram_gb=int(ram_gb),
        condition=str(condition), battery_health=battery_health,
        has_box=has_box, has_warranty=has_warranty,
    )
    fair, p15, p85 = (round(prediction[name]) for name in ("fair_price", "p15", "p85"))
    spec = resolved["spec"]
    match_status = str(spec.get("match_status", "unknown")) if spec is not None else "unseen"
    confidence = {"level": "low", "score": 0.35 if resolved["tier"] == "exact_model" else 0.2,
                  "basis": ["تنبؤ CatBoost فعلي على صف إدخال بائع تقريبي.",
                            "تم استخدام Ridge وخرائط الترميز الهرمي المحفوظة.",
                            "السجل لا يحتوي سياق الإعلان الأصلي؛ الثقة احترازية وليست احتمالًا معايرًا."],
                  "calibrated_probability": False}
    missing_context = prediction["feature_audit"]["missing_ad_context"]
    return {
        "status": "estimated", "fair_price": fair, "p15": p15, "p85": p85, "currency": "EGP",
        "price_range_label": "نطاق سعري استرشادي", "confidence": confidence,
        "matched_model": resolved["canonical_key"] or model_name.strip(),
        "matched_model_key": resolved["feature_key"], "resolution_tier": resolved["tier"],
        "match_status": match_status, "storage_gb_requested": int(storage_gb), "ram_gb_requested": int(ram_gb),
        "condition_requested": condition, "battery_health_requested": battery_health,
        "missing_ad_context": missing_context, "range_calibrated": False,
        "residual_quantiles_applied": True, "estimate_method": "CatBoost Iteration 15 + saved Ridge and hierarchical maps",
        "catboost_prediction_used": True, "catboost_inference_ready": True, "exact_iter15_parity": False,
        "pred_log_price": prediction["pred_log_price"], "feature_audit": prediction["feature_audit"],
        "specs": {key: (None if spec is None or pd.isna(spec.get(key)) else spec.get(key))
                  for key in ["spec_release_year", "spec_chip_tier", "spec_chip_nm", "spec_battery_mah",
                              "spec_screen_in", "spec_hw_5g", "ram_min_gb", "ram_max_gb",
                              "storage_min_gb", "storage_max_gb", "form_factor", "chipsets"]},
        "source": "inference_config4.json + saved CatBoost/Ridge/hierarchical artifacts + specs tables",
        "inference_scope": config.get("inference_scope"),
        "limitations": ["تم إنشاء صف تقريبي من معلومات البائع والمواصفات، وليس صف إعلان كاملًا.",
                        "exact_iter15_parity=false لغياب feature builder الأصلي وبيانات الإعلان الخام.",
                        "P15–P85 نطاق استرشادي ناتج من residual quantiles المحفوظة على مقياس اللوغاريتم."],
    }

def _number(value):
    return None if pd.isna(value) else float(value)


def _recommend_from_summary(
    budget_max: float | dict,
    min_storage: int | None = None,
    brand: str | None = None,
    top_k: int = 5,
    **filters,
) -> dict:
    """Recommend model families by OOF fair price and market/spec signals.

    The positional/keyword interface follows the requested Tool 2 contract;
    a dictionary is also accepted for convenient API integration.
    """
    if isinstance(budget_max, dict):
        req = {**budget_max, **filters}
        maximum = float(req.get("budget_max", req.get("budget_max_egp", req.get("budget_egp", 0))))
        min_storage = req.get("min_storage", req.get("storage_min_gb", min_storage))
        brand = req.get("brand", brand)
        top_k = int(req.get("top_k", req.get("limit", top_k)))
    else:
        req = dict(filters)
        maximum = float(budget_max)
    minimum = float(req["budget_min_egp"]) if req.get("budget_min_egp") is not None else None
    limit = int(top_k)
    if maximum <= 0 or limit < 1 or limit > 20:
        raise ValueError("budget_max_egp must be positive and limit must be in 1..20")
    if minimum is not None and (minimum <= 0 or minimum > maximum):
        raise ValueError("budget_min_egp must be positive and no greater than budget_max_egp")
    if min_storage is not None and float(min_storage) <= 0:
        raise ValueError("min_storage must be positive")
    if req.get("ram_min_gb") is not None and float(req["ram_min_gb"]) <= 0:
        raise ValueError("ram_min_gb must be positive")
    frame = market_summary().copy()
    # For a buyer's budget, filter on sellers' median asking price. Fair value
    # remains the comparison signal used by deal_score, not an affordability proxy.
    asking = pd.to_numeric(frame["median_asking_price_egp"], errors="coerce")
    frame = frame[asking.notna() & asking.le(maximum)]
    if minimum is not None:
        frame = frame[pd.to_numeric(frame["median_asking_price_egp"], errors="coerce").ge(minimum)]
    if brand:
        wanted = _normalize_brand(brand)
        frame = frame[frame["canonical_model_key"].map(lambda key: _brand(key).replace(" ", "") == wanted)]
    if req.get("platform") == "iphone":
        frame = frame[frame["canonical_model_key"].str.startswith("apple iphone ")]
    elif req.get("platform") == "android":
        frame = frame[~frame["canonical_model_key"].str.startswith("apple iphone ")]
    for filter_name, min_value in [("storage_min_gb", min_storage), ("ram_min_gb", req.get("ram_min_gb"))]:
        if min_value is not None:
            max_col = {"storage_min_gb": "storage_max_gb", "ram_min_gb": "ram_max_gb"}[filter_name]
            frame = frame[pd.to_numeric(frame[max_col], errors="coerce").ge(min_value)]
    if req.get("form_factor"):
        frame = frame[frame.get("form_factor", pd.Series(index=frame.index, dtype=object)).fillna("").str.casefold().eq(str(req["form_factor"]).casefold())]
    if req.get("use_case"):
        frame = frame[frame.get("use_case_tags", pd.Series(index=frame.index, dtype=object)).fillna("").str.contains(re.escape(str(req["use_case"])), case=False, regex=True)]
    return build_ranked_recommendations(frame, limit=limit)


def load_frames(market_path: str | Path | None = None, specs_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the supplied market summary and cleaned phone-spec table.

    Kept in ``src.market`` as a convenience import for scripts and notebooks.
    Both inputs are comma-separated UTF-8 files despite the original .csv.xls
    suffixes on the delivered copies.
    """
    market_file = Path(market_path) if market_path is not None else SUMMARY_PATH
    specs_file = Path(specs_path) if specs_path is not None else SPECS_PATH
    if not market_file.is_file():
        raise FileNotFoundError(f"Market summary not found: {market_file}")
    if not specs_file.is_file():
        raise FileNotFoundError(f"Clean phone specs not found: {specs_file}")
    return (
        pd.read_csv(market_file, encoding="utf-8-sig"),
        pd.read_csv(specs_file, encoding="utf-8-sig"),
    )


def score_models(frame: pd.DataFrame, min_listings: int = 5) -> pd.DataFrame:
    """Compatibility export for scripts that import scoring from src.market."""
    from .ranker import score_models as _score_models
    return _score_models(frame, min_listings=min_listings)


def recommend_phones(*args, **kwargs):
    """Recommend model families using either the loaded frames or bundled data.

    Preferred edited-ranker API::
        recommend_phones(market_df, specs_df, budget_max=30000, brand="apple")

    Convenience API using bundled market data::
        recommend_phones(30000, min_storage=128, brand="apple", top_k=5)
    """
    if args and isinstance(args[0], pd.DataFrame):
        if len(args) < 2 or not isinstance(args[1], pd.DataFrame):
            raise TypeError("Pass both market and specs DataFrames")
        market_frame, specs_frame = args[0], args[1]
        remaining = list(args[2:])
        if remaining:
            budget = remaining.pop(0)
        else:
            budget = kwargs.pop("budget_max", None)
        if budget is None:
            raise TypeError("budget_max is required")
        if remaining:
            raise TypeError("Unexpected extra positional arguments")
        from .ranker import recommend_phones as ranker_recommend
        return ranker_recommend(market_frame, specs_frame, float(budget), **kwargs)
    return _recommend_from_summary(*args, **kwargs)


def build_ranked_recommendations(frame: pd.DataFrame, limit: int = 5) -> dict:
    from .ranker import rank_model_rows
    frame = rank_model_rows(frame)
    results = [_model_payload(row) for _, row in frame.head(limit).iterrows()]
    for result in results:
        result["platform"] = "iphone" if str(result["canonical_model_key"]).startswith("apple iphone ") else "android"
    return {
        "count": len(results),
        "results": results,
        "source": "model-level OOF market summary; no individual listing catalog was supplied",
        "ranking": "0.5 deal score + 0.3 specification completeness + 0.2 log-normalized listing count",
        "budget_basis": "median_asking_price_egp",
        "limitations": ["النتائج موديلات/عائلات أجهزة وليست إعلانات متاحة للشراء.", "الأسعار والمؤشرات تاريخية من Train وليست سعر سوق حي.", "فلاتر التخزين وRAM تعتمد حدود المواصفات المتاحة وقد تجمع نسخًا مختلفة."],
    }
