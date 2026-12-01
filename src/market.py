"""Transparent market-summary tools for the supplied Iter 15 deliverables.

The CatBoost binary needs two absent stack artifacts and the original feature
builder. Until those are supplied, estimates intentionally use the documented
OOF market summary instead of fabricated values for missing model features.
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
    required = [config.get("hierarchical_maps"), config.get("ridge_stack"), config.get("phone_specs_reference")]
    missing = [item for item in required if item and not (ROOT / item).is_file()]
    feature_builder = ROOT / "src" / "feature_engineering.py"
    if not feature_builder.is_file():
        missing.append("src/feature_engineering.py")
    return {
        "catboost_file_present": (ROOT / config["catboost_model"]).is_file(),
        "catboost_inference_ready": not missing,
        "missing_components": missing,
        "pipeline_version": config.get("pipeline_version"),
        "iteration": config.get("iteration"),
        "feature_count": len(config.get("feature_list", [])),
    }


def _phone_specs_for(model_key: str) -> pd.Series | None:
    if not SPECS_PATH.is_file():
        return None
    frame = pd.read_csv(SPECS_PATH, encoding="utf-8-sig")
    if "canonical_model_key" not in frame.columns:
        return None
    matches = frame[frame["canonical_model_key"].astype(str).eq(model_key)]
    return matches.iloc[0] if not matches.empty else None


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
    battery_health: float | None = None,
    ram_gb: int | None = None,
) -> dict:
    """Estimate model-level fair price from the saved OOF market summary.

    CatBoost row inference is disabled until all stack artifacts and the exact
    feature builder are restored. No condition/storage/battery adjustment is
    invented; supplied but unsupported inputs are called out in the result.
    """
    if isinstance(request, str):
        model_name = request
        storage_gb = storage_gb if storage_gb is not None else _storage_from_name(model_name)
    elif isinstance(request, dict):
        model_name = request.get("model_name") or request.get("phone_model")
        storage_gb = request.get("storage_gb", storage_gb)
        condition = request.get("condition", condition)
        battery_health = request.get("battery_health", battery_health)
        ram_gb = request.get("ram_gb", ram_gb)
    else:
        model_name = getattr(request, "model_name", None) or getattr(request, "phone_model", None)
        storage_gb = getattr(request, "storage_gb", storage_gb)
        condition = getattr(request, "condition", condition)
        battery_health = getattr(request, "battery_health", battery_health)
        ram_gb = getattr(request, "ram_gb", ram_gb)
    if storage_gb is None and isinstance(model_name, str):
        storage_gb = _storage_from_name(model_name)
    if not isinstance(model_name, str) or len(model_name.strip()) < 2:
        raise ValueError("model_name is required")
    if storage_gb is not None and int(storage_gb) <= 0:
        raise ValueError("storage_gb must be positive")

    try:
        row = resolve_model(model_name)
    except PhoneModelNotFound as exc:
        return {
            "status": "needs_clarification",
            "fair_price": None,
            "p15": None,
            "p85": None,
            "confidence": {"level": "low", "score": 0.0, "basis": ["لم تتم مطابقة الموديل بمفتاح موجود في ملخص السوق"], "calibrated_probability": False},
            "matched_model": None,
            "suggestions": exc.suggestions[:5],
            "source": "FINAL_FINAL/data/model_market_summary4.csv",
            "catboost_inference_ready": pricing_readiness()["catboost_inference_ready"],
        }

    model_key = str(row["canonical_model_key"])
    spec = _phone_specs_for(model_key)
    options = _storage_options(spec)
    match_status = str(row.get("spec_match_status", "unknown"))
    listing_count = int(row["listings"])
    if storage_gb is not None and options and int(storage_gb) not in options:
        return {
            "status": "needs_clarification",
            "fair_price": None,
            "p15": None,
            "p85": None,
            "currency": "EGP",
            "confidence": {"level": "low", "score": 0.0, "basis": ["سعة التخزين المطلوبة غير موجودة في خيارات الموديل المرجعية"], "calibrated_probability": False},
            "matched_model": model_key,
            "storage_gb_requested": int(storage_gb),
            "storage_options_gb": options,
            "suggestions": options,
            "source": "FINAL_FINAL/data/phone_specs_by_model_clean.csv",
            "catboost_inference_ready": pricing_readiness()["catboost_inference_ready"],
        }
    confidence = _confidence(match_status, listing_count, options, int(storage_gb) if storage_gb is not None else None)

    fair = _number(row.get("median_fair_price_oof_egp"))
    p15 = _number(row.get("fair_price_p15_mean_egp"))
    p85 = _number(row.get("fair_price_p85_mean_egp"))
    if fair is None or p15 is None or p85 is None:
        raise MarketDataError(f"No complete OOF fair price range for {model_key}")

    unsupported_inputs = []
    if storage_gb is not None:
        unsupported_inputs.append("storage_gb: السعر ملخص على مستوى الموديل ولا يفرق بين النسخ")
    if condition is not None:
        unsupported_inputs.append("condition: غير مستخدمة في ملخص السعر، وأكواد الحالة بلا قاموس موثق")
    if battery_health is not None:
        unsupported_inputs.append("battery_health: غير مستخدمة في ملخص السعر")
    if ram_gb is not None:
        unsupported_inputs.append("ram_gb: السعر ملخص على مستوى الموديل ولا يفرق بين نسخ الرام")
    return {
        "status": "estimated",
        "fair_price": round(fair),
        "p15": round(p15),
        "p85": round(p85),
        "currency": "EGP",
        "confidence": confidence,
        "matched_model": model_key,
        "match_status": match_status,
        "storage_gb_requested": int(storage_gb) if storage_gb is not None else None,
        "ram_gb_requested": int(ram_gb) if ram_gb is not None else None,
        "storage_options_gb": options,
        "condition_requested": condition,
        "battery_health_requested": battery_health,
        "listing_count": listing_count,
        "median_asking_price_egp": _number(row.get("median_asking_price_egp")),
        "range_calibrated": False,
        "estimate_method": "model-level OOF market summary (CatBoost row inference unavailable)",
        "catboost_inference_ready": pricing_readiness()["catboost_inference_ready"],
        "unsupported_inputs": unsupported_inputs,
        "specs": {
            key: None if spec is None or pd.isna(spec.get(key)) else spec.get(key)
            for key in ["spec_release_year", "spec_chip_tier", "spec_chip_nm", "spec_battery_mah", "spec_screen_in", "spec_hw_5g", "ram_min_gb", "ram_max_gb", "storage_min_gb", "storage_max_gb", "form_factor", "chipsets"]
        },
        "source": "FINAL_FINAL/data/model_market_summary4.csv",
        "limitations": ["السعر على مستوى الموديل وليس نسخة/إعلانًا بعينه.", "P15–P85 استرشادي من ملخص OOF وغير معاير كفاصل تنبؤ لهذا الاستدعاء.", "لا يتغير السعر حسب الحالة أو البطارية أو السعة.", "الثقة مؤشر دعم بيانات ومطابقة وليست احتمالًا معايرًا."],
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
