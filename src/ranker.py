"""Model-level recommendation ranking; deliberately not an ad-level ranker.

Inputs
------
market : model_market_summary4.csv  (one row per canonical_model_key)
specs  : phone_specs_by_model_clean4.csv (joined on canonical_model_key; used for brand only)

All three score components are on a comparable [0, 1] scale before weighting:
  deal_component   - asking-vs-fair gap, clipped, shrunk by sample size and fair-price accuracy, percentile-ranked
  specs_score      - spec quality (percentile ranks) x spec coverage
  listing_count_score - log-normalised sample size
"""
from __future__ import annotations

import numpy as np
import pandas as pd

W_DEAL, W_SPECS, W_COUNT = 0.5, 0.3, 0.2
DEAL_CLIP = 0.30        # |deal| above 30% is treated as model error, not a real bargain
SHRINK_K = 10           # deal * n / (n + K): 5 listings -> x0.33, 50 listings -> x0.83
TRUSTED_SPEC_STATUS = {"matched", "web_filled"}

# (column, weight, higher_is_better)
SPEC_FIELDS = (
    ("spec_chip_tier", 0.35, True),
    ("ram_max_gb", 0.25, True),
    ("spec_battery_mah", 0.20, True),
    ("device_age", 0.20, False),
)
SCORE_COLUMNS = (
    "deal_score", "deal_component", "specs_score", "listing_count_score", "rank_score",
)


def load_frames(market_path: str, specs_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Files are CSV despite the .xls extension; they carry a UTF-8 BOM."""
    market = pd.read_csv(market_path, encoding="utf-8-sig")
    specs = pd.read_csv(specs_path, encoding="utf-8-sig")
    return market, specs


def _empty_scored(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.iloc[0:0].copy()
    for column in SCORE_COLUMNS:
        out[column] = pd.Series(dtype=float)
    return out


def score_models(frame: pd.DataFrame, min_listings: int = 5) -> pd.DataFrame:
    """Attach score columns. Percentiles are computed on the eligible universe,
    so filtering afterwards (budget/brand/...) does not change a model's score."""
    if frame.empty:
        return _empty_scored(frame)
    c = frame[pd.to_numeric(frame["listings"], errors="coerce").ge(min_listings)].copy()
    if c.empty:
        return _empty_scored(frame)

    # --- deal ---------------------------------------------------------------
    asking = pd.to_numeric(c["median_asking_price_egp"], errors="coerce")
    fair = pd.to_numeric(c["median_fair_price_oof_egp"], errors="coerce")
    raw = ((fair - asking) / fair.where(fair.gt(0))).replace([np.inf, -np.inf], np.nan)
    c["deal_score"] = raw                                   # >0 : asking below fair price
    c = c[c["deal_score"].notna()].copy()
    if c.empty:
        return _empty_scored(frame)
    n = pd.to_numeric(c["listings"], errors="coerce").fillna(0).clip(lower=0)
    # Trust in the fair price: sample size x how often the model was within 20% of truth.
    acc = pd.to_numeric(c.get("within_20_pct"), errors="coerce")
    acc = acc.fillna(acc.median() if acc.notna().any() else 0.5).clip(0, 1)
    shrunk = c["deal_score"].clip(-DEAL_CLIP, DEAL_CLIP) * (n / (n + SHRINK_K)) * acc
    # Percentile rank -> uniform [0,1], so the 0.5 weight really means 0.5 (raw deals vary only a few %).
    c["deal_component"] = shrunk.rank(pct=True)

    # --- specs quality x coverage --------------------------------------------
    num = pd.Series(0.0, index=c.index)
    present_w = pd.Series(0.0, index=c.index)
    total_w = sum(w for _, w, _ in SPEC_FIELDS)
    for col, w, higher_better in SPEC_FIELDS:
        if col not in c.columns:
            continue
        values = pd.to_numeric(c[col], errors="coerce")
        pct = values.rank(pct=True)
        if not higher_better:
            pct = 1 - pct + (1 / max(values.notna().sum(), 1))
        pct = pct.clip(0, 1)
        has = pct.notna()
        num += pct.fillna(0) * w
        present_w += has * w
    quality = (num / present_w.where(present_w.gt(0))).fillna(0.0)
    coverage = present_w / total_w
    c["specs_score"] = quality * (0.5 + 0.5 * coverage)    # missing specs cost up to half

    # --- sample size ---------------------------------------------------------
    c["listing_count_score"] = (np.log1p(n) / max(float(np.log1p(n.max())), 1.0)).clip(0, 1)

    c["rank_score"] = (
        W_DEAL * c["deal_component"] + W_SPECS * c["specs_score"] + W_COUNT * c["listing_count_score"]
    )
    return c


def _sort(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        ["rank_score", "deal_score", "listings", "canonical_model_key"],
        ascending=[False, False, False, True],
        na_position="last",
    )


def rank_model_rows(frame: pd.DataFrame, min_listings: int = 5) -> pd.DataFrame:
    """Score and sort (kept for backwards compatibility)."""
    scored = score_models(frame, min_listings)
    return scored if scored.empty else _sort(scored)


def recommend_phones(
    market: pd.DataFrame,
    specs: pd.DataFrame,
    budget_max: float,
    *,
    budget_min: float | None = None,
    brand: str | None = None,
    min_storage_gb: int | None = None,
    min_ram_gb: int | None = None,
    use_case: str | None = None,       # battery_king | value_daily | camera | gaming | foldable
    min_listings: int = 5,
    top_k: int = 5,
) -> list[dict]:
    """Tool 2. Returns plain dicts (JSON-safe) so the agent can ground its reply on them."""
    if budget_max <= 0:
        raise ValueError("budget_max must be positive")
    if budget_min is not None and (budget_min <= 0 or budget_min > budget_max):
        raise ValueError("budget_min must be positive and no greater than budget_max")
    if min_storage_gb is not None and min_storage_gb <= 0:
        raise ValueError("min_storage_gb must be positive")
    if min_ram_gb is not None and min_ram_gb <= 0:
        raise ValueError("min_ram_gb must be positive")
    if min_listings < 1:
        raise ValueError("min_listings must be at least 1")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    brands = specs[["canonical_model_key", "brand"]].drop_duplicates("canonical_model_key")
    frame = market.merge(brands, on="canonical_model_key", how="left")

    scored = score_models(frame, min_listings)          # score on the full eligible universe
    if scored.empty:
        return []

    price = pd.to_numeric(scored["median_asking_price_egp"], errors="coerce")
    mask = price.le(budget_max)
    if budget_min is not None:
        mask &= price.ge(budget_min)
    if brand:
        mask &= scored["brand"].astype(str).str.casefold().eq(brand.strip().casefold())
    if min_storage_gb is not None:
        # storage_max_gb = largest option the MODEL ships in, not the storage of any listing.
        mask &= pd.to_numeric(scored["storage_max_gb"], errors="coerce").ge(min_storage_gb)
    if min_ram_gb is not None:
        # RAM is a model-level range in this summary, not a per-listing variant.
        mask &= pd.to_numeric(scored["ram_max_gb"], errors="coerce").ge(min_ram_gb)
    if use_case:
        tag = use_case.strip().casefold()
        mask &= scored["use_case_tags"].fillna("").astype(str).str.casefold().str.split(";").apply(
            lambda tags: tag in [t.strip() for t in tags]
        )

    picked = _sort(scored[mask]).head(top_k)
    results = []
    for _, r in picked.iterrows():
        status = r.get("spec_match_status")
        results.append({
            "model": r["canonical_model_key"],
            "brand": None if pd.isna(r.get("brand")) else r["brand"],
            "median_asking_price_egp": _num(r["median_asking_price_egp"]),
            "fair_price_egp": _num(r["median_fair_price_oof_egp"]),
            "fair_range_egp": [_num(r.get("fair_price_p15_mean_egp")), _num(r.get("fair_price_p85_mean_egp"))],
            "deal_pct": None if pd.isna(r["deal_score"]) else round(float(r["deal_score"]) * 100, 1),
            "listings": int(r["listings"]),
            "within_20_pct": _num(r.get("within_20_pct"), 2),
            "rank_score": round(float(r["rank_score"]), 3),
            "specs": {
                "chipset": None if pd.isna(r.get("chipsets")) else r["chipsets"],
                "ram_max_gb": _num(r.get("ram_max_gb")),
                "battery_mah": _num(r.get("spec_battery_mah")),
                "screen_in": _num(r.get("spec_screen_in")),
                "storage_options_gb": [_num(r.get("storage_min_gb")), _num(r.get("storage_max_gb"))],
            },
            "spec_match_status": status,
            "specs_reliable": status in TRUSTED_SPEC_STATUS,
            "low_sample": bool(r["listings"] < 10),
        })
    return results


def _num(value, digits: int = 0):
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits) if digits else int(round(float(value)))
