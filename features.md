# Iter 15 feature map and input requirements

## Verified model contract

`final_catboost.cbm` loads locally. Its 38 feature names match the config list as a **set**, but the order is different. The model's own ordered feature names must be used when preparing a prediction frame. CatBoost reports categorical indices 0–12, matching the 13 names in `cat_features`. Model file: `artifacts/final_catboost.cbm`; selected iteration: 15.

## Feature provenance

The config and report establish the feature names and some safeguards, but the original inference feature builder is absent. The origins below are therefore the best traceable sources from those artifacts, not a claim that reconstruction is already exact.

| Feature | Type | Traceable source / customer input |
|---|---|---|
| `tfidf_ridge_logprice` | numeric | Saved TF-IDF Ridge stack over ad text; `final_tfidf_ridge.joblib` is missing. Not a customer slot. |
| `hierarchical_te_logprice` | numeric | Hierarchical target-encoding map; `final_hierarchical_maps.joblib` is missing. Not a customer slot. |
| `spec_chip_nm` | numeric | Clean phone specs joined by canonical model key. |
| `storage_max_gb` | numeric | Safe spec bounds or conservative title extraction; use model specs, not market summary. |
| `spec_chip_tier` | numeric | Derived from chipset/spec reference. |
| `location` | categorical | Listing location; absent in Dev export and model-level summary. |
| `spec_release_year` | numeric | Clean phone specs. |
| `spec_screen_in` | numeric | Clean phone specs. |
| `use_case_tags` | categorical | Derived spec tags from clean specs. |
| `brand` | categorical | Canonical model key/title normalization. |
| `form_factor` | categorical | Clean phone specs. |
| `device_age` | numeric | Derived from release year and training reference date; exact builder absent. |
| `series_stem` | categorical | Model-family parsing from title/model key; exact regex absent. |
| `tier_rank` | numeric | Derived model-family/series hierarchy; exact mapping absent. |
| `listing_type` | categorical | Ad title/text scope parsing. |
| `condition_text` | categorical | Listing condition text. No documented numeric condition legend was supplied. |
| `family` | categorical | Model-family normalization from title/model key. |
| `ram_min_gb` | numeric | Safe spec bounds or conservative extraction. |
| `loc_area` | categorical | Parsed listing location area; unavailable in current Dev export. |
| `storage_min_gb` | numeric | Safe spec bounds or conservative extraction. |
| `scope` | categorical | Deterministic ScopeGate from title and URL; report warns regex errors remain possible. |
| `spec_battery_mah` | numeric | Clean phone specs. |
| `chipsets` | categorical | Clean phone specs. |
| `gen_number` | numeric | Parsed model generation from title/model key. |
| `ram_max_gb` | numeric | Safe spec bounds or conservative extraction. |
| `model_key` | categorical | Canonicalized model key from title/brand. |
| `spec_hw_5g` | numeric | Clean phone specs. |
| `tax_status` | categorical | Listing text classification. |
| `storage_safe_feature` | numeric | Safe known storage only; report says do not use original unsafe `storage_gb`. |
| `ram_safe_feature` | numeric | Safe known RAM only; report says do not use original unsafe `ram_gb`. |
| `ram_missing` | numeric/flag | Derived from safe RAM availability. |
| `battery_health_text` | categorical/text | Explicit battery-health text in listing, if present. |
| `exchange` | categorical/flag | Listing text. |
| `storage_missing` | numeric/flag | Derived from safe storage availability. |
| `warranty` | categorical/flag | Listing text. |
| `has_5g_text` | categorical/flag | Listing text; separate from hardware 5G spec. |
| `box` | categorical/flag | Listing text. |
| `dual_sim` | categorical/flag | Listing text/spec text. |

## Critical slots implied by this model

The model predicts a **listing price**, so its real input is a listing row, not a customer's description alone. A new listing needs at minimum title/ad text, model or model key, and location fields where available. For *selling-price inquiry*, identify the model and ask storage only when the safe reference leaves multiple variants; condition, RAM, battery health, warranty, box, and repair state are not all mandatory model slots and must not be invented. For recommendations from the current summary, the usable query fields are maximum/minimum budget, brand/platform, minimum storage/RAM, and optionally form factor/use case.

The Dev predictions file has only 11 columns (`row_index`, `ad_id`, `title`, `true_price`, `pred_price`, `scope_status`, `model_key_v2`, `abs_error`, P15/P85 and confidence tier). It lacks the model's raw feature inputs, two stacked feature values, and location fields. It cannot be replayed through the CatBoost model to validate an exact match.

## Safe parsing notes from the engineering report

- Scope is a deterministic gate based on **title and URL only**; the exact regex source/code is not present in this folder.
- RAM/storage are passed only when their source is on the safe list; otherwise conservative title extraction is used. No price-based imputation is performed.
- No `price`, `ref_*`, original unsafe `storage_gb`/`ram_gb`, price-derived values, or post-prediction diagnostic flags enter the feature vector.
- Target encoding and text Ridge are trained inside folds; this folder lacks their saved inference artifacts.
- Since the exact builder and its safe regex are missing, do not claim reconstructed CatBoost inference is equivalent to Iter 15.
