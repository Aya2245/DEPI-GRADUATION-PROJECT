# Inference dependency audit

## Paths referenced by `inference_config4.json`

| Config key | Path | Status |
|---|---|---|
| `catboost_model` | `artifacts/final_catboost.cbm` | Present; binary loads, 800 trees, 38 named features. |
| `hierarchical_maps` | `artifacts/final_hierarchical_maps.joblib` | Missing. |
| `ridge_stack` | `artifacts/final_tfidf_ridge.joblib` | Missing. |
| `phone_specs_reference` | `data/phone_specs_by_model.csv` | Missing (only cleaned derived table supplied). |
| `phone_specs_clean` | `data/phone_specs_by_model_clean.csv` | Present. |

Additional missing inputs for exact training/inference reproduction: feature-builder/ScopeGate code, original training code, Train/Dev raw input tables with their inference columns, and `recommendation_catalog.csv` (the report describes 4,449 clean listings). These were not found elsewhere in the workspace.

The CatBoost feature names match the config list as a set, but **their order differs**. Use `model.feature_names_` as the actual input order if the original feature builder is recovered. The model cannot predict correctly without actual values for `hierarchical_te_logprice` and `tfidf_ridge_logprice` and the feature transformation logic. Do not replace them with zero or use summary averages as if they were the Iter 15 model output.
