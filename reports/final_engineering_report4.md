# التقرير الهندسي النهائي — نموذج أسعار الهواتف المستعملة في مصر

## الحالة والنطاق

اكتمل التشغيل المحلي Offline على train_Amr_2.csv وDev_Amr_2.csv. لم تُنفّذ أي طلبات HTTP أو scraping. ملف Dev بقي كما هو على القرص؛ استُخدم سعره فقط لحساب المقاييس وأخطاء التشخيص التي طلبتها. تكرار فحص أخطاء Dev يعني أنه لم يعد holdout أعمى من منظور التحليل، لذا يُعتمد SGKF OOF على Train وحده كمقياس المقارنة الأساسي.

الأحجام: Train=5,048، Dev=1,249. أهلية التنبؤ المخزنة: Train=4,605، Dev=1,135. هذه الأهلية لم تستخدم كهدف ولا كميزة.

## النتائج حسب كل دورة

| الدورة | التغيير | Board | النطاق | n | R² | MAE (ج.م) | MdAE | RMSE | MAPE | W10 | W15 | W20 | W25 |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | baseline_legacy_structure | Dev ثابت | كل الإعلانات | 1249 | 0.6104 | 7147 | 4240 | 12918 | 56.8% | 19.9% | 29.6% | 39.5% | 47.6% |
| 0 | baseline_legacy_structure | Dev ثابت | GENUINE_PHONE | 1129 | 0.6667 | 6637 | 4076 | 11857 | 47.9% | 21.4% | 32.0% | 42.4% | 50.8% |
| 0 | baseline_legacy_structure | Dev ثابت | clean_no_price_flag | 1087 | 0.7298 | 6163 | 3993 | 10635 | 37.9% | 22.2% | 32.9% | 43.8% | 52.5% |
| 0 | baseline_legacy_structure | SGKF OOF | كل الإعلانات | 5048 | 0.8186 | 5663 | 3098 | 10024 | 41.5% | 25.8% | 38.0% | 48.6% | 57.0% |
| 0 | baseline_legacy_structure | SGKF OOF | GENUINE_PHONE | 4638 | 0.8520 | 5329 | 2986 | 9126 | 36.3% | 27.2% | 39.9% | 51.1% | 59.7% |
| 0 | baseline_legacy_structure | SGKF OOF | clean_no_price_flag | 4519 | 0.8636 | 5167 | 2943 | 8733 | 31.6% | 27.9% | 40.8% | 52.3% | 61.1% |
| 1 | fixed_text_url_regex_scope | Dev ثابت | كل الإعلانات | 1249 | 0.6353 | 6758 | 3981 | 12497 | 51.9% | 23.0% | 33.5% | 42.9% | 50.2% |
| 1 | fixed_text_url_regex_scope | Dev ثابت | GENUINE_PHONE | 1129 | 0.6858 | 6222 | 3653 | 11513 | 43.3% | 24.5% | 35.8% | 46.0% | 53.8% |
| 1 | fixed_text_url_regex_scope | Dev ثابت | clean_no_price_flag | 1087 | 0.7470 | 5737 | 3570 | 10291 | 33.8% | 25.5% | 37.2% | 47.7% | 55.7% |
| 1 | fixed_text_url_regex_scope | SGKF OOF | كل الإعلانات | 5048 | 0.8234 | 5490 | 2927 | 9888 | 39.2% | 26.0% | 38.9% | 50.6% | 59.5% |
| 1 | fixed_text_url_regex_scope | SGKF OOF | GENUINE_PHONE | 4638 | 0.8577 | 5131 | 2833 | 8950 | 33.8% | 27.4% | 41.1% | 53.3% | 62.5% |
| 1 | fixed_text_url_regex_scope | SGKF OOF | clean_no_price_flag | 4519 | 0.8694 | 4970 | 2792 | 8545 | 29.5% | 28.1% | 42.1% | 54.5% | 63.9% |
| 2 | safe_columns_series_stem_and_swap_guard | Dev ثابت | كل الإعلانات | 1249 | 0.6416 | 6590 | 3867 | 12390 | 51.0% | 24.6% | 33.9% | 43.7% | 53.2% |
| 2 | safe_columns_series_stem_and_swap_guard | Dev ثابت | GENUINE_PHONE | 1129 | 0.6922 | 6054 | 3602 | 11395 | 43.8% | 26.3% | 36.5% | 46.7% | 57.0% |
| 2 | safe_columns_series_stem_and_swap_guard | Dev ثابت | clean_no_price_flag | 1087 | 0.7525 | 5573 | 3485 | 10179 | 34.6% | 27.3% | 37.9% | 48.5% | 59.1% |
| 2 | safe_columns_series_stem_and_swap_guard | SGKF OOF | كل الإعلانات | 5048 | 0.8247 | 5528 | 3012 | 9853 | 39.3% | 26.4% | 38.3% | 49.8% | 58.7% |
| 2 | safe_columns_series_stem_and_swap_guard | SGKF OOF | GENUINE_PHONE | 4638 | 0.8589 | 5172 | 2909 | 8913 | 34.0% | 27.9% | 40.4% | 52.5% | 61.7% |
| 2 | safe_columns_series_stem_and_swap_guard | SGKF OOF | clean_no_price_flag | 4519 | 0.8703 | 5016 | 2856 | 8518 | 29.9% | 28.6% | 41.4% | 53.7% | 63.0% |
| 3 | general_to_specific_group_oof_encoding | Dev ثابت | كل الإعلانات | 1249 | 0.6877 | 5793 | 3043 | 11564 | 48.4% | 29.5% | 41.9% | 51.1% | 60.4% |
| 3 | general_to_specific_group_oof_encoding | Dev ثابت | GENUINE_PHONE | 1129 | 0.7426 | 5165 | 2811 | 10420 | 40.2% | 31.6% | 45.2% | 55.1% | 65.2% |
| 3 | general_to_specific_group_oof_encoding | Dev ثابت | clean_no_price_flag | 1087 | 0.8191 | 4565 | 2693 | 8702 | 29.1% | 32.8% | 46.9% | 57.2% | 67.7% |
| 3 | general_to_specific_group_oof_encoding | SGKF OOF | كل الإعلانات | 5048 | 0.8494 | 4876 | 2431 | 9132 | 34.6% | 32.3% | 47.0% | 58.8% | 67.4% |
| 3 | general_to_specific_group_oof_encoding | SGKF OOF | GENUINE_PHONE | 4638 | 0.8846 | 4468 | 2319 | 8059 | 29.0% | 34.3% | 49.7% | 62.2% | 71.1% |
| 3 | general_to_specific_group_oof_encoding | SGKF OOF | clean_no_price_flag | 4519 | 0.8965 | 4293 | 2254 | 7608 | 24.9% | 35.1% | 51.0% | 63.8% | 72.9% |
| 4 | model_key_fold_local_robust_filter | Dev ثابت | كل الإعلانات | 1249 | 0.6818 | 5675 | 2666 | 11673 | 50.3% | 33.7% | 44.7% | 55.2% | 62.3% |
| 4 | model_key_fold_local_robust_filter | Dev ثابت | GENUINE_PHONE | 1129 | 0.7477 | 5000 | 2512 | 10317 | 40.9% | 36.5% | 48.3% | 59.3% | 67.1% |
| 4 | model_key_fold_local_robust_filter | Dev ثابت | clean_no_price_flag | 1087 | 0.8291 | 4368 | 2420 | 8458 | 29.3% | 37.9% | 50.1% | 61.6% | 69.6% |
| 4 | model_key_fold_local_robust_filter | SGKF OOF | كل الإعلانات | 5048 | 0.8512 | 4829 | 2411 | 9077 | 35.1% | 33.1% | 48.0% | 59.3% | 67.6% |
| 4 | model_key_fold_local_robust_filter | SGKF OOF | GENUINE_PHONE | 4638 | 0.8870 | 4421 | 2316 | 7976 | 29.7% | 35.3% | 50.8% | 62.6% | 71.2% |
| 4 | model_key_fold_local_robust_filter | SGKF OOF | clean_no_price_flag | 4519 | 0.8995 | 4232 | 2257 | 7496 | 25.3% | 36.2% | 52.1% | 64.2% | 73.0% |
| 5 | nested_alpha_tuned_word_char_ridge | Dev ثابت | كل الإعلانات | 1249 | 0.6887 | 5642 | 2956 | 11546 | 48.2% | 31.4% | 43.2% | 53.9% | 63.3% |
| 5 | nested_alpha_tuned_word_char_ridge | Dev ثابت | GENUINE_PHONE | 1129 | 0.7443 | 5035 | 2801 | 10386 | 38.9% | 33.7% | 46.6% | 57.8% | 67.8% |
| 5 | nested_alpha_tuned_word_char_ridge | Dev ثابت | clean_no_price_flag | 1087 | 0.8245 | 4430 | 2650 | 8572 | 27.1% | 35.1% | 48.4% | 60.0% | 70.4% |
| 5 | nested_alpha_tuned_word_char_ridge | SGKF OOF | كل الإعلانات | 5048 | 0.8635 | 4669 | 2367 | 8693 | 32.8% | 33.5% | 48.2% | 58.8% | 66.9% |
| 5 | nested_alpha_tuned_word_char_ridge | SGKF OOF | GENUINE_PHONE | 4638 | 0.8945 | 4325 | 2265 | 7705 | 28.3% | 35.5% | 51.0% | 62.1% | 70.5% |
| 5 | nested_alpha_tuned_word_char_ridge | SGKF OOF | clean_no_price_flag | 4519 | 0.9064 | 4141 | 2222 | 7233 | 23.9% | 36.4% | 52.4% | 63.7% | 72.3% |
| 6 | catboost_800_log_target | Dev ثابت | كل الإعلانات | 1249 | 0.6905 | 5583 | 2999 | 11514 | 47.8% | 30.7% | 43.7% | 53.5% | 62.3% |
| 6 | catboost_800_log_target | Dev ثابت | GENUINE_PHONE | 1129 | 0.7483 | 4975 | 2728 | 10304 | 38.7% | 32.9% | 47.1% | 57.7% | 66.8% |
| 6 | catboost_800_log_target | Dev ثابت | clean_no_price_flag | 1087 | 0.8323 | 4359 | 2598 | 8378 | 26.7% | 34.2% | 48.9% | 59.9% | 69.3% |
| 6 | catboost_800_log_target | SGKF OOF | كل الإعلانات | 5048 | 0.8720 | 4567 | 2301 | 8419 | 32.6% | 33.5% | 48.9% | 59.3% | 67.2% |
| 6 | catboost_800_log_target | SGKF OOF | GENUINE_PHONE | 4638 | 0.9029 | 4216 | 2223 | 7393 | 28.1% | 35.6% | 51.9% | 62.6% | 70.7% |
| 6 | catboost_800_log_target | SGKF OOF | clean_no_price_flag | 4519 | 0.9150 | 4030 | 2181 | 6896 | 23.7% | 36.5% | 53.2% | 64.2% | 72.4% |
| 7 | oof_weighted_catboost_lightgbm_xgboost | Dev ثابت | كل الإعلانات | 1249 | 0.6421 | 6200 | 3203 | 12380 | 51.7% | 30.2% | 40.9% | 48.3% | 56.0% |
| 7 | oof_weighted_catboost_lightgbm_xgboost | Dev ثابت | GENUINE_PHONE | 1129 | 0.7068 | 5583 | 2983 | 11122 | 42.0% | 32.4% | 44.0% | 51.8% | 59.7% |
| 7 | oof_weighted_catboost_lightgbm_xgboost | Dev ثابت | clean_no_price_flag | 1087 | 0.7735 | 5051 | 2885 | 9737 | 32.0% | 33.6% | 45.4% | 53.4% | 61.5% |
| 7 | oof_weighted_catboost_lightgbm_xgboost | SGKF OOF | كل الإعلانات | 5048 | 0.8395 | 5111 | 2728 | 9428 | 37.4% | 29.5% | 43.2% | 54.1% | 62.7% |
| 7 | oof_weighted_catboost_lightgbm_xgboost | SGKF OOF | GENUINE_PHONE | 4638 | 0.8738 | 4734 | 2596 | 8429 | 32.0% | 31.4% | 45.9% | 57.2% | 65.8% |
| 7 | oof_weighted_catboost_lightgbm_xgboost | SGKF OOF | clean_no_price_flag | 4519 | 0.8855 | 4562 | 2529 | 8003 | 27.6% | 32.2% | 47.0% | 58.6% | 67.4% |
| 8 | ensemble_series_tier_coldstart_features | Dev ثابت | كل الإعلانات | 1249 | 0.6499 | 6062 | 3225 | 12245 | 51.1% | 29.2% | 41.1% | 50.6% | 58.4% |
| 8 | ensemble_series_tier_coldstart_features | Dev ثابت | GENUINE_PHONE | 1129 | 0.7148 | 5426 | 3039 | 10970 | 41.4% | 31.5% | 44.3% | 54.3% | 62.4% |
| 8 | ensemble_series_tier_coldstart_features | Dev ثابت | clean_no_price_flag | 1087 | 0.7878 | 4856 | 2969 | 9424 | 30.7% | 32.7% | 45.7% | 56.0% | 64.4% |
| 8 | ensemble_series_tier_coldstart_features | SGKF OOF | كل الإعلانات | 5048 | 0.8399 | 5106 | 2722 | 9415 | 37.2% | 29.6% | 43.6% | 54.5% | 63.6% |
| 8 | ensemble_series_tier_coldstart_features | SGKF OOF | GENUINE_PHONE | 4638 | 0.8746 | 4730 | 2599 | 8400 | 31.8% | 31.4% | 46.1% | 57.5% | 66.9% |
| 8 | ensemble_series_tier_coldstart_features | SGKF OOF | clean_no_price_flag | 4519 | 0.8868 | 4554 | 2537 | 7955 | 27.5% | 32.1% | 47.2% | 58.9% | 68.5% |
| 9 | ensemble_oof_smearing_calibration | Dev ثابت | كل الإعلانات | 1249 | 0.6433 | 6145 | 3196 | 12359 | 54.6% | 30.0% | 41.2% | 49.7% | 57.3% |
| 9 | ensemble_oof_smearing_calibration | Dev ثابت | GENUINE_PHONE | 1129 | 0.7093 | 5517 | 3019 | 11073 | 44.2% | 32.4% | 44.1% | 53.3% | 61.4% |
| 9 | ensemble_oof_smearing_calibration | Dev ثابت | clean_no_price_flag | 1087 | 0.7919 | 4899 | 2893 | 9333 | 32.6% | 33.5% | 45.6% | 55.1% | 63.5% |
| 9 | ensemble_oof_smearing_calibration | SGKF OOF | كل الإعلانات | 5048 | 0.8392 | 5179 | 2743 | 9437 | 40.4% | 30.8% | 42.5% | 52.0% | 60.3% |
| 9 | ensemble_oof_smearing_calibration | SGKF OOF | GENUINE_PHONE | 4638 | 0.8733 | 4803 | 2613 | 8445 | 34.7% | 32.7% | 45.0% | 54.8% | 63.4% |
| 9 | ensemble_oof_smearing_calibration | SGKF OOF | clean_no_price_flag | 4519 | 0.8867 | 4610 | 2552 | 7960 | 29.9% | 33.5% | 46.0% | 56.1% | 64.9% |
| 10 | v3_5g_and_single_spec_rescue | Dev ثابت | كل الإعلانات | 1249 | 0.6988 | 5870 | 3329 | 11357 | 51.1% | 29.9% | 40.8% | 52.1% | 59.5% |
| 10 | v3_5g_and_single_spec_rescue | Dev ثابت | GENUINE_PHONE | 1127 | 0.7594 | 5260 | 3150 | 10079 | 42.6% | 32.3% | 44.2% | 56.0% | 63.8% |
| 10 | v3_5g_and_single_spec_rescue | Dev ثابت | clean_no_price_flag | 1085 | 0.8467 | 4644 | 3034 | 8013 | 30.6% | 33.4% | 45.7% | 58.0% | 66.1% |
| 10 | v3_5g_and_single_spec_rescue | SGKF OOF | كل الإعلانات | 5048 | 0.8594 | 4877 | 2564 | 8825 | 35.8% | 32.1% | 45.8% | 56.5% | 64.3% |
| 10 | v3_5g_and_single_spec_rescue | SGKF OOF | GENUINE_PHONE | 4637 | 0.8896 | 4521 | 2449 | 7884 | 31.0% | 34.1% | 48.5% | 59.7% | 67.7% |
| 10 | v3_5g_and_single_spec_rescue | SGKF OOF | clean_no_price_flag | 4518 | 0.9009 | 4342 | 2390 | 7443 | 26.3% | 34.9% | 49.6% | 61.2% | 69.3% |
| 11 | v3_guarded_factory_catalog_features | Dev ثابت | كل الإعلانات | 1249 | 0.6996 | 5975 | 3299 | 11343 | 51.1% | 28.7% | 39.8% | 50.9% | 60.0% |
| 11 | v3_guarded_factory_catalog_features | Dev ثابت | GENUINE_PHONE | 1127 | 0.7594 | 5372 | 3067 | 10078 | 42.8% | 31.1% | 42.9% | 54.7% | 64.5% |
| 11 | v3_guarded_factory_catalog_features | Dev ثابت | clean_no_price_flag | 1085 | 0.8484 | 4761 | 2937 | 7968 | 30.9% | 32.1% | 44.4% | 56.5% | 66.7% |
| 11 | v3_guarded_factory_catalog_features | SGKF OOF | كل الإعلانات | 5048 | 0.8561 | 4896 | 2548 | 8928 | 35.7% | 31.9% | 45.6% | 56.9% | 64.5% |
| 11 | v3_guarded_factory_catalog_features | SGKF OOF | GENUINE_PHONE | 4637 | 0.8858 | 4538 | 2435 | 8017 | 30.7% | 33.9% | 48.4% | 60.1% | 67.8% |
| 11 | v3_guarded_factory_catalog_features | SGKF OOF | clean_no_price_flag | 4518 | 0.8970 | 4361 | 2394 | 7590 | 26.2% | 34.8% | 49.6% | 61.6% | 69.5% |
| 12 | v3_msrp_band_hierarchical_prior | Dev ثابت | كل الإعلانات | 1249 | 0.6908 | 6027 | 3364 | 11508 | 51.1% | 28.3% | 40.5% | 50.8% | 59.5% |
| 12 | v3_msrp_band_hierarchical_prior | Dev ثابت | GENUINE_PHONE | 1127 | 0.7498 | 5427 | 3173 | 10277 | 42.8% | 30.6% | 43.7% | 54.8% | 63.9% |
| 12 | v3_msrp_band_hierarchical_prior | Dev ثابت | clean_no_price_flag | 1085 | 0.8389 | 4813 | 3016 | 8216 | 31.0% | 31.7% | 45.3% | 56.7% | 66.1% |
| 12 | v3_msrp_band_hierarchical_prior | SGKF OOF | كل الإعلانات | 5048 | 0.8545 | 4893 | 2561 | 8977 | 35.6% | 32.0% | 45.7% | 56.6% | 64.2% |
| 12 | v3_msrp_band_hierarchical_prior | SGKF OOF | GENUINE_PHONE | 4637 | 0.8836 | 4541 | 2460 | 8093 | 30.7% | 34.1% | 48.5% | 59.8% | 67.7% |
| 12 | v3_msrp_band_hierarchical_prior | SGKF OOF | clean_no_price_flag | 4518 | 0.8946 | 4367 | 2419 | 7677 | 26.2% | 34.9% | 49.7% | 61.2% | 69.4% |
| 13 | v3_inner_oof_log_space_blend | Dev ثابت | كل الإعلانات | 1249 | 0.6808 | 6054 | 3414 | 11691 | 51.0% | 28.3% | 39.9% | 50.0% | 58.9% |
| 13 | v3_inner_oof_log_space_blend | Dev ثابت | GENUINE_PHONE | 1127 | 0.7390 | 5457 | 3225 | 10497 | 42.7% | 30.6% | 42.9% | 53.9% | 63.5% |
| 13 | v3_inner_oof_log_space_blend | Dev ثابت | clean_no_price_flag | 1085 | 0.8271 | 4850 | 3070 | 8510 | 31.0% | 31.7% | 44.4% | 55.7% | 65.7% |
| 13 | v3_inner_oof_log_space_blend | SGKF OOF | كل الإعلانات | 5048 | 0.8539 | 4889 | 2542 | 8995 | 35.5% | 31.7% | 45.9% | 56.6% | 64.4% |
| 13 | v3_inner_oof_log_space_blend | SGKF OOF | GENUINE_PHONE | 4637 | 0.8832 | 4538 | 2454 | 8108 | 30.6% | 33.8% | 48.7% | 59.8% | 67.9% |
| 13 | v3_inner_oof_log_space_blend | SGKF OOF | clean_no_price_flag | 4518 | 0.8942 | 4364 | 2408 | 7693 | 26.1% | 34.6% | 49.8% | 61.2% | 69.5% |
| 14 | iter6_champion_plus_verified_gsm_specs | Dev ثابت | كل الإعلانات | 1249 | 0.7154 | 5404 | 2963 | 11040 | 46.5% | 30.9% | 45.0% | 54.8% | 64.5% |
| 14 | iter6_champion_plus_verified_gsm_specs | Dev ثابت | GENUINE_PHONE | 1129 | 0.7734 | 4782 | 2736 | 9776 | 36.7% | 33.1% | 48.0% | 58.5% | 69.1% |
| 14 | iter6_champion_plus_verified_gsm_specs | Dev ثابت | clean_no_price_flag | 1087 | 0.8641 | 4145 | 2633 | 7544 | 24.8% | 34.4% | 49.9% | 60.8% | 71.7% |
| 14 | iter6_champion_plus_verified_gsm_specs | SGKF OOF | كل الإعلانات | 5048 | 0.8760 | 4430 | 2280 | 8285 | 30.8% | 34.6% | 48.9% | 59.6% | 68.0% |
| 14 | iter6_champion_plus_verified_gsm_specs | SGKF OOF | GENUINE_PHONE | 4638 | 0.9058 | 4080 | 2171 | 7282 | 25.9% | 36.7% | 51.8% | 63.0% | 71.6% |
| 14 | iter6_champion_plus_verified_gsm_specs | SGKF OOF | clean_no_price_flag | 4519 | 0.9180 | 3900 | 2139 | 6770 | 22.2% | 37.6% | 53.1% | 64.6% | 73.4% |
| 15 | iter14_with_coldstart_hw_prior | Dev ثابت | كل الإعلانات | 1249 | 0.7147 | 5394 | 2927 | 11055 | 46.4% | 30.9% | 45.1% | 55.5% | 64.1% |
| 15 | iter14_with_coldstart_hw_prior | Dev ثابت | GENUINE_PHONE | 1129 | 0.7734 | 4775 | 2732 | 9776 | 36.7% | 33.1% | 48.1% | 59.4% | 68.7% |
| 15 | iter14_with_coldstart_hw_prior | Dev ثابت | clean_no_price_flag | 1087 | 0.8628 | 4143 | 2660 | 7577 | 25.0% | 34.4% | 50.0% | 61.6% | 71.3% |
| 15 | iter14_with_coldstart_hw_prior | SGKF OOF | كل الإعلانات | 5048 | 0.8760 | 4422 | 2242 | 8287 | 30.7% | 34.9% | 48.7% | 59.8% | 68.2% |
| 15 | iter14_with_coldstart_hw_prior | SGKF OOF | GENUINE_PHONE | 4638 | 0.9059 | 4071 | 2151 | 7279 | 25.9% | 36.9% | 51.5% | 63.1% | 71.7% |
| 15 | iter14_with_coldstart_hw_prior | SGKF OOF | clean_no_price_flag | 4519 | 0.9182 | 3890 | 2130 | 6765 | 22.1% | 37.8% | 52.8% | 64.7% | 73.5% |

## الاختيار النهائي

اختيرت الدورة 15 (iter14_with_coldstart_hw_prior) بعد بوابة البطل؛ R²=0.9059 وMAE=4071 ج.م على GENUINE_PHONE ضمن SGKF. Dev بقي معيار تحقق ثابتًا ولم يدخل في اختيار الدورة. حزمة التنبؤ النهائية وملف الإعدادات يطابقان Iter 15.

## تشخيص البيانات والتسرب

- لا توجد أسعار مفقودة. price_flag ظل تشخيصًا بعد التنبؤ فقط (Train=133، Dev=49). شريحة Dev التي تحمل price_flag تضم 49 صفًا وتمثل 37.5% من SSE للنموذج النهائي.
- أعلى 30 خطأ Dev تمثل 71.2% من مجموع مربعات الأخطاء؛ 9 منها أسعارها 80 ألف جنيه أو أكثر. أعلى 30 خطأ OOF تمثل 33.9% من SSE OOF. أبرز السبب: موديلات رائدة وجديدة غير ممثلة جيدًا، عناوين مبهمة، وبعض إعلانات التقسيط.
- نطاق P15–P85 عُيّر من OOF على Train فقط؛ التغطية المرصودة Train=70.0% وDev=65.2%. لم تدخل أسعار Dev في معايرة النطاق.
- أعلى R² أحادي للميزات الرقمية الآمنة=0.565، دون استعمال نتيجة Dev.
- RAM والتخزين الآمنان مفقودان في معظم الصفوف؛ لا يوجد استكمال سعري. تم تمريرهما فقط عند وجود مصدر مدرج في القائمة الآمنة؛ وإلا استُخدم استخراج محافظ من النص.
- لا تمرر الميزات price أو ref_* أو storage_gb/ram_gb الأصليين أو flags والسعر المشتق. قائمة الميزات الفعلية في `feature_list.txt`.
- ترميز الهدف الهرمي وRidge النصي من مكونات Iter 6 الفائز، ويُحسبان داخل الطيات. اختُبر إضافة المواصفات الموثقة فوق هذه المكونات في Iter 14/15؛ لا تُستخدم تلك الميزات في الحزمة النهائية إلا إذا تجاوزت بوابة البطل.
- فلتر القيم الشاذة يُلائم robust median/MAD على تدريب الطية فقط ولا يغير أهداف التقييم أو Dev.
- التقسيم StratifiedGroupKFold بخمس طيات؛ مجموعات التكرار تعتمد dup_candidate_id + المنطقة + التخزين الآمن عند توفرها، وإلا عنوانًا غنيًا مع المنطقة؛ العناوين العامة تُترك كسجلات منفصلة.

## أعلى الأخطاء والقيود

توجد ملفات أعلى 30 خطأ لكل دورة على Dev وOOF في `predictions/`. أخطاء Dev للتشخيص فقط ولم تستخدم لصياغة قواعد. لا أصف R²≥0.82 بأنه محقق دون نتيجة فعلية. نطاق النص النظيف يعتمد على ScopeGate حتمي من العنوان والرابط فقط؛ احتمال أخطاء regex قائم، لذلك تقرير كامل الصفوف يظل المرجع الواقعي.

## أمان وإعادة التشغيل

- لا اتصال شبكي ولا scraping.
- بصمة بيانات Train=cf51ea83ca760e7421d718d3f6b5acdb0c4be0feb12a7e051ce686b9c9f47ee8 وDev=2793b9cae8851b25d9a0e1cbfd0766110052c59d8c95a7b43ffe7e7778100d24. ملف Dev لم يدخل التدريب أو المعايرة.
- الملفات والتنبؤات في هذا المجلد. التشغيل: `python run_loop.py`؛ التنبؤ الجديد: `python predict.py input.csv output.csv`.
- الإصدارات: `{"python": "3.13.9", "pandas": "2.3.3", "numpy": "2.3.4", "sklearn": "1.7.2", "catboost": "1.2.10", "scipy": "1.16.3", "lightgbm": "4.7.0", "xgboost": "3.3.0"}`


## بوابة البطل والمنافسين

Iter 6 المحفوظ: SGKF GENUINE_PHONE R²=0.9029، MAE=4216 ج.م. شرط الترقية هو تجاوز R²=0.9029. اختير Iter 15، وR²=0.9059، MAE=4071 ج.م. اجتاز المنافس البوابة.
الدورات 10–13 معطلة كليًا في الكود النشط بعد إزالة تخمينات الكتالوج المحلي. نتائجها السابقة محفوظة كسجل تاريخي فقط ولا تدخل بوابة الاعتماد.

## أداء البداية الباردة

| الدورة | OOF بارد ونظيف بلا price_flag | n | R² | MAE (ج.م) |
|---:|---|---:|---:|---:|
| 10 | Train OOF | 184 | 0.6061 | 7714 |
| 10 | Dev ثابت | 60 | 0.5092 | 9025 |
| 11 | Train OOF | 184 | 0.5005 | 7946 |
| 11 | Dev ثابت | 60 | 0.5766 | 8764 |
| 12 | Train OOF | 184 | 0.4400 | 8214 |
| 12 | Dev ثابت | 60 | 0.4938 | 9164 |
| 13 | Train OOF | 184 | 0.4309 | 8169 |
| 13 | Dev ثابت | 60 | 0.3958 | 9640 |
| 14 | Train OOF | 370 | 0.6577 | 5530 |
| 14 | Dev ثابت | 120 | 0.5014 | 6198 |
| 15 | Train OOF | 370 | 0.6518 | 5531 |
| 15 | Dev ثابت | 120 | 0.4944 | 6257 |

## ملفات محرك الترشيح

- `recommendation_catalog.csv`: 4449 إعلانًا نظيفًا، بسعر عادل OOF ومواصفات المرجع عند تطابق الاسم.
- `model_market_summary.csv`: 281 موديلًا بثلاثة إعلانات نظيفة على الأقل، مع متوسط ونطاق أسعار OOF ومواصفات الهاتف.
- فروق السعر مؤشرات تعليمية من بيانات Train وليست أسعار سوق مباشرة.


## مواصفات المصدر والتعويض

- نسخة المصدر: 817 مفتاحًا؛ حالات المصدر: `{"matched": 513, "review_multiple_variants": 178, "unmatched": 112, "web_filled_review": 9, "web_filled": 5}`.
- التنظيف محلي، بلا اتصال إنترنت. سنة الإصدار تستخدم release_year ثم release_year_max. البطارية تستخدم وسيط القيم، الشاشة تأخذ أكبر قياس، وشريحة التصنيع nm وقوة المعالج والجيل الخامس مشتقة من نصوص المواصفات.
- الرام والتخزين يملآن الحقول الآمنة فقط عندما تتساوى حدود النسخة الدنيا والعليا. الحدود نفسها تبقى ميزات مستقلة. لا تُخمّن الحالة أو صحة البطارية.
- توجد حدود رام متعارضة بعد التصحيح الصريح (مثل حد أدنى أعلى من الحد الأقصى). وُسم التعارض وأُفرغ الحد الأدنى المتناقض، لذلك لا تُعامل الحالة كنسخة واحدة ولا يحدث تعويض آمن.
- أسماء التوصيات تأتي من مفتاح مواصفات مرجعي أو alias مطابق؛ الإعلانات التي لم تطابق مصدرًا لا تُجَمّع تحت اسم ملوث من العنوان.
