# Progress Log

## Milestone 1 — Dataset acquisition, audit, schema analysis, initial EDA

Status: **complete and verified.**

Environment: Python 3.9.6, venv at `.venv`, pandas 2.3.3, numpy 2.0.2,
scikit-learn 1.6.1, XGBoost 2.1.4, Plotly 7.1.0, Streamlit 1.50.0.

### Done

- Downloaded all nine original CSVs from Olist's public GitHub mirror
  (`olist/work-at-olist-data`), 250 MB total, into `data/raw/`.
  `src/download_data.py` makes this repeatable with an optional Kaggle path.
- `src/audit_olist.py` runs clean and writes:
  `file_inventory.csv`, `schema.csv`, `missing_values.csv`, `duplicate_rows.csv`,
  `key_checks.csv`, `relationship_cards.csv`, `timestamp_checks.csv`,
  `audit_summary.txt`, `data_quality_report.md`.
- `src/data_processing.py` builds a 99,441-row order-level table (48 columns)
  with items, payments, reviews, seller, category and geo-distance features;
  asserts the row count equals the orders table; saves
  `data/processed/order_level.parquet`.
- `src/eda_olist.py` writes `eda_summary.md`, `eda_results.json`,
  `state_performance.csv`, `seller_performance.csv`, `monthly_trend.csv`,
  and seven PNG plus two interactive HTML figures.
- `notebooks/01_data_audit.ipynb` and `notebooks/02_eda.ipynb` execute top to
  bottom with no errors (checked with nbconvert).

### Verified numbers

- Orders 99,441; delivered 96,478 (97.02%); complete delivery timestamps 96,470.
- Late vs estimate 7,826 orders (8.11%); median delay when late 5.81 days.
- Mean/median delivery 12.56 / 10.22 days.
- Mean freight 22.87 BRL; median freight ratio 22.4%.
- Same-state 7.95 days / 6.06% late vs cross-state 15.15 days / 9.27% late.
- Review mean 2.57 late vs 4.29 on time; 1-star 46.1% vs 6.6%.
- Seller late rate p10/median/p90 = 2.7% / 6.9% / 12.9% (207 sellers, 100+ orders).

### Data-quality findings

- `review_id` not unique: 814 repeated rows, 789 across different orders,
  547 orders with multiple reviews. Aggregate by `order_id`.
- 610 products without category name, 13 named categories without translation.
- Geolocation: 1,000,163 rows for 19,015 ZIP prefixes, 261,831 exact
  duplicate rows; must aggregate before join.
- 166 orders have carrier handover before purchase (impossible); 14 deliveries
  took over 180 days. No delivery or approval before purchase.

### Blockers / limitations

- No courier identity, fleet, vehicle or route data. Courier comparison will be
  simulated and labeled as such.

## Milestone 3 — Feature engineering (leak-safe, time-aware)

Status: **complete and verified. Stop for review before models.**

### Done

- `src/feature_engineering.py` builds 39 model features and 2 targets
  (`delivery_days`, `is_late`) on 99,441 orders.
- Historical seller statistics (prior orders, expanding mean/median delivery,
  late rate, freight mean) use only earlier orders of the same seller.
- Customer history uses only prior orders of the same buyer (order count).
- Global prior statistics are expanding means shifted by one row.
- Cold-start values (first order per seller) are filled with the global prior,
  then the dataset median.
- Chronological split helper: 70 / 15 / 15 by purchase time.
- `data/processed/features.parquet` and `feature_manifest.json`.
- `notebooks/03_feature_engineering.ipynb` runs end to end and proves no
  leakage: feature list and targets are disjoint; forbidden columns absent;
  seller history verified by hand; temporal stability test shows 0 mismatches
  once cold-start rows are excluded.

### Feature groups

- Time: year, month, day of week, hour, weekend, November flag.
- Order/product: item count, product count, seller count, item value, freight,
  order value, freight ratio, weight, max weight, volume.
- Geography: customer state, seller state, same state, great-circle distance.
- Category: top 20 plus other/unknown.
- Payments: total, installments, types, mode, max installments, card/voucher flags.
- Known at purchase: estimated days, approval hours.
- History: seller prior orders and expanding delivery/freight/late stats,
  customer prior orders, global prior delivery/late rate.

### Leakage controls

- Targets and post-delivery columns (`delay_days`, `review_score`,
  `handover_days`, `transit_days`, delivery dates) are never features.
- No future rows are used in any expanding window.
- Splits are chronological.

## Next

- Milestone 4: ETA and late-delivery models with chronological splits.

## Milestone 4 — ETA and late-delivery models

Status: **complete and verified.**

- `src/train_models.py`: chronological 70/15/15 split; preprocessor fit on
  train only; best model by validation refit on train+validation, tested once.
- ETA: XGBoost selected. Test MAE 3.43 days / RMSE 5.10 vs median baseline
  MAE 5.10. Random Forest (val MAE 6.36) and Linear Regression (7.23) behind.
- Late: Logistic Regression selected (ROC-AUC 0.77 val / 0.68 test,
  PR-AUC 0.16 / 0.12). Threshold tuned on validation only (0.36); at 0.5
  almost nothing is flagged because the late rate is ~8%. Test precision
  0.22 / recall 0.03 — late delivery at purchase time is only weakly
  predictable from these features; reported honestly, not hidden.
- `models/eta_model.joblib`, `models/late_model.joblib`,
  `models/model_manifest.json` (SHA-256 per file).
- `reports/model_results.json`, `reports/calibration_table.csv`.
- `notebooks/04_model_training.ipynb` executed end to end.

## Milestone 5 — Recommendation

Status: **complete and verified.**

- `src/recommendation.py` ranks real sellers (100+ orders, 209 candidates)
  for a fixed order with the trained models; labeled simulation (no courier
  data in Olist).
- `notebooks/05_recommendation.ipynb` executed end to end.

## Milestones 6-7 — Dashboard and deployment

Status: **complete and verified locally.**

- `app.py`: Overview, Delivery prediction, Seller recommendation, Model
  report. Read-only; optional `DASHBOARD_PASSWORD` gate.
- `.streamlit/config.toml` disables usage stats. Deployment instructions
  in README section 11.

## Milestone 8 — Security

Status: **complete and verified.**

- `src/security.py`: hash-verified model loading, path-traversal guard,
  allow-list and numeric validation, injection-pattern detection,
  constant-time password comparison.
- `src/security_checks.py`: source scan (0 findings), live validator probes
  (all rejected), model hash check (pass).
- `tests/test_security.py`, `tests/test_recommendation.py`: 8 passed.
- `SECURITY.md`: threat model. No SQL, no LLM, no admin, no writes.

## Proof pass — clean-clone verification

Status: **defects found and fixed.**

- Clean clone exposed missing tracked files: `reports/model_results.json`,
  `reports/calibration_table.csv`, and dashboard data. Fixed: these small
  aggregates are now tracked; the 22 MB order parquet stays local.
- Dashboard now reads tracked aggregates (`reports/dashboard_monthly.csv`,
  `reports/dashboard_sellers.csv`, `data/dashboard_snapshot.json`) so a
  clean clone runs without the local pipeline.
- Recommendation tests now pass on a clean clone (8 passed, 0 skipped).
- All four dashboard pages exercised via AppTest; Predict and Rank buttons
  return values with no page error. Injection note is ignored with a warning.
- Tampered model file (one byte changed) is rejected by hash check.
- Git history secret scan: only the detector pattern itself matches.

### Late-model improvement attempt (honest result)

- Tried: class-weighted logistic regression, XGBoost with
  `scale_pos_weight` 10.05, HistGradientBoosting (plain and balanced),
  and leak-safe derived features inside the pipeline (distance x
  not-same-state, estimate minus seller history, log distance/value,
  seller-vs-global gaps, history flag, weight per item).
- Best validation F1 stays plain logistic regression (0.2571).
  Balanced variants: 0.2545 / 0.2495 / 0.2481. None shipped.
- A PR-AUC selection + flag-share floor experiment chose
  `xgboost_weighted_derived`; test PR-AUC fell to 0.082 (vs 0.115).
  Reverted. The shipped late model is unchanged in behavior.
- Root cause is score drift, not the cut alone: late rates are
  9.1% train, 5.4% validation, 6.6% test. The validation cut 0.36
  flags 11.5% of validation orders but only 0.7% of test orders.
  Test recall 0.025 is reported as-is.
