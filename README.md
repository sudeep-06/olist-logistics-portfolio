# Olist Logistics Recommendation System

A portfolio project that turns the real Olist Brazilian e-commerce dataset into a
logistics intelligence system: delivery-time prediction, late-delivery risk,
seller recommendation and freight analysis, plus a Streamlit dashboard.

**Status:** Milestone 1 complete (data acquisition, audit, schema analysis, EDA).
Later milestones are listed in [PROGRESS.md](PROGRESS.md).

![Delivery status and duration](reports/figures/01_status_and_delivery_days.png)

## Scope of this milestone

1. Acquire the nine original CSV files.
2. Audit every file: row counts, columns, types, missing values, duplicates.
3. Validate primary and foreign keys.
4. Measure join cardinality so joins never multiply order rows.
5. Run logistics-focused EDA on the real data.

> **Data limitation.** Olist has no courier identity per order and no fleet,
> vehicle or route data. A courier-versus-courier recommendation model cannot be
> trained on this dataset. The project builds recommendations from variables that
> exist: seller, distance, freight, delivery history and estimated dates. Any
> courier comparison will be labeled as simulated.

## 1. Environment

Python 3.9+ works. The project was verified on Python 3.9.6 with pandas 2.3.3,
scikit-learn 1.6.1, XGBoost 2.1.4, Plotly 7.1.0 and Streamlit 1.50.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Get the data

```bash
python src/download_data.py
```

This downloads the nine files from Olist's public GitHub mirror into `data/raw/`.
Existing files are skipped. For the original Kaggle archive instead:

```bash
pip install kaggle
# put your token at ~/.kaggle/kaggle.json
python src/download_data.py --kaggle
```

Source: <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>
License: CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike).
Raw data is not committed to git.

## 3. Run the pipeline

```bash
python src/audit_olist.py       # audit reports -> reports/
python src/data_processing.py   # order-level table -> data/processed/order_level.parquet
python src/eda_olist.py         # EDA reports and figures -> reports/
```

Then run the notebooks:

```bash
jupyter lab    # notebooks/01_data_audit.ipynb, notebooks/02_eda.ipynb
```

## 4. What the audit found

| Table | Rows | Notes |
|---|---:|---|
| orders | 99,441 | one row per order, `order_id` unique |
| order_items | 112,650 | one-to-many with orders |
| order_payments | 103,886 | one-to-many with orders |
| order_reviews | 99,224 | one-to-many with orders |
| customers | 99,441 | 96,096 unique buyers |
| sellers | 3,095 | |
| products | 32,951 | |
| geolocation | 1,000,163 | 19,015 ZIP prefixes |
| category translation | 71 | |

- All 12 key and foreign-key checks pass except two known source quirks.
- **`review_id` is not unique:** 814 review rows repeat an existing `review_id`
  and 789 of them point at a different order. 547 orders have more than one
  review row. Reviews are aggregated by `order_id`.
- **Category gaps:** 610 products have no category name and 13 named categories
  have no translation. Both stay "unknown"; nothing is invented.
- **Geolocation must be aggregated.** A raw join would multiply rows by an
  average of about 52 coordinate observations per ZIP prefix.
- **Timestamp anomalies:** 166 orders record carrier handover before the
  purchase timestamp (impossible, treated as recording error). 14 deliveries
  took more than 180 days. No order was delivered or approved before purchase.
- **Geolocation has 261,831 exact duplicate rows**, including repeated
  coordinates. Aggregating to one coordinate per ZIP prefix removes them.

## 5. Logistics EDA highlights (real values)

| Metric | Value |
|---|---|
| Delivered orders | 96,478 (97.02%) |
| Delivered orders with complete timestamps | 96,470 |
| Orders late versus estimate (all statuses) | 7,827 |
| Mean / median delivery time | 12.56 / 10.22 days |
| Late versus estimate | 7,826 orders (8.11%) |
| Median delay when late | 5.81 days |
| Mean freight | 22.87 BRL (median 17.18) |
| Median freight-to-item-value ratio | 22.4% |
| Sao Paulo share of orders | 41.98% |
| Same-state delivery time | 7.95 days vs 15.15 cross-state |
| Late rate same-state / cross-state | 6.06% / 9.27% |
| Mean review score late / on time | 2.57 / 4.29 |
| One-star reviews when late | 46.1% (6.6% when on time) |
| Seller late rate, p10 / median / p90 (100+ orders) | 2.7% / 6.9% / 12.9% |

![Late rate by state](reports/figures/04_late_rate_by_state.png)

Full output: [`reports/eda_summary.md`](reports/eda_summary.md),
[`reports/data_quality_report.md`](reports/data_quality_report.md).

## 6. Data grain and join rules

- `orders`: one row per order.
- `order_items`, `payments`, `reviews`: many rows per order. Aggregate first.
- `customers`: one row per order-level customer. Use `customer_unique_id` for
  repeat-buyer analysis.
- `geolocation`: many coordinates per ZIP prefix. Aggregate to one coordinate
  per prefix (median) before joining.
- `src/data_processing.build_order_level()` applies all of these rules in one
  place and asserts that the row count equals the orders table.

## 7. Project layout

```
app.py                 Streamlit dashboard (Milestone 7)
src/
  download_data.py     dataset acquisition
  audit_olist.py       data-quality audit
  data_processing.py   order-level table, joins, geography
  eda_olist.py         logistics EDA and figures
notebooks/             01_data_audit.ipynb, 02_eda.ipynb
data/raw/              original CSVs (not committed)
data/processed/        order_level.parquet
reports/               audit CSVs, markdown reports, figures
```

## 8. Limitations

- Historical snapshot only (2016-09 to 2018-10); no live feed.
- No courier, vehicle, route or hub data.
- Seasonality is historical, not current.
- Delivery timestamps are missing for non-delivered orders, so delivery-duration
  modelling uses delivered orders only.

---

## 9. Models (Milestone 4)

Chronological 70/15/15 split by purchase time. Preprocessor fit on train only.
Best model chosen on validation, refit on train+validation, tested once.

| Task | Best model | Test result |
|---|---|---|
| ETA (`delivery_days`) | XGBoost | MAE 3.43 days, RMSE 5.10 (median baseline MAE 5.10) |
| Late (`is_late`) | Logistic Regression | ROC-AUC 0.68, PR-AUC 0.12 at validation threshold 0.36; precision 0.22 / recall 0.03 on test |

Late delivery is hard to predict at purchase time from these features.
Class-weighted variants, HistGradientBoosting, and leak-safe derived
features were tried; none beat plain logistic regression on validation
F1 (0.257). A PR-AUC-selection experiment was reverted after it proved
worse on test (PR-AUC 0.082 vs 0.115). The main cause is score drift:
late rates fall 9.1% (train) to 5.4% (validation) to 6.6% (test), and the
validation cut (0.36) flags only 0.7% of test orders, so test recall is
0.025. Full tables: `reports/model_results.json`,
`reports/calibration_table.csv`.

```bash
python src/train_models.py
```

## 10. Recommendation (Milestone 5)

`src/recommendation.py` ranks **real sellers** (100+ orders) for one fixed
order using the trained models. Olist has no courier data, so this is a
**simulation over real sellers**, labeled as such — not a courier comparison.

## 11. Dashboard (Milestones 6-7)

```bash
streamlit run app.py   # http://127.0.0.1:8501
```

Pages: Overview, Delivery prediction, Seller recommendation, Model report.
The app is read-only: no database, no accounts, no admin, no writes.
For public deployment, set `DASHBOARD_PASSWORD` (env var or Streamlit
secrets) — see `SECURITY.md`. Streamlit Community Cloud works from this
repo: main file `app.py`, Python 3.9-3.11 recommended.

## 12. Security (Milestone 8)

No SQL anywhere (no injection surface), no LLM call (no prompt injection),
no admin/write path, model files load only after a SHA-256 check.

```bash
python src/security_checks.py
python -m pytest tests/ -q
```

See `SECURITY.md` for the full threat model.

## 13. Deploy to Streamlit Community Cloud (with password gate)

The app is ready for Streamlit Community Cloud. It reads only small
tracked files, so no data upload is needed.

1. Open <https://share.streamlit.io> and sign in with GitHub account `sudeep-06`.
2. Click **New app**. Set:
   - Repository: `sudeep-06/olist-logistics-portfolio`
   - Branch: `main`
   - Main file path: `app.py`
3. Click **Advanced settings**. Set Python version to **3.11**.
4. Click **Deploy**. Wait for the first build to finish.
5. Open the app menu (top-right) → **Settings** → **Secrets**. Paste:

   ```toml
   DASHBOARD_PASSWORD = "your-strong-password-here"
   ```

   Replace the value with a long random password. Never commit this
   value to git. Save and reboot the app if asked.
6. Share the app URL only with people who know the password.

Verify: opening the URL shows a password box and no dashboard data.
A wrong password shows "Wrong password." The correct password opens
all four pages.

Security note: this is one shared password, not per-user accounts.
Anyone with the password can view the dashboard. The app stays
read-only, so a viewer cannot change data, files, or models.
