# Olist Data Quality Report

Generated from the raw CSVs in `data/raw/`. Raw files are not modified.

## 1. File inventory

| File | Rows | Columns | Size (MB) |
|---|---:|---:|---:|
| olist_orders_dataset.csv | 99,441 | 8 | 16.84 |
| olist_order_items_dataset.csv | 112,650 | 7 | 14.31 |
| olist_order_payments_dataset.csv | 103,886 | 5 | 5.39 |
| olist_order_reviews_dataset.csv | 99,224 | 7 | 13.78 |
| olist_customers_dataset.csv | 99,441 | 5 | 8.17 |
| olist_sellers_dataset.csv | 3,095 | 4 | 0.16 |
| olist_products_dataset.csv | 32,951 | 9 | 2.27 |
| olist_geolocation_dataset.csv | 1,000,163 | 5 | 58.44 |
| product_category_name_translation.csv | 71 | 2 | 0.0 |

## 2. Missing values

Columns with at least one missing value: **13** of **52** across all tables.

| File | Column | Missing rows | Missing % |
|---|---|---:|---:|
| olist_order_reviews_dataset.csv | review_comment_title | 87,656 | 88.342% |
| olist_order_reviews_dataset.csv | review_comment_message | 58,247 | 58.703% |
| olist_orders_dataset.csv | order_delivered_customer_date | 2,965 | 2.982% |
| olist_orders_dataset.csv | order_delivered_carrier_date | 1,783 | 1.793% |
| olist_products_dataset.csv | product_category_name | 610 | 1.851% |
| olist_products_dataset.csv | product_name_lenght | 610 | 1.851% |
| olist_products_dataset.csv | product_description_lenght | 610 | 1.851% |
| olist_products_dataset.csv | product_photos_qty | 610 | 1.851% |
| olist_orders_dataset.csv | order_approved_at | 160 | 0.161% |
| olist_products_dataset.csv | product_weight_g | 2 | 0.006% |

Most missing values are structural. Delivery timestamps are empty for orders that were never delivered (canceled, unavailable, in transit at the snapshot date). Review comments are optional. Product category and size fields are missing for a small number of catalog entries.

## 3. Duplicates

| File | Exact duplicate rows | Duplicate key rows |
|---|---:|---:|
| olist_orders_dataset.csv | 0 | 0 |
| olist_order_items_dataset.csv | 0 | 0 |
| olist_order_payments_dataset.csv | 0 | 0 |
| olist_order_reviews_dataset.csv | 0 | 814 |
| olist_customers_dataset.csv | 0 | 0 |
| olist_sellers_dataset.csv | 0 | 0 |
| olist_products_dataset.csv | 0 | 0 |
| olist_geolocation_dataset.csv | 261,831 | 0 |
| product_category_name_translation.csv | 0 | 0 |

Exact duplicate rows exist only in `olist_geolocation_dataset.csv`. They are repeated coordinate observations for the same ZIP prefix, including rows with the same lat/lng. The order grain is unchanged because the table is aggregated before any join.

The geolocation table has 1,000,163 rows for 19,015 ZIP prefixes. It must be aggregated to one coordinate per ZIP prefix before any join, otherwise joins multiply order rows.

## 4. Key and relationship checks

| Check | Result | Detail |
|---|---|---|
| orders.order_id unique | PASS | 99,441 unique / 99,441 rows |
| customers.customer_id unique | PASS | 99,441 unique / 99,441 rows |
| products.product_id unique | PASS | 32,951 unique / 32,951 rows |
| sellers.seller_id unique | PASS | 3,095 unique / 3,095 rows |
| reviews.review_id unique | FAIL | 98,410 unique / 99,224 rows |
| orders -> customers | PASS | Unmatched customer refs: 0 |
| items -> orders | PASS | Unmatched order refs: 0 |
| items -> products | PASS | Unmatched product refs: 0 |
| items -> sellers | PASS | Unmatched seller refs: 0 |
| payments -> orders | PASS | Unmatched order refs: 0 |
| reviews -> orders | PASS | Unmatched order refs: 0 |
| named product categories have a translation | FAIL | Named products without translation: 13; products with no category name: 610 |
| repeat buyers exist (expected, not an error) | PASS | 96,096 unique buyers across 99,441 order-level customer records |
| every order with items has a customer | PASS | Orders referenced by items resolve to a customer row |

Failing checks: reviews.review_id unique, named product categories have a translation.

Both failures are source-data quirks, not broken joins:

- **review_id is not unique.** 814 review rows reuse an existing review_id, and 789 of those duplicates point at a *different* order. 547 orders also carry more than one review row. Reviews are therefore aggregated by `order_id` (mean score, count) and never used as a join key on their own.
- **13 product category names have no translation.** 610 products have no category name at all. Both groups are kept as-is and treated as "unknown" downstream; no category is invented.

## 5. Join cardinality (row multiplication risk)

| Join | Left rows | Matched keys | Max rows per key | Keys with multiple rows |
|---|---:|---:|---:|---:|
| orders <- items (by order_id) | 99,441 | 98,666 | 21 | 9,803 |
| orders <- payments (by order_id) | 99,441 | 99,440 | 29 | 2,961 |
| orders <- reviews (by order_id) | 99,441 | 98,673 | 3 | 547 |
| items <- geolocation (by seller ZIP) | 112,650 | 71,845 | 965 | 71,697 |
| customers <- geolocation (by ZIP) | 99,441 | 75,176 | 1146 | 74,993 |

Joins to `order_items`, `order_payments`, `order_reviews` and `geolocation` are one-to-many. Aggregate them to order or ZIP level before joining to `orders`, or order counts and revenue will inflate.

## 6. Timestamp sanity

| Check | Rows | Note |
|---|---:|---|
| order_purchase_timestamp parseable | 0 | Rows that are null or cannot be parsed as a date |
| order_approved_at parseable | 160 | Rows that are null or cannot be parsed as a date |
| order_delivered_carrier_date parseable | 1,783 | Rows that are null or cannot be parsed as a date |
| order_delivered_customer_date parseable | 2,965 | Rows that are null or cannot be parsed as a date |
| order_estimated_delivery_date parseable | 0 | Rows that are null or cannot be parsed as a date |
| delivered before purchase | 0 | Impossible: delivery timestamp earlier than purchase |
| carrier handover before purchase | 166 | Impossible: carrier handover earlier than purchase |
| approved before purchase | 0 | Impossible: approval earlier than purchase |
| delivered after estimated date | 7,827 | Late deliveries among rows with both timestamps |
| delivery duration above 180 days | 14 | Extreme tail, possibly data error |
| orders purchased before 2016 | 0 | Outside the documented dataset period |

Notes on these numbers: `166` orders show a carrier handover timestamp earlier than the purchase timestamp, which is impossible and is treated as a recording error. `14` deliveries took more than 180 days and sit in the extreme tail. The late count above (7,827) includes every order with both dates; the EDA late rate counts only orders whose status is `delivered` with complete timestamps, so the two figures can differ by a few rows.


## 7. Data limitations that affect the modelling plan

- No courier or carrier identity per order. Only handover timestamps (`order_delivered_carrier_date`) and delivery dates exist. A real courier-versus-courier comparison cannot be trained on this dataset.
- No vehicle, route, hub or fleet data. Route optimisation can only use ZIP-level coordinates.
- No live status feed. All features are derived from the historical snapshot.
- The dataset ends in 2018. Any seasonal pattern is historical.
