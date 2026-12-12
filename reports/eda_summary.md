# Olist EDA Summary

Source table: `data/processed/order_level.parquet` (99,441 orders, 25 purchase months).
Date range: 2016-09-04 to 2018-10-17.

## Order status

| Status | Orders | Share |
|---|---:|---:|
| delivered | 96,478 | 97.02% |
| shipped | 1,107 | 1.11% |
| canceled | 625 | 0.63% |
| unavailable | 609 | 0.61% |
| invoiced | 314 | 0.32% |
| processing | 301 | 0.30% |
| created | 5 | 0.01% |
| approved | 2 | 0.00% |

Delivered: **97.02%**. Delivered orders with usable timestamps: **96,470**.

## Delivery performance

- Mean delivery: **12.56 days**, median **10.22 days**, p90 23.1 days.
- Late versus estimate: **7,826 orders (8.11%)**.
- When late, the median delay is **5.81 days**.
- Median early margin on delivered orders: **11.95 days**.

## Freight

- Mean freight: **22.87 BRL**, median 17.18 BRL, p95 55.23 BRL.
- Total freight in dataset: 2,256,599 BRL.
- Median freight-to-item-value ratio: **22.44%**.
- Free-shipping orders: 0.34%.
- Spearman correlation, weight vs freight: **0.492**.
- Median maximum item weight: 700.0 g (missing 0.8%).

## Geography

- Sao Paulo accounts for **41.98%** of orders.
- Same-state seller-customer pairs: 35.68% of orders.
- Average delivery same state: 7.95 days vs 15.15 days cross-state.
- Late rate same state: 6.06% vs 9.27% cross-state.
- Spearman correlation, distance vs delivery days: **0.454**.
- States with the highest late rate (>=200 orders): AL 23.93%, MA 19.67%, PI 15.97%, CE 15.32%, SE 15.22%.

## Delivery and reviews

- Mean review score: late 2.57 vs on-time 4.29.
- 1-star share: **46.12% when late** vs 6.55% on time.
- Spearman correlation, delay vs review score: **-0.176**.

## Seller performance spread

- Sellers with >=100 delivered orders: 207.
- Late rate across those sellers: median 6.88%, p10 2.69%, p90 12.88%. This spread is the basis for the seller recommendation score.

## Monthly volume

- Peak month: 2017-11 with 7,544 orders.

## Figures

Static (PNG) and interactive (HTML) figures are in `reports/figures/`.
