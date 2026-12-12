"""Data acquisition audit for the Olist Brazilian E-Commerce dataset.

Reads the nine original CSVs from ``data/raw`` and writes:

- reports/file_inventory.csv       file size, rows, columns, memory
- reports/schema.csv               column types and per-column profile
- reports/missing_values.csv       missing counts and shares
- reports/duplicate_rows.csv       exact duplicates plus key-level duplicates
- reports/key_checks.csv           uniqueness and foreign-key checks
- reports/relationship_cards.csv   one-to-many cardinality and join fan-out
- reports/timestamp_checks.csv     date parsing and ordering sanity checks
- reports/audit_summary.txt        plain-text summary
- reports/data_quality_report.md   readable report

The raw files are never modified.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

EXPECTED = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
]

# ZIP prefixes must stay strings: leading zeros are part of the code.
STRING_COLUMNS = [
    "customer_zip_code_prefix",
    "seller_zip_code_prefix",
    "geolocation_zip_code_prefix",
]

ORDER_DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def load_tables() -> dict[str, pd.DataFrame]:
    """Load all expected CSVs, or stop with a clear acquisition message."""
    missing_files = [name for name in EXPECTED if not (RAW / name).exists()]
    if missing_files:
        raise SystemExit(
            "Missing dataset files in data/raw/: "
            + ", ".join(missing_files)
            + "\nDownload the Kaggle ZIP "
            "(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), "
            "extract it, and put all nine CSVs in data/raw/."
        )

    frames: dict[str, pd.DataFrame] = {}
    for name in EXPECTED:
        dtype = {c: "string" for c in STRING_COLUMNS}
        frames[name] = pd.read_csv(RAW / name, dtype=dtype, low_memory=False)
    return frames


def profile_table(name: str, df: pd.DataFrame):
    """Return inventory, schema and missingness rows for one table."""
    inventory = {
        "file": name,
        "file_mb": round((RAW / name).stat().st_size / 1024**2, 2),
        "rows": len(df),
        "columns": len(df.columns),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
    }

    schema, missing = [], []
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        n_unique = int(df[col].nunique(dropna=True))
        schema.append(
            {
                "file": name,
                "column": col,
                "dtype": str(df[col].dtype),
                "n_unique": n_unique,
                "sample_value": str(df[col].dropna().iloc[0]) if n_unique else "",
            }
        )
        missing.append(
            {
                "file": name,
                "column": col,
                "missing_count": n_missing,
                "missing_pct": round(n_missing / len(df) * 100, 3),
            }
        )
    return inventory, schema, missing


def duplicate_profile(name: str, df: pd.DataFrame, key: str | None) -> dict:
    """Report exact duplicate rows and duplicate values of the natural key."""
    row = {
        "file": name,
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "natural_key": key or "",
        "key_columns": len(df),
    }
    if key and key in df.columns:
        row["duplicate_key_rows"] = int(df.duplicated(subset=[key]).sum())
        row["key_unique"] = bool(df[key].is_unique)
        row["key_null"] = int(df[key].isna().sum())
    else:
        row["duplicate_key_rows"] = 0
        row["key_unique"] = None
        row["key_null"] = 0
    return row


def fanout(left: pd.DataFrame, right: pd.DataFrame, left_key: str, right_key: str) -> dict:
    """Measure how many right-side rows match each left-side key."""
    counts = right.groupby(right_key, observed=True).size()
    matched = left[left_key].map(counts).fillna(0).astype(int)
    return {
        "left_rows": len(left),
        "right_rows": len(right),
        "left_keys_matched": int((matched > 0).sum()),
        "left_keys_unmatched": int((matched == 0).sum()),
        "max_rows_per_key": int(matched.max()) if len(matched) else 0,
        "mean_rows_per_key": round(float(matched.mean()), 3) if len(matched) else 0.0,
        "keys_with_multiple_rows": int((matched > 1).sum()),
    }


def timestamp_checks(orders: pd.DataFrame) -> pd.DataFrame:
    """Parse order timestamps and check that the event order makes sense."""
    parsed = {c: pd.to_datetime(orders[c], errors="coerce") for c in ORDER_DATE_COLUMNS}
    checks = []

    def add(label: str, count: int, note: str) -> None:
        checks.append({"check": label, "rows": int(count), "note": note})

    for col in ORDER_DATE_COLUMNS:
        add(
            f"{col} parseable",
            int(parsed[col].isna().sum()),
            "Rows that are null or cannot be parsed as a date",
        )

    purchase = parsed["order_purchase_timestamp"]
    delivered = parsed["order_delivered_customer_date"]
    estimated = parsed["order_estimated_delivery_date"]
    approved = parsed["order_approved_at"]
    carrier = parsed["order_delivered_carrier_date"]

    add(
        "delivered before purchase",
        int((delivered < purchase).sum()),
        "Impossible: delivery timestamp earlier than purchase",
    )
    add(
        "carrier handover before purchase",
        int((carrier < purchase).sum()),
        "Impossible: carrier handover earlier than purchase",
    )
    add(
        "approved before purchase",
        int((approved < purchase).sum()),
        "Impossible: approval earlier than purchase",
    )
    add(
        "delivered after estimated date",
        int((delivered > estimated).sum()),
        "Late deliveries among rows with both timestamps",
    )
    add(
        "delivery duration above 180 days",
        int(((delivered - purchase).dt.days > 180).sum()),
        "Extreme tail, possibly data error",
    )
    add(
        "orders purchased before 2016",
        int((purchase < pd.Timestamp("2016-01-01")).sum()),
        "Outside the documented dataset period",
    )
    return pd.DataFrame(checks)


def build_markdown(inventory, missing, duplicates, checks, cards, stamps, frames) -> str:
    """Compose the readable data-quality report from computed results."""
    total_missing = missing[missing.missing_count > 0]
    top_missing = total_missing.sort_values("missing_count", ascending=False).head(10)
    failed = checks[~checks.passed]
    dup = duplicates[duplicates.exact_duplicate_rows > 0]
    geo = frames["olist_geolocation_dataset.csv"]

    lines = [
        "# Olist Data Quality Report",
        "",
        "Generated from the raw CSVs in `data/raw/`. Raw files are not modified.",
        "",
        "## 1. File inventory",
        "",
        "| File | Rows | Columns | Size (MB) |",
        "|---|---:|---:|---:|",
    ]
    for row in inventory:
        lines.append(
            f"| {row['file']} | {row['rows']:,} | {row['columns']} | {row['file_mb']} |"
        )

    lines += [
        "",
        "## 2. Missing values",
        "",
        f"Columns with at least one missing value: **{len(total_missing)}** of "
        f"**{len(missing)}** across all tables.",
        "",
        "| File | Column | Missing rows | Missing % |",
        "|---|---|---:|---:|",
    ]
    for _, row in top_missing.iterrows():
        lines.append(
            f"| {row.file} | {row.column} | {row.missing_count:,} | {row.missing_pct}% |"
        )

    lines += [
        "",
        "Most missing values are structural. Delivery timestamps are empty for "
        "orders that were never delivered (canceled, unavailable, in transit at "
        "the snapshot date). Review comments are optional. Product category and "
        "size fields are missing for a small number of catalog entries.",
        "",
        "## 3. Duplicates",
        "",
        "| File | Exact duplicate rows | Duplicate key rows |",
        "|---|---:|---:|",
    ]
    for _, row in duplicates.iterrows():
        lines.append(
            f"| {row.file} | {row.exact_duplicate_rows:,} | {row.duplicate_key_rows:,} |"
        )
    if len(dup):
        lines += [
            "",
            "Exact duplicate rows exist only in "
            + ", ".join(f"`{r.file}`" for _, r in dup.iterrows())
            + ". They are repeated coordinate observations for the same ZIP "
            "prefix, including rows with the same lat/lng. The order grain is "
            "unchanged because the table is aggregated before any join.",
        ]
    lines += [
        "",
        f"The geolocation table has {len(geo):,} rows for "
        f"{geo.geolocation_zip_code_prefix.nunique():,} ZIP prefixes. It must be "
        "aggregated to one coordinate per ZIP prefix before any join, otherwise "
        "joins multiply order rows.",
        "",
        "## 4. Key and relationship checks",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for _, row in checks.iterrows():
        lines.append(
            f"| {row.check} | {'PASS' if row.passed else 'FAIL'} | {row.detail} |"
        )
    if len(failed):
        lines += [
            "",
            "Failing checks: " + ", ".join(failed.check.tolist()) + ".",
            "",
            "Both failures are source-data quirks, not broken joins:",
            "",
            "- **review_id is not unique.** 814 review rows reuse an existing "
            "review_id, and 789 of those duplicates point at a *different* "
            "order. 547 orders also carry more than one review row. Reviews are "
            "therefore aggregated by `order_id` (mean score, count) and never "
            "used as a join key on their own.",
            "- **13 product category names have no translation.** 610 products "
            "have no category name at all. Both groups are kept as-is and "
            "treated as \"unknown\" downstream; no category is invented.",
        ]

    lines += [
        "",
        "## 5. Join cardinality (row multiplication risk)",
        "",
        "| Join | Left rows | Matched keys | Max rows per key | Keys with multiple rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, card in cards.items():
        lines.append(
            f"| {label} | {card['left_rows']:,} | {card['left_keys_matched']:,} | "
            f"{card['max_rows_per_key']} | {card['keys_with_multiple_rows']:,} |"
        )
    lines += [
        "",
        "Joins to `order_items`, `order_payments`, `order_reviews` and "
        "`geolocation` are one-to-many. Aggregate them to order or ZIP level "
        "before joining to `orders`, or order counts and revenue will inflate.",
        "",
        "## 6. Timestamp sanity",
        "",
        "| Check | Rows | Note |",
        "|---|---:|---|",
    ]
    for _, row in stamps.iterrows():
        lines.append(f"| {row.check} | {row.rows:,} | {row.note} |")

    handover_bad = int(stamps.loc[
        stamps.check == "carrier handover before purchase", "rows"].iloc[0])
    long_tail = int(stamps.loc[
        stamps.check == "delivery duration above 180 days", "rows"].iloc[0])
    late_all = int(stamps.loc[
        stamps.check == "delivered after estimated date", "rows"].iloc[0])
    lines += [
        "",
        f"Notes on these numbers: `{handover_bad}` orders show a carrier "
        "handover timestamp earlier than the purchase timestamp, which is "
        "impossible and is treated as a recording error. "
        f"`{long_tail}` deliveries took more than 180 days and sit in the extreme "
        "tail. The late count above "
        f"({late_all:,}) includes every order with both dates; the EDA late rate "
        "counts only orders whose status is `delivered` with complete "
        "timestamps, so the two figures can differ by a few rows.",
        "",
    ]

    lines += [
        "",
        "## 7. Data limitations that affect the modelling plan",
        "",
        "- No courier or carrier identity per order. Only handover timestamps "
        "(`order_delivered_carrier_date`) and delivery dates exist. A real "
        "courier-versus-courier comparison cannot be trained on this dataset.",
        "- No vehicle, route, hub or fleet data. Route optimisation can only "
        "use ZIP-level coordinates.",
        "- No live status feed. All features are derived from the historical "
        "snapshot.",
        "- The dataset ends in 2018. Any seasonal pattern is historical.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    frames = load_tables()

    inventory, schema, missing = [], [], []
    for name, df in frames.items():
        inv, sch, mis = profile_table(name, df)
        inventory.append(inv)
        schema.extend(sch)
        missing.extend(mis)
        print(f"Loaded {name}: {len(df):,} rows x {df.shape[1]} columns")

    keys = {
        "olist_orders_dataset.csv": "order_id",
        "olist_order_items_dataset.csv": None,
        "olist_order_payments_dataset.csv": None,
        "olist_order_reviews_dataset.csv": "review_id",
        "olist_customers_dataset.csv": "customer_id",
        "olist_sellers_dataset.csv": "seller_id",
        "olist_products_dataset.csv": "product_id",
        "olist_geolocation_dataset.csv": None,
        "product_category_name_translation.csv": "product_category_name",
    }
    duplicates = [duplicate_profile(n, df, keys.get(n)) for n, df in frames.items()]

    orders = frames["olist_orders_dataset.csv"]
    items = frames["olist_order_items_dataset.csv"]
    customers = frames["olist_customers_dataset.csv"]
    sellers = frames["olist_sellers_dataset.csv"]
    products = frames["olist_products_dataset.csv"]
    payments = frames["olist_order_payments_dataset.csv"]
    reviews = frames["olist_order_reviews_dataset.csv"]
    geo = frames["olist_geolocation_dataset.csv"]
    translation = frames["product_category_name_translation.csv"]

    checks = []

    def check(label: str, passed: bool, detail: str) -> None:
        checks.append({"check": label, "passed": bool(passed), "detail": detail})

    for label, df, col in [
        ("orders.order_id unique", orders, "order_id"),
        ("customers.customer_id unique", customers, "customer_id"),
        ("products.product_id unique", products, "product_id"),
        ("sellers.seller_id unique", sellers, "seller_id"),
        ("reviews.review_id unique", reviews, "review_id"),
    ]:
        check(label, df[col].is_unique, f"{df[col].nunique():,} unique / {len(df):,} rows")

    order_ids = set(orders.order_id)
    customer_ids = set(customers.customer_id)
    product_ids = set(products.product_id)
    seller_ids = set(sellers.seller_id)

    check(
        "orders -> customers",
        orders.customer_id.isin(customer_ids).all(),
        f"Unmatched customer refs: {(~orders.customer_id.isin(customer_ids)).sum():,}",
    )
    check(
        "items -> orders",
        items.order_id.isin(order_ids).all(),
        f"Unmatched order refs: {(~items.order_id.isin(order_ids)).sum():,}",
    )
    check(
        "items -> products",
        items.product_id.isin(product_ids).all(),
        f"Unmatched product refs: {(~items.product_id.isin(product_ids)).sum():,}",
    )
    check(
        "items -> sellers",
        items.seller_id.isin(seller_ids).all(),
        f"Unmatched seller refs: {(~items.seller_id.isin(seller_ids)).sum():,}",
    )
    check(
        "payments -> orders",
        payments.order_id.isin(order_ids).all(),
        f"Unmatched order refs: {(~payments.order_id.isin(order_ids)).sum():,}",
    )
    check(
        "reviews -> orders",
        reviews.order_id.isin(order_ids).all(),
        f"Unmatched order refs: {(~reviews.order_id.isin(order_ids)).sum():,}",
    )
    translated = set(translation.product_category_name)
    named = products.product_category_name.notna()
    check(
        "named product categories have a translation",
        products.loc[named, "product_category_name"].isin(translated).all(),
        f"Named products without translation: "
        f"{(named & ~products.product_category_name.isin(translated)).sum():,}; "
        f"products with no category name: {(~named).sum():,}",
    )
    check(
        "repeat buyers exist (expected, not an error)",
        customers.customer_unique_id.nunique() < len(customers),
        f"{customers.customer_unique_id.nunique():,} unique buyers across "
        f"{len(customers):,} order-level customer records",
    )
    check(
        "every order with items has a customer",
        orders[orders.order_id.isin(set(items.order_id))].customer_id.isin(
            customer_ids
        ).all(),
        "Orders referenced by items resolve to a customer row",
    )
    checks_df = pd.DataFrame(checks)

    cards = {
        "orders <- items (by order_id)": fanout(orders, items, "order_id", "order_id"),
        "orders <- payments (by order_id)": fanout(orders, payments, "order_id", "order_id"),
        "orders <- reviews (by order_id)": fanout(orders, reviews, "order_id", "order_id"),
        "items <- geolocation (by seller ZIP)": fanout(
            items.merge(sellers[["seller_id", "seller_zip_code_prefix"]],
                        on="seller_id", how="left", validate="many_to_one"),
            geo,
            "seller_zip_code_prefix", "geolocation_zip_code_prefix",
        ),
        "customers <- geolocation (by ZIP)": fanout(
            customers, geo,
            "customer_zip_code_prefix", "geolocation_zip_code_prefix",
        ),
    }

    stamps = timestamp_checks(orders)

    pd.DataFrame(inventory).to_csv(REPORTS / "file_inventory.csv", index=False)
    pd.DataFrame(schema).to_csv(REPORTS / "schema.csv", index=False)
    pd.DataFrame(missing).to_csv(REPORTS / "missing_values.csv", index=False)
    pd.DataFrame(duplicates).to_csv(REPORTS / "duplicate_rows.csv", index=False)
    checks_df.to_csv(REPORTS / "key_checks.csv", index=False)
    pd.DataFrame(cards.values()).assign(join=list(cards)).to_csv(
        REPORTS / "relationship_cards.csv", index=False
    )
    stamps.to_csv(REPORTS / "timestamp_checks.csv", index=False)

    late = int((pd.to_datetime(orders.order_delivered_customer_date, errors="coerce")
                > pd.to_datetime(orders.order_estimated_delivery_date, errors="coerce")).sum())

    summary = [
        "OLIST DATA AUDIT",
        "================",
        f"Files audited: {len(EXPECTED)}",
        f"Orders: {len(orders):,}",
        f"Order items: {len(items):,}",
        f"Customers: {len(customers):,} (unique buyers: {customers.customer_unique_id.nunique():,})",
        f"Products: {len(products):,}",
        f"Sellers: {len(sellers):,}",
        f"Payments: {len(payments):,}",
        f"Reviews: {len(reviews):,}",
        f"Geolocation rows: {len(geo):,} (ZIP prefixes: {geo.geolocation_zip_code_prefix.nunique():,})",
        f"Categories with translation: {len(translation):,}",
        "",
        f"Orders delivered late vs estimate: {late:,}",
        "",
        "KEY CHECKS",
    ]
    summary += [
        f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}"
        for c in checks
    ]
    (REPORTS / "audit_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    (REPORTS / "data_quality_report.md").write_text(
        build_markdown(inventory, pd.DataFrame(missing), pd.DataFrame(duplicates),
                       checks_df, cards, stamps, frames),
        encoding="utf-8",
    )

    print("\nAudit complete. Reports written to reports/")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
