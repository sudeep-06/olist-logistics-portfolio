"""Shared data loading and order-level table construction.

All downstream modules import ``build_order_level`` so that joins, aggregation
and derived columns are defined once and cannot diverge between notebooks,
models and the dashboard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "translation": "product_category_name_translation.csv",
}

DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

ZIP_COLUMNS = [
    "customer_zip_code_prefix",
    "seller_zip_code_prefix",
    "geolocation_zip_code_prefix",
]


def load_raw(tables: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Load raw CSVs. ZIP prefixes stay strings so leading zeros survive."""
    missing = [f for f in FILES.values() if not (RAW / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing files in data/raw/: "
            + ", ".join(missing)
            + ". Run `python src/download_data.py` or download the Kaggle ZIP."
        )
    names = tables or list(FILES)
    frames = {}
    for name in names:
        frame = pd.read_csv(RAW / FILES[name], dtype={c: "string" for c in ZIP_COLUMNS},
                            low_memory=False)
        if name == "orders":
            for col in DATE_COLUMNS:
                frame[col] = pd.to_datetime(frame[col], errors="coerce")
        frames[name] = frame
    return frames


def _zip_coordinates(geo: pd.DataFrame) -> pd.DataFrame:
    """One representative coordinate per ZIP prefix (median is robust to noise)."""
    return (
        geo.groupby("geolocation_zip_code_prefix", observed=True)
        .agg(
            lat=("geolocation_lat", "median"),
            lng=("geolocation_lng", "median"),
            geo_state=("geolocation_state", lambda s: s.mode().iat[0]),
        )
        .reset_index()
        .rename(columns={"geolocation_zip_code_prefix": "zip"})
    )


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres between two coordinate arrays."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def build_order_level(include_geo: bool = True) -> pd.DataFrame:
    """Build one row per order with items, payments, reviews and geography.

    Multi-row tables are aggregated before the join, so row counts never grow.
    No missing value is imputed here; downstream code decides how to treat NaN.
    """
    raw = load_raw()
    orders = raw["orders"]
    items = raw["items"]
    customers = raw["customers"]
    sellers = raw["sellers"]
    products = raw["products"]

    items = items.merge(
        products[
            ["product_id", "product_category_name", "product_weight_g",
             "product_length_cm", "product_height_cm", "product_width_cm"]
        ],
        on="product_id", how="left", validate="many_to_one",
    )
    items = items.merge(
        sellers[["seller_id", "seller_state", "seller_city"]],
        on="seller_id", how="left", validate="many_to_one",
    )

    items = items.assign(
        item_volume_cm3=items.product_length_cm * items.product_height_cm * items.product_width_cm
    )
    items_order = (
        items.groupby("order_id", observed=True)
        .agg(
            item_count=("order_item_id", "size"),
            product_count=("product_id", "nunique"),
            seller_count=("seller_id", "nunique"),
            item_value=("price", "sum"),
            freight_value=("freight_value", "sum"),
            total_weight_g=("product_weight_g", "sum"),
            max_weight_g=("product_weight_g", "max"),
            total_volume_cm3=("item_volume_cm3", "sum"),
        )
        .reset_index()
    )

    primary_seller = (
        items.sort_values(["order_id", "order_item_id"])
        .drop_duplicates("order_id")
        [["order_id", "seller_id", "seller_state", "seller_city"]]
        .rename(columns={"seller_id": "primary_seller_id"})
    )
    top_category = (
        items.dropna(subset=["product_category_name"])
        .groupby("order_id", observed=True)["product_category_name"]
        .agg(lambda s: s.mode().iat[0])
        .rename("main_category")
        .reset_index()
    )

    payments_order = (
        raw["payments"]
        .groupby("order_id", observed=True)
        .agg(
            payment_total=("payment_value", "sum"),
            payment_installments=("payment_installments", "max"),
            payment_types=("payment_type", "nunique"),
        )
        .reset_index()
    )
    reviews_order = (
        raw["reviews"]
        .groupby("order_id", observed=True)
        .agg(review_score=("review_score", "mean"), review_count=("review_id", "nunique"))
        .reset_index()
    )

    df = (
        orders.merge(
            customers[
                ["customer_id", "customer_unique_id", "customer_zip_code_prefix",
                 "customer_city", "customer_state"]
            ],
            on="customer_id", how="left", validate="one_to_one",
        )
        .merge(items_order, on="order_id", how="left", validate="one_to_one")
        .merge(primary_seller, on="order_id", how="left", validate="one_to_one")
        .merge(top_category, on="order_id", how="left", validate="one_to_one")
        .merge(payments_order, on="order_id", how="left", validate="one_to_one")
        .merge(reviews_order, on="order_id", how="left", validate="one_to_one")
    )
    assert len(df) == len(orders), "order-level join changed the row count"

    if include_geo:
        coords = _zip_coordinates(raw["geolocation"]).rename(
            columns={"lat": "customer_lat", "lng": "customer_lng"}
        )
        df = df.merge(
            coords[["zip", "customer_lat", "customer_lng"]],
            left_on="customer_zip_code_prefix", right_on="zip", how="left",
        ).drop(columns=["zip"])

        seller_coords = _zip_coordinates(raw["geolocation"]).rename(
            columns={"lat": "seller_lat", "lng": "seller_lng"}
        )
        sellers_zip = raw["sellers"][["seller_id", "seller_zip_code_prefix"]]
        sellers_zip = sellers_zip.merge(
            seller_coords, left_on="seller_zip_code_prefix", right_on="zip", how="left"
        ).drop(columns=["zip"])
        df = df.merge(
            sellers_zip[["seller_id", "seller_lat", "seller_lng"]],
            left_on="primary_seller_id", right_on="seller_id", how="left",
        ).drop(columns=["seller_id"])

        df["distance_km"] = haversine_km(
            df.customer_lat, df.customer_lng, df.seller_lat, df.seller_lng
        )

    purchase = df["order_purchase_timestamp"]
    delivered = df["order_delivered_customer_date"]
    estimated = df["order_estimated_delivery_date"]
    carrier = df["order_delivered_carrier_date"]

    df["delivery_days"] = (delivered - purchase).dt.total_seconds() / 86400
    df["estimated_days"] = (estimated - purchase).dt.total_seconds() / 86400
    df["delay_days"] = (delivered - estimated).dt.total_seconds() / 86400
    df["handover_days"] = (carrier - purchase).dt.total_seconds() / 86400
    df["transit_days"] = (delivered - carrier).dt.total_seconds() / 86400
    df["is_late"] = np.where(df["delay_days"].notna(), (df["delay_days"] > 0).astype(float),
                             np.nan)
    df["order_value"] = df["item_value"] + df["freight_value"]
    df["freight_ratio"] = df["freight_value"] / df["item_value"].replace(0, np.nan)
    df["purchase_month"] = purchase.dt.to_period("M").astype(str)
    df["purchase_year"] = purchase.dt.year
    df["purchase_dayofweek"] = purchase.dt.dayofweek
    df["purchase_hour"] = purchase.dt.hour
    df["approval_hours"] = (
        df["order_approved_at"] - purchase
    ).dt.total_seconds() / 3600
    df["same_state"] = df["customer_state"] == df["seller_state"]
    return df


def save_processed(df: pd.DataFrame, name: str = "order_level.parquet") -> Path:
    """Persist the order-level table for the dashboard and models."""
    PROCESSED.mkdir(exist_ok=True)
    path = PROCESSED / name
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    order_level = build_order_level()
    path = save_processed(order_level)
    print(f"Order-level table: {len(order_level):,} rows x {order_level.shape[1]} columns")
    print(f"Saved to {path}")
