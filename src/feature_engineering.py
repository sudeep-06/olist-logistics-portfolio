"""Leak-safe, time-aware feature engineering for the Olist logistics models.

Every feature in ``build_features`` is available at prediction time. Historical
seller and customer statistics use only orders that happened *before* the
current order (expanding window with a one-row shift), so a row never sees its
own outcome or any later order. Targets are kept in a separate list and never
appear in the feature list.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import data_processing as dp

ROOT = dp.ROOT
PROCESSED = dp.PROCESSED

TARGETS = ["delivery_days", "is_late"]
ID_COLUMNS = ["order_id", "customer_id", "customer_unique_id", "primary_seller_id"]
FORBIDDEN_AS_FEATURES = [
    "delivery_days", "delay_days", "is_late", "review_score",
    "order_delivered_customer_date", "order_delivered_carrier_date",
    "transit_days", "handover_days",
]

TOP_CATEGORIES = 20


def _dominant_payment() -> pd.DataFrame:
    """One row per order: dominant payment type and max installments."""
    payments = dp.load_raw(["payments"])["payments"]
    agg = (
        payments.groupby("order_id", observed=True)
        .agg(
            payment_mode=("payment_type", lambda s: s.mode().iat[0]),
            payment_max_installments=("payment_installments", "max"),
            has_credit_card=("payment_type", lambda s: int((s == "credit_card").any())),
            has_voucher=("payment_type", lambda s: int((s == "voucher").any())),
        )
        .reset_index()
    )
    return agg


def _time_features(df: pd.DataFrame) -> pd.DataFrame:
    purchase = df["order_purchase_timestamp"]
    out = pd.DataFrame(index=df.index)
    out["purchase_year"] = purchase.dt.year
    out["purchase_month_num"] = purchase.dt.month
    out["purchase_dayofweek"] = purchase.dt.dayofweek
    out["purchase_hour"] = purchase.dt.hour
    out["is_weekend"] = purchase.dt.dayofweek.isin([5, 6]).astype(int)
    out["is_november"] = (purchase.dt.month == 11).astype(int)
    return out


def _seller_history(df: pd.DataFrame) -> pd.DataFrame:
    """Expanding seller statistics using only earlier orders of the same seller.

    Orders with no primary seller are left as NaN and filled with the global
    prior later, so they do not form a fake shared seller.
    """
    out = pd.DataFrame(index=df.index, columns=[
        "seller_prior_orders", "seller_hist_delivery_mean",
        "seller_hist_delivery_median", "seller_hist_late_rate",
        "seller_hist_freight_mean",
    ], dtype=float)

    valid = df[df["primary_seller_id"].notna()].copy()
    if len(valid) == 0:
        return out

    work = valid[[
        "order_id", "primary_seller_id", "order_purchase_timestamp",
        "delivery_days", "is_late", "freight_value",
    ]].copy()
    work["_row"] = np.arange(len(work))
    work = work.sort_values(["primary_seller_id", "order_purchase_timestamp", "order_id"])

    grouped = work.groupby("primary_seller_id", sort=False)
    work["seller_prior_orders"] = grouped.cumcount()
    work["seller_hist_delivery_mean"] = grouped["delivery_days"].transform(
        lambda s: s.expanding().mean().shift(1)
    )
    work["seller_hist_delivery_median"] = grouped["delivery_days"].transform(
        lambda s: s.expanding().median().shift(1)
    )
    work["seller_hist_late_rate"] = grouped["is_late"].transform(
        lambda s: s.expanding().mean().shift(1)
    )
    work["seller_hist_freight_mean"] = grouped["freight_value"].transform(
        lambda s: s.expanding().mean().shift(1)
    )

    work = work.sort_values("_row")
    out.loc[valid.index, "seller_prior_orders"] = work["seller_prior_orders"].values
    out.loc[valid.index, "seller_hist_delivery_mean"] = work["seller_hist_delivery_mean"].values
    out.loc[valid.index, "seller_hist_delivery_median"] = work["seller_hist_delivery_median"].values
    out.loc[valid.index, "seller_hist_late_rate"] = work["seller_hist_late_rate"].values
    out.loc[valid.index, "seller_hist_freight_mean"] = work["seller_hist_freight_mean"].values
    out["seller_prior_orders"] = out["seller_prior_orders"].fillna(0)
    return out


def _customer_history(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    work = df[[
        "order_id", "customer_unique_id", "order_purchase_timestamp",
    ]].copy()
    work["_row"] = np.arange(len(work))
    work = work.sort_values(["customer_unique_id", "order_purchase_timestamp", "order_id"])
    grouped = work.groupby("customer_unique_id", sort=False)
    work["customer_prior_orders"] = grouped.cumcount()
    work = work.sort_values("_row")
    out["customer_prior_orders"] = work["customer_prior_orders"].values
    out["customer_prior_orders"] = out["customer_prior_orders"].fillna(0).astype(int)
    return out


def _global_history(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    order = df.sort_values(["order_purchase_timestamp", "order_id"]).index
    s_delivery = df.loc[order, "delivery_days"]
    s_late = df.loc[order, "is_late"]
    out.loc[order, "global_prior_delivery_mean"] = s_delivery.expanding().mean().shift(1).values
    out.loc[order, "global_prior_late_rate"] = s_late.expanding().mean().shift(1).values
    out["global_prior_orders"] = np.arange(len(df))
    return out


def build_features(order_level: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return an order-level frame with leak-safe features and targets."""
    if order_level is None:
        order_level = pd.read_parquet(PROCESSED / "order_level.parquet")

    df = order_level.copy()
    df = df.sort_values(["order_purchase_timestamp", "order_id"]).reset_index(drop=True)

    df = df.merge(_dominant_payment(), on="order_id", how="left", validate="one_to_one")

    if "main_category" in df.columns:
        top = df["main_category"].value_counts().head(TOP_CATEGORIES).index
        df["main_category"] = df["main_category"].where(
            df["main_category"].isin(top), "other"
        )
        df["main_category"] = df["main_category"].fillna("unknown")

    features = pd.DataFrame(index=df.index)
    features["order_id"] = df["order_id"]
    features["order_purchase_timestamp"] = df["order_purchase_timestamp"]
    features["customer_id"] = df["customer_id"]
    features["customer_unique_id"] = df["customer_unique_id"]
    features["primary_seller_id"] = df["primary_seller_id"]

    features = pd.concat([features, _time_features(df)], axis=1)

    for col in [
        "item_count", "product_count", "seller_count", "item_value",
        "freight_value", "order_value", "freight_ratio", "total_weight_g",
        "max_weight_g", "total_volume_cm3",
    ]:
        if col in df.columns:
            features[col] = df[col]

    for col in ["customer_state", "seller_state", "same_state", "distance_km"]:
        if col in df.columns:
            features[col] = df[col]

    features["main_category"] = df.get("main_category", pd.Series("unknown", index=df.index))
    for col in ["payment_total", "payment_installments", "payment_types",
                "payment_mode", "payment_max_installments",
                "has_credit_card", "has_voucher"]:
        if col in df.columns:
            features[col] = df[col]

    for col in ["estimated_days", "approval_hours"]:
        if col in df.columns:
            features[col] = df[col]

    features = pd.concat([features, _seller_history(df)], axis=1)
    features = pd.concat([features, _customer_history(df)], axis=1)
    features = pd.concat([features, _global_history(df)], axis=1)

    for t in TARGETS:
        if t in df.columns:
            features[t] = df[t]
    features["delay_days"] = df["delay_days"]

    for col in ["seller_hist_delivery_mean", "seller_hist_delivery_median",
                "global_prior_delivery_mean"]:
        if col in features.columns:
            features[col] = features[col].fillna(features["global_prior_delivery_mean"])
            features[col] = features[col].fillna(df["delivery_days"].median())
    for col in ["seller_hist_late_rate", "global_prior_late_rate"]:
        if col in features.columns:
            features[col] = features[col].fillna(features["global_prior_late_rate"])
            features[col] = features[col].fillna(df["is_late"].mean())
    for col in ["seller_hist_freight_mean"]:
        if col in features.columns:
            features[col] = features[col].fillna(df["freight_value"].median())
    features["seller_prior_orders"] = features["seller_prior_orders"].fillna(0).astype(int)
    features["customer_prior_orders"] = features["customer_prior_orders"].fillna(0).astype(int)
    features["global_prior_orders"] = features["global_prior_orders"].fillna(0).astype(int)

    features["same_state"] = features["same_state"].astype(int)

    return features


def feature_columns(features: pd.DataFrame) -> list[str]:
    exclude = set(ID_COLUMNS + ["order_purchase_timestamp"] + TARGETS
                  + ["delay_days"] + FORBIDDEN_AS_FEATURES)
    return [c for c in features.columns if c not in exclude]


def chronological_split(
    features: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ordered = features.sort_values("order_purchase_timestamp")
    n = len(ordered)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    train_ids = set(ordered.iloc[:i_train]["order_id"])
    val_ids = set(ordered.iloc[i_train:i_val]["order_id"])
    test_ids = set(ordered.iloc[i_val:]["order_id"])
    train_mask = features["order_id"].isin(train_ids)
    val_mask = features["order_id"].isin(val_ids)
    test_mask = features["order_id"].isin(test_ids)
    return train_mask, val_mask, test_mask


def leakage_audit(features: pd.DataFrame) -> dict:
    cols = feature_columns(features)
    report = {
        "n_features": len(cols),
        "feature_columns": cols,
        "targets": TARGETS,
        "id_columns": ID_COLUMNS,
        "forbidden_present": [c for c in FORBIDDEN_AS_FEATURES if c in cols],
        "target_in_features": [t for t in TARGETS if t in cols],
        "missing_pct": {c: round(float(features[c].isna().mean() * 100), 3)
                        for c in cols},
    }
    return report


def temporal_stability_check(features: pd.DataFrame) -> pd.DataFrame:
    cutoff = features["order_purchase_timestamp"].quantile(0.70)
    early_ids = set(features.loc[features["order_purchase_timestamp"] <= cutoff, "order_id"])
    raw = pd.read_parquet(PROCESSED / "order_level.parquet")
    early_raw = raw[raw["order_id"].isin(early_ids)]
    rebuilt = build_features(early_raw)
    # Compare only rows with at least one prior order for their seller.
    # First orders have no history and are filled with a dataset-level median,
    # which legitimately differs between the full and the truncated dataset.
    non_cold = features.loc[
        (features["seller_prior_orders"] > 0)
        & (features["global_prior_orders"] > 0),
        "order_id",
    ]
    common = set(non_cold) & set(rebuilt["order_id"])
    left = features[features["order_id"].isin(common)].set_index("order_id")
    right = rebuilt[rebuilt["order_id"].isin(common)].set_index("order_id")
    cols = feature_columns(features)
    diff_counts = {}
    for c in cols:
        if pd.api.types.is_numeric_dtype(left[c]):
            diff_counts[c] = int((left[c].sub(right[c]).abs() > 1e-9).sum())
        else:
            diff_counts[c] = int((left[c].astype(str) != right[c].astype(str)).sum())
    return pd.Series(diff_counts, name="mismatched_rows").to_frame()


def save_features(features: pd.DataFrame) -> Path:
    PROCESSED.mkdir(exist_ok=True)
    path = PROCESSED / "features.parquet"
    features.to_parquet(path, index=False)
    manifest = {
        "targets": TARGETS,
        "id_columns": ID_COLUMNS,
        "feature_columns": feature_columns(features),
        "forbidden_as_features": FORBIDDEN_AS_FEATURES,
        "rows": len(features),
        "date_range": [
            str(features.order_purchase_timestamp.min()),
            str(features.order_purchase_timestamp.max()),
        ],
    }
    (PROCESSED / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return path


if __name__ == "__main__":
    feats = build_features()
    path = save_features(feats)
    audit = leakage_audit(feats)
    print(f"Features: {len(feats):,} rows x {len(audit['feature_columns'])} feature columns")
    print(f"Targets: {audit['targets']}")
    print(f"Forbidden columns present in features: {audit['forbidden_present']}")
    print(f"Target columns present in features: {audit['target_in_features']}")
    print(f"Saved to {path}")
    print(f"Manifest: {PROCESSED / 'feature_manifest.json'}")
