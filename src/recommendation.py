"""Milestone 5 — logistics recommendation (seller selection by expected outcome).

There is no courier identity in Olist, so no courier-versus-courier claim is
made. For a given customer state, item value/weight and category, candidate
sellers are real sellers from the order-level table. Each candidate is scored
with the trained ETA/late models by holding the order fixed and changing only
seller-state and seller-history features. Results are a ranking with the
predicted delivery days, late probability, freight and the reason codes.
This is a model-based simulation over real sellers, labeled as such.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import security
import feature_engineering as fe

ROOT = fe.ROOT
MODELS = ROOT / "models"

# Fallback cost/risk weights (ETA days, late probability), user-adjustable.
DEFAULT_WEIGHTS = {"eta_days": 1.0, "late_prob": 10.0, "freight_brl": 0.01}


def load_manifest() -> dict:
    path = MODELS / "model_manifest.json"
    if not path.exists():
        raise FileNotFoundError("Train models first: python src/train_models.py")
    return json.loads(path.read_text(encoding="utf-8"))


def load_models():
    manifest = load_manifest()
    eta = security.load_model_verified(
        manifest["models"]["eta_regression"]["file"],
        manifest["models"]["eta_regression"]["sha256"])
    late = security.load_model_verified(
        manifest["models"]["late_classification"]["file"],
        manifest["models"]["late_classification"]["sha256"])
    return eta, late, manifest


def candidate_sellers(order_level: pd.DataFrame, min_orders: int = 100) -> pd.DataFrame:
    """Real sellers with a delivered history, scored by past late rate."""
    sellers = (
        order_level[order_level["primary_seller_id"].notna()]
        .groupby("primary_seller_id", observed=True)
        .agg(orders=("order_id", "size"), seller_state=("seller_state", "first"),
             hist_delivery_mean=("delivery_days", "mean"),
             hist_delivery_median=("delivery_days", "median"),
             hist_late_rate=("is_late", "mean"),
             hist_freight_mean=("freight_value", "mean"),
             distance_median_km=("distance_km", "median"))
        .reset_index()
    )
    sellers = sellers[sellers["orders"] >= min_orders].copy()
    sellers["seller_hist_delivery_mean"] = sellers["hist_delivery_mean"].fillna(
        order_level["delivery_days"].median())
    sellers["seller_hist_delivery_median"] = sellers["hist_delivery_median"].fillna(
        sellers["seller_hist_delivery_mean"])
    sellers["seller_hist_late_rate"] = sellers["hist_late_rate"].fillna(
        order_level["is_late"].mean())
    sellers["seller_hist_freight_mean"] = sellers["hist_freight_mean"].fillna(
        order_level["freight_value"].median())
    return sellers


def build_scenario(base: dict, seller: pd.Series, customer_state: str) -> dict:
    """One model-ready row: fixed order, swapped seller features."""
    row = dict(base)
    row["seller_state"] = seller["seller_state"]
    row["same_state"] = int(seller["seller_state"] == customer_state)
    row["distance_km"] = float(seller["distance_median_km"]) if pd.notna(
        seller["distance_median_km"]) else base.get("distance_km", 0.0)
    row["seller_prior_orders"] = int(seller["orders"])
    row["seller_hist_delivery_mean"] = float(seller["seller_hist_delivery_mean"])
    row["seller_hist_delivery_median"] = float(seller["seller_hist_delivery_median"])
    row["seller_hist_late_rate"] = float(seller["seller_hist_late_rate"])
    row["seller_hist_freight_mean"] = float(seller["seller_hist_freight_mean"])
    row["freight_value"] = float(security.validate_number(
        seller["seller_hist_freight_mean"], "seller_hist_freight_mean"))
    return row


def recommend(base: dict, sellers: pd.DataFrame, eta_model, late_model,
              features: list[str], weights: dict | None = None, top_n: int = 5) -> pd.DataFrame:
    """Rank real sellers for one fixed order with the trained models."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    rows = []
    # Validate every user-supplied number before it reaches a model.
    for key in ["item_value", "freight_value", "total_weight_g", "distance_km",
                "estimated_days", "payment_total"]:
        if key in base:
            base[key] = security.validate_number(base[key], key)
    frame = pd.DataFrame([build_scenario(base, s, base["customer_state"])
                          for _, s in sellers.iterrows()])
    frame.insert(0, "primary_seller_id", sellers["primary_seller_id"].values)
    if frame.empty:
        return frame
    X = frame[features]
    eta_pred = np.clip(eta_model.predict(X), 0.1, 365)
    late_prob = late_model.predict_proba(X)[:, 1]
    frame["predicted_delivery_days"] = eta_pred
    frame["predicted_late_probability"] = late_prob
    frame["score"] = (w["eta_days"] * eta_pred + w["late_prob"] * late_prob
                      + w["freight_brl"] * frame["freight_value"].astype(float))
    reasons = []
    for _, r in frame.iterrows():
        bits = []
        if r["same_state"]:
            bits.append("same state as customer")
        if r["seller_hist_late_rate"] < 0.05:
            bits.append("low historical late rate")
        if r["predicted_delivery_days"] < 8:
            bits.append("fast predicted delivery")
        if r["seller_prior_orders"] >= 500:
            bits.append("experienced seller")
        reasons.append("; ".join(bits) if bits else "balanced history")
    frame["reasons"] = reasons
    cols = ["primary_seller_id", "seller_state", "same_state", "distance_km",
            "seller_prior_orders", "seller_hist_late_rate", "freight_value",
            "predicted_delivery_days", "predicted_late_probability", "score", "reasons"]
    return frame.sort_values("score")[cols].head(top_n).reset_index(drop=True)
