"""Logistics-focused exploratory analysis of the Olist order-level table.

Writes every number it prints to ``reports/eda_summary.md`` and saves static
figures to ``reports/figures/``. Interactive Plotly figures go to
``reports/figures/*.html``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

import data_processing as dp

ROOT = dp.ROOT
REPORTS = dp.REPORTS
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

RESULTS: dict[str, object] = {}


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    df = pd.read_parquet(dp.PROCESSED / "order_level.parquet")
    delivered = df[df.order_status == "delivered"].copy()
    usable = delivered.dropna(subset=["delivery_days", "delay_days"]).copy()
    RESULTS["orders_total"] = int(len(df))
    RESULTS["orders_delivered"] = int(len(delivered))
    RESULTS["delivered_usable_dates"] = int(len(usable))

    # 1. Status distribution
    status = df.order_status.value_counts()
    RESULTS["status_counts"] = status.to_dict()
    RESULTS["delivered_share"] = round(status.get("delivered", 0) / len(df) * 100, 2)

    # 2. Delivery duration and lateness
    RESULTS["delivery_days"] = {
        "mean": round(usable.delivery_days.mean(), 2),
        "median": round(usable.delivery_days.median(), 2),
        "p90": round(usable.delivery_days.quantile(0.90), 2),
        "p95": round(usable.delivery_days.quantile(0.95), 2),
        "max": round(usable.delivery_days.max(), 2),
    }
    RESULTS["late_orders"] = int((usable.delay_days > 0).sum())
    RESULTS["late_share_pct"] = round((usable.delay_days > 0).mean() * 100, 2)
    RESULTS["early_days_median"] = round(-usable.delay_days.median(), 2)
    RESULTS["delay_when_late_median"] = round(
        usable.loc[usable.delay_days > 0, "delay_days"].median(), 2
    )

    # 3. Freight
    RESULTS["freight"] = {
        "mean": round(df.freight_value.mean(), 2),
        "median": round(df.freight_value.median(), 2),
        "p95": round(df.freight_value.quantile(0.95), 2),
        "total": round(df.freight_value.sum(), 2),
        "mean_ratio_pct": round(df.freight_ratio.median() * 100, 2),
        "zero_freight_share_pct": round((df.freight_value == 0).mean() * 100, 3),
    }

    # 4. Geography
    cust_state = df.groupby("customer_state", observed=True).agg(
        orders=("order_id", "nunique"),
        avg_freight=("freight_value", "mean"),
        avg_delivery=("delivery_days", "mean"),
        late_rate=("is_late", "mean"),
    )
    cust_state["order_share_pct"] = (
        cust_state.orders / cust_state.orders.sum() * 100
    ).round(2)
    cust_state["late_rate_pct"] = (cust_state.late_rate * 100).round(2)
    cust_state = cust_state.sort_values("orders", ascending=False)
    cust_state.to_csv(REPORTS / "state_performance.csv")
    RESULTS["top_customer_states"] = (
        cust_state.head(5).order_share_pct.round(2).to_dict()
    )
    RESULTS["sp_state_share_pct"] = float(cust_state.loc["SP", "order_share_pct"])
    RESULTS["worst_late_states"] = (
        cust_state[cust_state.orders >= 200]
        .sort_values("late_rate_pct", ascending=False)
        .head(5)["late_rate_pct"]
        .to_dict()
    )
    RESULTS["best_late_states"] = (
        cust_state[cust_state.orders >= 200]
        .sort_values("late_rate_pct")
        .head(5)["late_rate_pct"]
        .to_dict()
    )
    RESULTS["same_state"] = {
        "share_pct": round(df.same_state.mean() * 100, 2),
        "avg_delivery_same": round(
            usable.loc[usable.same_state, "delivery_days"].mean(), 2
        ),
        "avg_delivery_diff": round(
            usable.loc[~usable.same_state, "delivery_days"].mean(), 2
        ),
        "late_rate_same_pct": round(
            usable.loc[usable.same_state, "is_late"].mean() * 100, 2
        ),
        "late_rate_diff_pct": round(
            usable.loc[~usable.same_state, "is_late"].mean() * 100, 2
        ),
    }
    RESULTS["seller_states_top"] = (
        df.groupby("seller_state", observed=True)
        .size()
        .sort_values(ascending=False)
        .head(5)
        .to_dict()
    )

    # 5. Product weight and dimensions
    RESULTS["weight_g"] = {
        "median": round(df.max_weight_g.median(), 1),
        "p95": round(df.max_weight_g.quantile(0.95), 1),
        "missing_pct": round(df.max_weight_g.isna().mean() * 100, 2),
    }
    RESULTS["weight_vs_freight_spearman"] = round(
        df[["total_weight_g", "freight_value"]].corr(method="spearman").iloc[0, 1], 3
    )
    RESULTS["distance_vs_delivery_spearman"] = round(
        usable[["distance_km", "delivery_days"]].corr(method="spearman").iloc[0, 1], 3
    )

    # 6. Payments
    payments = dp.load_raw(["payments"])["payments"]
    RESULTS["payment_types"] = (
        (payments.payment_type.value_counts(normalize=True) * 100).round(2).to_dict()
    )

    # 7. Late delivery versus review score
    rev = usable.dropna(subset=["review_score"])
    RESULTS["review_by_lateness"] = (
        rev.assign(late=np.where(rev.delay_days > 0, "Late", "On time / early"))
        .groupby("late").review_score.agg(["count", "mean", "median"]).round(2)
        .to_dict()
    )
    RESULTS["review_score_spearman"] = round(
        rev[["delay_days", "review_score"]].corr(method="spearman").iloc[0, 1], 3
    )
    RESULTS["one_star_share_late_pct"] = round(
        (rev.loc[rev.delay_days > 0, "review_score"] == 1).mean() * 100, 2
    )
    RESULTS["one_star_share_ontime_pct"] = round(
        (rev.loc[rev.delay_days <= 0, "review_score"] == 1).mean() * 100, 2
    )

    # 8. Monthly trend
    monthly = (
        df.groupby("purchase_month", observed=True)
        .agg(orders=("order_id", "nunique"),
             late_rate=("is_late", "mean"),
             avg_delivery=("delivery_days", "mean"))
        .reset_index()
    )
    monthly = monthly[monthly.purchase_month < "2018-09"]  # incomplete tail months
    monthly.to_csv(REPORTS / "monthly_trend.csv", index=False)
    peak = monthly.loc[monthly.orders.idxmax()]
    RESULTS["peak_month"] = {"month": peak.purchase_month, "orders": int(peak.orders)}
    RESULTS["date_range"] = {
        "first": str(df.order_purchase_timestamp.min()),
        "last": str(df.order_purchase_timestamp.max()),
    }

    # 9. Seller performance spread (>=100 delivered orders)
    seller = (
        usable.groupby("primary_seller_id", observed=True)
        .agg(orders=("order_id", "count"),
             late_rate=("is_late", "mean"),
             avg_delivery=("delivery_days", "mean"),
             avg_review=("review_score", "mean"))
        .query("orders >= 100")
    )
    RESULTS["sellers_ge_100_orders"] = int(len(seller))
    RESULTS["seller_late_rate"] = {
        "median_pct": round(seller.late_rate.median() * 100, 2),
        "p10_pct": round(seller.late_rate.quantile(0.10) * 100, 2),
        "p90_pct": round(seller.late_rate.quantile(0.90) * 100, 2),
    }
    seller.sort_values("late_rate").to_csv(REPORTS / "seller_performance.csv")

    # ---------- figures ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    status.sort_values().plot.barh(ax=axes[0], color="#3b6fb6")
    axes[0].set_title("Order status distribution")
    axes[0].set_xlabel("Orders")
    sns.histplot(usable.delivery_days, bins=60, ax=axes[1], color="#3b6fb6")
    axes[1].axvline(usable.delivery_days.median(), color="#c0392b", ls="--",
                    label=f"median {usable.delivery_days.median():.1f} d")
    axes[1].set_title("Delivery duration, delivered orders")
    axes[1].set_xlabel("Days from purchase to delivery")
    axes[1].legend()
    savefig("01_status_and_delivery_days")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(usable.delay_days.clip(-30, 30), bins=60, ax=ax, color="#8e6bbf")
    ax.axvline(0, color="#c0392b", ls="--")
    ax.set_title("Delivery date minus estimated date (positive = late)")
    ax.set_xlabel("Days")
    savefig("02_delay_distribution")

    fig, ax = plt.subplots(figsize=(11, 5))
    top = cust_state.head(15).sort_values("avg_freight")
    ax.barh(top.index, top.avg_freight, color="#3b6fb6")
    ax.set_title("Average freight per order by customer state (top 15 by volume)")
    ax.set_xlabel("BRL")
    savefig("03_freight_by_state")

    fig, ax = plt.subplots(figsize=(11, 5))
    late = cust_state[cust_state.orders >= 200].sort_values("late_rate_pct")
    ax.barh(late.index, late.late_rate_pct, color="#d35400")
    ax.set_title("Late-delivery rate by customer state (>=200 orders)")
    ax.set_xlabel("% of delivered orders late")
    savefig("04_late_rate_by_state")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.countplot(data=rev.assign(late=np.where(rev.delay_days > 0, "Late", "On time")),
                  x="review_score", hue="late", ax=ax, palette=["#3b6fb6", "#c0392b"])
    ax.set_title("Review scores: late vs on-time deliveries")
    ax.set_xlabel("Review score")
    savefig("05_review_vs_lateness")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(monthly.purchase_month, monthly.orders, marker="o", color="#3b6fb6")
    ax.set_title("Monthly order volume")
    ax.set_ylabel("Orders")
    ax.tick_params(axis="x", rotation=60)
    savefig("06_monthly_orders")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(data=usable.sample(min(20000, len(usable)), random_state=42),
                    x="distance_km", y="delivery_days", alpha=0.15, ax=ax, color="#3b6fb6")
    ax.set_title("Distance vs delivery duration (sample of 20k orders)")
    ax.set_xlabel("Seller-to-customer great-circle distance (km)")
    savefig("07_distance_vs_delivery")

    # interactive figures
    state_fig = px.bar(
        cust_state.head(15).reset_index(), x="customer_state", y="orders",
        color="late_rate_pct", color_continuous_scale="Oranges",
        title="Top 15 customer states: order volume and late rate",
        labels={"orders": "Orders", "late_rate_pct": "Late rate %"},
    )
    state_fig.write_html(FIGURES / "state_volume_late_rate.html", include_plotlyjs="cdn")
    month_fig = px.line(monthly, x="purchase_month", y=["orders", "avg_delivery"],
                        title="Monthly orders and average delivery days")
    month_fig.write_html(FIGURES / "monthly_trend.html", include_plotlyjs="cdn")

    (REPORTS / "eda_results.json").write_text(
        json.dumps(RESULTS, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# Olist EDA Summary",
        "",
        f"Source table: `data/processed/order_level.parquet` "
        f"({RESULTS['orders_total']:,} orders, "
        f"{df.purchase_month.nunique()} purchase months).",
        f"Date range: {RESULTS['date_range']['first'][:10]} to "
        f"{RESULTS['date_range']['last'][:10]}.",
        "",
        "## Order status",
        "",
        "| Status | Orders | Share |",
        "|---|---:|---:|",
    ]
    for k, v in status.items():
        lines.append(f"| {k} | {v:,} | {v / len(df) * 100:.2f}% |")
    lines += [
        "",
        f"Delivered: **{RESULTS['delivered_share']}%**. Delivered orders with "
        f"usable timestamps: **{len(usable):,}**.",
        "",
        "## Delivery performance",
        "",
        f"- Mean delivery: **{RESULTS['delivery_days']['mean']} days**, "
        f"median **{RESULTS['delivery_days']['median']} days**, "
        f"p90 {RESULTS['delivery_days']['p90']} days.",
        f"- Late versus estimate: **{RESULTS['late_orders']:,} orders "
        f"({RESULTS['late_share_pct']}%)**.",
        f"- When late, the median delay is "
        f"**{RESULTS['delay_when_late_median']} days**.",
        f"- Median early margin on delivered orders: "
        f"**{RESULTS['early_days_median']} days**.",
        "",
        "## Freight",
        "",
        f"- Mean freight: **{RESULTS['freight']['mean']} BRL**, median "
        f"{RESULTS['freight']['median']} BRL, p95 {RESULTS['freight']['p95']} BRL.",
        f"- Total freight in dataset: {RESULTS['freight']['total']:,.0f} BRL.",
        f"- Median freight-to-item-value ratio: "
        f"**{RESULTS['freight']['mean_ratio_pct']}%**.",
        f"- Free-shipping orders: {RESULTS['freight']['zero_freight_share_pct']}%.",
        f"- Spearman correlation, weight vs freight: "
        f"**{RESULTS['weight_vs_freight_spearman']}**.",
        f"- Median maximum item weight: {RESULTS['weight_g']['median']} g "
        f"(missing {RESULTS['weight_g']['missing_pct']}%).",
        "",
        "## Geography",
        "",
        f"- Sao Paulo accounts for **{RESULTS['sp_state_share_pct']}%** of orders.",
        f"- Same-state seller-customer pairs: {RESULTS['same_state']['share_pct']}% of orders.",
        f"- Average delivery same state: {RESULTS['same_state']['avg_delivery_same']} days "
        f"vs {RESULTS['same_state']['avg_delivery_diff']} days cross-state.",
        f"- Late rate same state: {RESULTS['same_state']['late_rate_same_pct']}% vs "
        f"{RESULTS['same_state']['late_rate_diff_pct']}% cross-state.",
        f"- Spearman correlation, distance vs delivery days: "
        f"**{RESULTS['distance_vs_delivery_spearman']}**.",
        f"- States with the highest late rate (>=200 orders): "
        + ", ".join(f"{k} {v}%" for k, v in RESULTS["worst_late_states"].items()) + ".",
        "",
        "## Delivery and reviews",
        "",
        f"- Mean review score: late "
        f"{RESULTS['review_by_lateness']['mean']['Late']} vs on-time "
        f"{RESULTS['review_by_lateness']['mean']['On time / early']}.",
        f"- 1-star share: **{RESULTS['one_star_share_late_pct']}% when late** vs "
        f"{RESULTS['one_star_share_ontime_pct']}% on time.",
        f"- Spearman correlation, delay vs review score: "
        f"**{RESULTS['review_score_spearman']}**.",
        "",
        "## Seller performance spread",
        "",
        f"- Sellers with >=100 delivered orders: "
        f"{RESULTS['sellers_ge_100_orders']:,}.",
        f"- Late rate across those sellers: median "
        f"{RESULTS['seller_late_rate']['median_pct']}%, p10 "
        f"{RESULTS['seller_late_rate']['p10_pct']}%, p90 "
        f"{RESULTS['seller_late_rate']['p90_pct']}%. This spread is the basis for "
        "the seller recommendation score.",
        "",
        "## Monthly volume",
        "",
        f"- Peak month: {RESULTS['peak_month']['month']} with "
        f"{RESULTS['peak_month']['orders']:,} orders.",
        "",
        "## Figures",
        "",
        "Static (PNG) and interactive (HTML) figures are in `reports/figures/`.",
        "",
    ]
    (REPORTS / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
