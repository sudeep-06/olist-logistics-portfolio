"""Streamlit dashboard — Milestones 6 (dashboard) and 7 (deployment form).

Read-only by design: no database, no admin account, no file writes, no shell
commands, no LLM call. Every input is validated (allow-lists, numeric bounds,
length caps) in ``src/security.py`` before it touches a model. Model files
load only after a SHA-256 check against ``models/model_manifest.json``.
An optional password (env ``DASHBOARD_PASSWORD``) can gate the whole app.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import security  # noqa: E402
import recommendation as rec  # noqa: E402

st.set_page_config(page_title="Olist Logistics Intelligence", layout="wide")


def expected_password() -> str:
    env_password = os.environ.get("DASHBOARD_PASSWORD", "")
    if env_password:
        return env_password
    try:
        return str(st.secrets.get("DASHBOARD_PASSWORD", ""))
    except Exception:  # noqa: BLE001 - no secrets file is fine
        return ""


def require_access() -> None:
    expected = expected_password()
    if not expected:
        return  # local/read-only mode: nothing to protect, nothing writable
    if st.session_state.get("authenticated"):
        return
    password = st.text_input("Dashboard password", type="password")
    if security.password_matches(password, expected):
        st.session_state["authenticated"] = True
        st.rerun()
    elif password:
        st.error("Wrong password.")
    st.stop()


@st.cache_data(show_spinner=False)
def load_order_level() -> pd.DataFrame:
    path = ROOT / "data" / "processed" / "order_level.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_resource(show_spinner=False)
def load_models_cached():
    return rec.load_models()


def validated_state(label: str, options_label: str, allowed: set[str], default: str) -> str:
    choice = st.selectbox(label, sorted(allowed), index=sorted(allowed).index(default)
                          if default in allowed else 0)
    return security.validate_choice(choice, allowed, options_label)


def main() -> None:
    require_access()
    st.title("Olist Logistics Intelligence")
    st.caption(
        "Read-only dashboard over the real Olist dataset. No account, no admin, "
        "no writes. Recommendations rank real sellers by model prediction and "
        "are a simulation — Olist has no courier data."
    )

    orders = load_order_level()
    if orders.empty:
        st.warning("Run `python src/data_processing.py` first to build the processed table.")
        return

    try:
        eta_model, late_model, manifest = load_models_cached()
    except Exception as exc:  # noqa: BLE001 - show a safe message, never a traceback path
        st.error(f"Models are not available ({type(exc).__name__}). "
                 "Run `python src/train_models.py` first.")
        return
    features = manifest["feature_columns"]

    page = st.sidebar.radio(
        "Page", ["Overview", "Delivery prediction", "Seller recommendation", "Model report"])

    if page == "Overview":
        delivered = orders[orders["delivery_days"].notna()]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Orders", f"{len(orders):,}")
        c2.metric("Mean delivery (days)", f"{delivered['delivery_days'].mean():.2f}")
        c3.metric("Late rate", f"{delivered['is_late'].mean() * 100:.2f}%")
        c4.metric("Mean freight (BRL)", f"{orders['freight_value'].mean():.2f}")
        monthly = (orders.groupby("purchase_month", observed=True)
                   .agg(orders=("order_id", "size"), late_rate=("is_late", "mean"))
                   .reset_index())
        st.line_chart(monthly.set_index("purchase_month")[["orders"]])
        st.dataframe(monthly, use_container_width=True)

    elif page == "Delivery prediction":
        st.subheader("Predict ETA and late risk for one order")
        states = set(orders["customer_state"].dropna().unique())
        customer_state = validated_state("Customer state", "customer_state", states, "SP")
        seller_states = set(orders["seller_state"].dropna().unique())
        seller_state = validated_state("Seller state", "seller_state", seller_states, "SP")
        categories = set(orders["main_category"].dropna().unique()) | {"other", "unknown"}
        category = validated_state("Category", "main_category", categories, "beleza_saude")
        col1, col2, col3 = st.columns(3)
        item_value = col1.number_input("Item value (BRL)", min_value=0.01, max_value=1_000_000.0, value=100.0)
        freight = col2.number_input("Freight (BRL)", min_value=0.0, max_value=1_000_000.0, value=20.0)
        weight = col3.number_input("Weight (g)", min_value=0.0, max_value=10_000_000.0, value=1000.0)
        distance = col1.number_input("Distance (km)", min_value=0.0, max_value=20_000.0, value=500.0)
        estimated = col2.number_input("Estimated days", min_value=0.0, max_value=365.0, value=10.0)
        payment = col3.number_input("Payment total (BRL)", min_value=0.0, max_value=1_000_000.0, value=120.0)
        note = st.text_input("Note (optional, never executed)", max_chars=200)
        if note and security.contains_injection_pattern(note):
            st.warning("Note ignored: it contains instruction-like text. "
                       "This dashboard takes no instructions from text input.")
            note = ""

        if st.button("Predict"):
            row = {
                "purchase_year": 2018, "purchase_month_num": 1, "purchase_dayofweek": 0,
                "purchase_hour": 12, "is_weekend": 0, "is_november": 0,
                "item_count": 1, "product_count": 1, "seller_count": 1,
                "item_value": security.validate_number(item_value, "item_value"),
                "freight_value": security.validate_number(freight, "freight_value"),
                "order_value": security.validate_number(item_value + freight, "order_value"),
                "freight_ratio": security.validate_number(freight / max(item_value, 0.01), "freight_ratio"),
                "total_weight_g": security.validate_number(weight, "total_weight_g"),
                "max_weight_g": security.validate_number(weight, "max_weight_g"),
                "total_volume_cm3": 1000.0,
                "customer_state": customer_state, "seller_state": seller_state,
                "same_state": int(customer_state == seller_state),
                "distance_km": security.validate_number(distance, "distance_km"),
                "main_category": category,
                "payment_total": security.validate_number(payment, "payment_total"),
                "payment_installments": 1, "payment_types": 1,
                "payment_mode": "credit_card", "payment_max_installments": 1,
                "has_credit_card": 1, "has_voucher": 0,
                "estimated_days": security.validate_number(estimated, "estimated_days"),
                "approval_hours": 2.0,
                "seller_prior_orders": 100,
                "seller_hist_delivery_mean": float(orders["delivery_days"].median()),
                "seller_hist_delivery_median": float(orders["delivery_days"].median()),
                "seller_hist_late_rate": float(orders["is_late"].mean()),
                "seller_hist_freight_mean": float(orders["freight_value"].median()),
                "customer_prior_orders": 0,
                "global_prior_delivery_mean": float(orders["delivery_days"].median()),
                "global_prior_late_rate": float(orders["is_late"].mean()),
                "global_prior_orders": 1000,
            }
            frame = pd.DataFrame([row])[features]
            eta_days = float(eta_model.predict(frame)[0])
            late_prob = float(late_model.predict_proba(frame)[0][1])
            st.metric("Predicted delivery days", f"{eta_days:.1f}")
            st.metric("Late probability", f"{late_prob * 100:.1f}%")
            if note:
                st.caption("Note recorded in this session only (read-only; nothing is saved).")

    elif page == "Seller recommendation":
        st.subheader("Ranked real sellers for a fixed order (simulation)")
        states = set(orders["customer_state"].dropna().unique())
        customer_state = validated_state("Customer state", "customer_state", states, "SP")
        item_value = st.number_input("Item value (BRL)", min_value=0.01, max_value=1_000_000.0, value=100.0)
        weight = st.number_input("Weight (g)", min_value=0.0, max_value=10_000_000.0, value=1000.0)
        estimated = st.number_input("Estimated days", min_value=0.0, max_value=365.0, value=10.0)
        payment = st.number_input("Payment total (BRL)", min_value=0.0, max_value=1_000_000.0, value=120.0)
        eta_weight = st.slider("ETA weight", 0.0, 5.0, 1.0)
        late_weight = st.slider("Late-risk weight", 0.0, 50.0, 10.0)
        freight_weight = st.slider("Freight weight", 0.0, 0.1, 0.01)
        if st.button("Rank sellers"):
            sellers = rec.candidate_sellers(orders)
            base = {
                "purchase_year": 2018, "purchase_month_num": 1, "purchase_dayofweek": 0,
                "purchase_hour": 12, "is_weekend": 0, "is_november": 0,
                "item_count": 1, "product_count": 1, "seller_count": 1,
                "item_value": float(item_value), "freight_value": float(orders["freight_value"].median()),
                "order_value": float(item_value), "freight_ratio": 0.2,
                "total_weight_g": float(weight), "max_weight_g": float(weight),
                "total_volume_cm3": 1000.0,
                "customer_state": customer_state, "seller_state": "SP", "same_state": 0,
                "distance_km": 500.0, "main_category": "beleza_saude",
                "payment_total": float(payment), "payment_installments": 1,
                "payment_types": 1, "payment_mode": "credit_card",
                "payment_max_installments": 1, "has_credit_card": 1, "has_voucher": 0,
                "estimated_days": float(estimated), "approval_hours": 2.0,
                "seller_prior_orders": 100, "seller_hist_delivery_mean": 10.0,
                "seller_hist_delivery_median": 10.0, "seller_hist_late_rate": 0.08,
                "seller_hist_freight_mean": 20.0, "customer_prior_orders": 0,
                "global_prior_delivery_mean": 10.0, "global_prior_late_rate": 0.08,
                "global_prior_orders": 1000,
            }
            ranked = rec.recommend(base, sellers, eta_model, late_model, features,
                                   weights={"eta_days": eta_weight, "late_prob": late_weight,
                                            "freight_brl": freight_weight}, top_n=10)
            st.dataframe(ranked, use_container_width=True)

    else:  # Model report
        st.subheader("Model report (chronological 70/15/15 split)")
        results_path = ROOT / "reports" / "model_results.json"
        if results_path.exists():
            st.json(pd.read_json(results_path, typ="series").to_dict())
        else:
            st.info("Run `python src/train_models.py` to produce the report.")


if __name__ == "__main__":
    main()
