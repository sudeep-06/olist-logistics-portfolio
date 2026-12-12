"""Streamlit dashboard — Milestones 6 (dashboard) and 7 (deployment form).

Read-only by design: no database, no admin account, no file writes, no shell
commands, no LLM call. Every input is validated (allow-lists, numeric bounds,
length caps) in ``src/security.py`` before it touches a model. Model files
load only after a SHA-256 check against ``models/model_manifest.json``.
An optional password (env ``DASHBOARD_PASSWORD``) can gate the whole app.

Data: the app reads small tracked aggregates in ``reports/`` plus
``data/dashboard_snapshot.json`` (built from the real Olist data by
``src/data_processing.py`` output). The full 22 MB order-level parquet is
only needed locally to rebuild them; it is not required to run the app.
"""

from __future__ import annotations

import json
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
def load_snapshot() -> dict:
    """Load tracked aggregates. Falls back to safe empty defaults."""
    snap = {"monthly": pd.DataFrame(), "sellers": pd.DataFrame(),
            "medians": {"delivery_median": 10.2, "late_mean": 0.081, "freight_median": 17.18},
            "customer_states": ["SP"], "seller_states": ["SP"], "categories": ["beleza_saude"]}
    meta_path = ROOT / "data" / "dashboard_snapshot.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            snap.update(meta)
        except Exception:  # noqa: BLE001 - never crash the page on bad meta
            pass
    monthly_path = ROOT / "reports" / "dashboard_monthly.csv"
    if monthly_path.exists():
        snap["monthly"] = pd.read_csv(monthly_path)
    sellers_path = ROOT / "reports" / "dashboard_sellers.csv"
    if sellers_path.exists():
        snap["sellers"] = pd.read_csv(sellers_path)
    return snap


@st.cache_resource(show_spinner=False)
def load_models_cached():
    return rec.load_models()


def validated_state(label: str, allowed: set[str], default: str, field: str) -> str:
    ordered = sorted(allowed)
    choice = st.selectbox(label, ordered, index=ordered.index(default) if default in ordered else 0)
    return security.validate_choice(choice, allowed, field)


def base_row(snap: dict, customer_state: str, seller_state: str, category: str,
             item_value: float, freight: float, weight: float, distance: float,
             estimated: float, payment: float) -> dict:
    med = snap["medians"]
    return {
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
        "seller_hist_delivery_mean": float(med["delivery_median"]),
        "seller_hist_delivery_median": float(med["delivery_median"]),
        "seller_hist_late_rate": float(med["late_mean"]),
        "seller_hist_freight_mean": float(med["freight_median"]),
        "customer_prior_orders": 0,
        "global_prior_delivery_mean": float(med["delivery_median"]),
        "global_prior_late_rate": float(med["late_mean"]),
        "global_prior_orders": 1000,
    }


def main() -> None:
    require_access()
    st.title("Olist Logistics Intelligence")
    st.caption(
        "Read-only dashboard over the real Olist dataset. No account, no admin, "
        "no writes. Recommendations rank real sellers by model prediction and "
        "are a simulation — Olist has no courier data."
    )
    snap = load_snapshot()
    try:
        eta_model, late_model, manifest = load_models_cached()
        models_ok = True
    except Exception as exc:  # noqa: BLE001 - safe message, no paths leaked
        eta_model = late_model = manifest = None
        models_ok = False
        st.error(f"Models are not available ({type(exc).__name__}). "
                 "Run `python src/train_models.py` first.")
    features = manifest["feature_columns"] if models_ok else []

    page = st.sidebar.radio(
        "Page", ["Overview", "Delivery prediction", "Seller recommendation", "Model report"])

    if page == "Overview":
        monthly = snap["monthly"]
        if monthly.empty:
            st.info("No monthly aggregates found. Run the data pipeline first.")
        else:
            total_orders = int(monthly["orders"].sum())
            overall_late = float((monthly["late_rate"] * monthly["orders"]).sum() / max(total_orders, 1))
            mean_delivery = float((monthly["mean_delivery_days"] * monthly["orders"]).sum() / max(total_orders, 1))
            mean_freight = float((monthly["mean_freight"] * monthly["orders"]).sum() / max(total_orders, 1))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Orders", f"{total_orders:,}")
            c2.metric("Mean delivery (days)", f"{mean_delivery:.2f}")
            c3.metric("Late rate", f"{overall_late * 100:.2f}%")
            c4.metric("Mean freight (BRL)", f"{mean_freight:.2f}")
            st.line_chart(monthly.set_index("purchase_month")[["orders"]])
            st.dataframe(monthly, use_container_width=True)

    elif page == "Delivery prediction":
        st.subheader("Predict ETA and late risk for one order")
        customer_state = validated_state("Customer state", set(snap["customer_states"]), "SP", "customer_state")
        seller_state = validated_state("Seller state", set(snap["seller_states"]), "SP", "seller_state")
        category = validated_state("Category", set(snap["categories"]), "beleza_saude", "main_category")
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
        if st.button("Predict") and models_ok:
            row = base_row(snap, customer_state, seller_state, category,
                           item_value, freight, weight, distance, estimated, payment)
            frame = pd.DataFrame([row])[features]
            eta_days = float(eta_model.predict(frame)[0])
            late_prob = float(late_model.predict_proba(frame)[0][1])
            st.metric("Predicted delivery days", f"{eta_days:.1f}")
            st.metric("Late probability", f"{late_prob * 100:.1f}%")
            if note:
                st.caption("Note recorded in this session only (read-only; nothing is saved).")

    elif page == "Seller recommendation":
        st.subheader("Ranked real sellers for a fixed order (simulation)")
        customer_state = validated_state("Customer state", set(snap["customer_states"]), "SP", "customer_state")
        item_value = st.number_input("Item value (BRL)", min_value=0.01, max_value=1_000_000.0, value=100.0)
        weight = st.number_input("Weight (g)", min_value=0.0, max_value=10_000_000.0, value=1000.0)
        estimated = st.number_input("Estimated days", min_value=0.0, max_value=365.0, value=10.0)
        payment = st.number_input("Payment total (BRL)", min_value=0.0, max_value=1_000_000.0, value=120.0)
        eta_weight = st.slider("ETA weight", 0.0, 5.0, 1.0)
        late_weight = st.slider("Late-risk weight", 0.0, 50.0, 10.0)
        freight_weight = st.slider("Freight weight", 0.0, 0.1, 0.01)
        if st.button("Rank sellers") and models_ok:
            sellers = snap["sellers"]
            if sellers.empty:
                st.info("No seller candidates found. Run the data pipeline first.")
            else:
                # dashboard_sellers.csv already carries seller_hist_* columns
                cand = sellers.copy()
                for col in ["seller_hist_delivery_median", "seller_hist_late_rate", "seller_hist_freight_mean"]:
                    if col in cand.columns:
                        cand[col] = cand[col].fillna(cand["seller_hist_delivery_mean"])
                base = base_row(snap, customer_state, "SP", "beleza_saude",
                                item_value, float(snap["medians"]["freight_median"]),
                                weight, 500.0, estimated, payment)
                ranked = rec.recommend(base, cand, eta_model, late_model, features,
                                       weights={"eta_days": eta_weight, "late_prob": late_weight,
                                                "freight_brl": freight_weight}, top_n=10)
                st.dataframe(ranked, use_container_width=True)

    else:  # Model report
        st.subheader("Model report (chronological 70/15/15 split)")
        results_path = ROOT / "reports" / "model_results.json"
        if results_path.exists():
            results = json.loads(results_path.read_text(encoding="utf-8"))
            eta = results.get("eta_regression", {})
            late = results.get("late_classification", {})
            st.markdown(f"**Best ETA model:** {eta.get('best_model', '?')} — test MAE "
                        f"{eta.get('test', {}).get('mae', '?')} days, RMSE {eta.get('test', {}).get('rmse', '?')}")
            st.markdown(f"**Best late-risk model:** {late.get('best_model', '?')} — test ROC-AUC "
                        f"{late.get('test', {}).get('roc_auc', '?')}, F1 {late.get('test', {}).get('f1', '?')} "
                        f"(validation threshold {late.get('test', {}).get('threshold_from_validation', '?')}). "
                        "Late risk is only weakly predictable at purchase time.")
            st.json(results)
        else:
            st.info("Run `python src/train_models.py` to produce the report.")


if __name__ == "__main__":
    main()
