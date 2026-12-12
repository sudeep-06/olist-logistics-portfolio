import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import recommendation as rec  # noqa: E402


@pytest.fixture(scope="module")
def models():
    return rec.load_models()


@pytest.fixture(scope="module")
def orders():
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "order_level.parquet"
    if not path.exists():
        pytest.skip("processed data not built")
    return pd.read_parquet(path)


def base_order():
    return {
        "purchase_year": 2018, "purchase_month_num": 1, "purchase_dayofweek": 0,
        "purchase_hour": 12, "is_weekend": 0, "is_november": 0, "item_count": 1,
        "product_count": 1, "seller_count": 1, "item_value": 100.0,
        "freight_value": 20.0, "order_value": 120.0, "freight_ratio": 0.2,
        "total_weight_g": 1000.0, "max_weight_g": 1000.0, "total_volume_cm3": 1000.0,
        "customer_state": "SP", "seller_state": "SP", "same_state": 1,
        "distance_km": 500.0, "main_category": "beleza_saude", "payment_total": 120.0,
        "payment_installments": 1, "payment_types": 1, "payment_mode": "credit_card",
        "payment_max_installments": 1, "has_credit_card": 1, "has_voucher": 0,
        "estimated_days": 10.0, "approval_hours": 2.0, "seller_prior_orders": 100,
        "seller_hist_delivery_mean": 10.0, "seller_hist_delivery_median": 10.0,
        "seller_hist_late_rate": 0.08, "seller_hist_freight_mean": 20.0,
        "customer_prior_orders": 0, "global_prior_delivery_mean": 10.0,
        "global_prior_late_rate": 0.08, "global_prior_orders": 1000,
    }


def test_recommendation_returns_ranked_sellers(models, orders):
    eta, late, manifest = models
    sellers = rec.candidate_sellers(orders.head(5000), min_orders=5)
    ranked = rec.recommend(base_order(), sellers, eta, late,
                           manifest["feature_columns"], top_n=3)
    assert len(ranked) == 3
    assert ranked["score"].is_monotonic_increasing
    assert ranked["predicted_late_probability"].between(0, 1).all()


def test_recommendation_rejects_bad_number(models, orders):
    eta, late, manifest = models
    sellers = rec.candidate_sellers(orders.head(5000), min_orders=5)
    bad = base_order()
    bad["item_value"] = "1; DROP TABLE orders"
    with pytest.raises(ValueError):
        rec.recommend(bad, sellers, eta, late, manifest["feature_columns"])
