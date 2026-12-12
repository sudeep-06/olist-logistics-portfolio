"""Milestone 4 — ETA regression and late-delivery classification.

Chronological split (70/15/15 by purchase time). The preprocessor is fit on
train only. Metrics: MAE/RMSE for ETA; precision/recall/F1, ROC-AUC, PR-AUC
and a calibration table (ECE + binned observed rate) for late risk.
Models: Linear/Logistic Regression, Random Forest, XGBoost, plus a
median / base-rate baseline. Best model per task by validation metric is
refit is *not* done — the validation-chosen model is retrained on
train+validation and evaluated once on test. All artifacts carry SHA-256
hashes so the dashboard can refuse a tampered file.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor, XGBClassifier

import feature_engineering as fe
import security

ROOT = fe.ROOT
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

NUMERIC = [
    "purchase_year", "purchase_month_num", "purchase_dayofweek", "purchase_hour",
    "is_weekend", "is_november", "item_count", "product_count", "seller_count",
    "item_value", "freight_value", "order_value", "freight_ratio",
    "total_weight_g", "max_weight_g", "total_volume_cm3", "same_state",
    "distance_km", "payment_total", "payment_installments", "payment_types",
    "payment_max_installments", "has_credit_card", "has_voucher",
    "estimated_days", "approval_hours", "seller_prior_orders",
    "seller_hist_delivery_mean", "seller_hist_delivery_median",
    "seller_hist_late_rate", "seller_hist_freight_mean",
    "customer_prior_orders", "global_prior_delivery_mean",
    "global_prior_late_rate", "global_prior_orders",
]
CATEGORICAL = ["customer_state", "seller_state", "main_category", "payment_mode"]


def make_preprocessor(scale: bool) -> ColumnTransformer:
    numeric_steps: list = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])


def regression_models() -> dict:
    return {
        "median_baseline": DummyRegressor(strategy="median"),
        "linear_regression": Pipeline([
            ("pre", make_preprocessor(scale=True)), ("model", LinearRegression())]),
        "random_forest": Pipeline([
            ("pre", make_preprocessor(scale=False)),
            ("model", RandomForestRegressor(n_estimators=300, max_depth=None,
                                             min_samples_leaf=2, n_jobs=-1,
                                             random_state=42))]),
        "xgboost": Pipeline([
            ("pre", make_preprocessor(scale=False)),
            ("model", XGBRegressor(n_estimators=600, learning_rate=0.05,
                                   max_depth=6, subsample=0.9, colsample_bytree=0.9,
                                   reg_lambda=1.0, n_jobs=-1, random_state=42))]),
    }


def classifier_models() -> dict:
    return {
        "base_rate_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": Pipeline([
            ("pre", make_preprocessor(scale=True)),
            ("model", LogisticRegression(max_iter=1000, C=1.0))]),
        "random_forest": Pipeline([
            ("pre", make_preprocessor(scale=False)),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                             n_jobs=-1, random_state=42,
                                             class_weight="balanced_subsample"))]),
        "xgboost": Pipeline([
            ("pre", make_preprocessor(scale=False)),
            ("model", XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6,
                                    subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                                    n_jobs=-1, random_state=42, eval_metric="logloss"))]),
    }


def rmse(y, pred) -> float:
    return float(np.sqrt(mean_squared_error(y, pred)))


def calibration_table(y_true, y_prob, bins: int = 10) -> pd.DataFrame:
    observed, predicted = calibration_curve(y_true, y_prob, n_bins=bins, strategy="uniform")
    counts, edges = np.histogram(y_prob, bins=np.linspace(0, 1, bins + 1))
    rows = []
    for i, (obs, pred) in enumerate(zip(observed, predicted)):
        rows.append({"bin_low": round(float(edges[i]), 3), "bin_high": round(float(edges[i + 1]), 3),
                     "mean_predicted": round(float(pred), 4),
                     "observed_rate": round(float(obs), 4), "count": int(counts[i])})
    return pd.DataFrame(rows)


def expected_calibration_error(y_true, y_prob, bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (y_prob > edges[i]) & (y_prob <= edges[i + 1]) if i > 0 else (y_prob >= edges[i]) & (y_prob <= edges[i + 1])
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(y_true)) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    feats = pd.read_parquet(fe.PROCESSED / "features.parquet")
    cols = fe.feature_columns(feats)
    missing = [c for c in NUMERIC + CATEGORICAL if c not in cols]
    if missing:
        raise ValueError(f"Expected features missing: {missing}")

    train_mask, val_mask, test_mask = fe.chronological_split(feats)
    reg = feats[feats["delivery_days"].notna()].copy()
    clf = feats[feats["is_late"].notna()].copy()

    def split(df, mask):
        idx = df.index
        tr = df[mask.loc[idx].values] if False else None
        return tr

    # Rebuild masks on the target-filtered frames by order_id for exactness.
    train_ids = set(feats.loc[train_mask, "order_id"])
    val_ids = set(feats.loc[val_mask, "order_id"])
    test_ids = set(feats.loc[test_mask, "order_id"])

    def parts(df):
        return (df[df["order_id"].isin(train_ids)], df[df["order_id"].isin(val_ids)],
                df[df["order_id"].isin(test_ids)])

    results: dict = {
        "split": {"train_orders": int(train_mask.sum()), "val_orders": int(val_mask.sum()),
                  "test_orders": int(test_mask.sum()),
                  "train_end": str(feats.loc[train_mask, "order_purchase_timestamp"].max()),
                  "val_end": str(feats.loc[val_mask, "order_purchase_timestamp"].max()),
                  "test_end": str(feats.loc[test_mask, "order_purchase_timestamp"].max())},
        "eta_regression": {}, "late_classification": {},
    }
    manifest: dict = {"models": {}, "feature_columns": cols,
                      "numeric_features": NUMERIC, "categorical_features": CATEGORICAL}

    # ---- ETA regression -------------------------------------------------
    Xtr, Xva, Xte = parts(reg)
    ytr, yva, yte = (d["delivery_days"].values for d in (Xtr, Xva, Xte))
    eta_val: dict[str, float] = {}
    fitted_reg: dict[str, object] = {}
    for name, model in regression_models().items():
        t0 = time.time()
        model.fit(Xtr[NUMERIC + CATEGORICAL], ytr)
        pred = model.predict(Xva[NUMERIC + CATEGORICAL])
        eta_val[name] = mean_absolute_error(yva, pred)
        results["eta_regression"][name] = {
            "val_mae": round(float(eta_val[name]), 4),
            "val_rmse": round(rmse(yva, pred), 4),
            "seconds": round(time.time() - t0, 1)}
        fitted_reg[name] = model
        print(f"[ETA] {name}: val MAE={eta_val[name]:.3f} RMSE={results['eta_regression'][name]['val_rmse']:.3f}", flush=True)

    best_eta = min(eta_val, key=eta_val.get)
    # Baseline comparisons are never shipped as the serving model.
    if best_eta == "median_baseline":
        best_eta = min((k for k in eta_val if k != "median_baseline"), key=eta_val.get)
    best_reg = regression_models()[best_eta]
    best_reg.fit(pd.concat([Xtr, Xva])[NUMERIC + CATEGORICAL],
                 np.concatenate([ytr, yva]))
    test_pred_eta = best_reg.predict(Xte[NUMERIC + CATEGORICAL])
    results["eta_regression"]["best_model"] = best_eta
    results["eta_regression"]["test"] = {
        "mae": round(float(mean_absolute_error(yte, test_pred_eta)), 4),
        "rmse": round(rmse(yte, test_pred_eta), 4),
        "median_baseline_test_mae": round(float(np.abs(yte - np.median(ytr)).mean()), 4)}
    path = MODELS / "eta_model.joblib"
    joblib.dump(best_reg, path)
    manifest["models"]["eta_regression"] = {
        "file": path.name, "sha256": security.sha256_file(path), "target": "delivery_days",
        "val_mae": results["eta_regression"][best_eta]["val_mae"]}

    # ---- Late classification --------------------------------------------
    Ctr, Cva, Cte = parts(clf)
    cytr, cyva, cyte = (d["is_late"].astype(int).values for d in (Ctr, Cva, Cte))
    clf_val: dict[str, float] = {}
    clf_thresholds: dict[str, float] = {}
    for name, model in classifier_models().items():
        t0 = time.time()
        model.fit(Ctr[NUMERIC + CATEGORICAL], cytr)
        prob = model.predict_proba(Cva[NUMERIC + CATEGORICAL])[:, 1]
        # Threshold tuned on validation only (max F1); test uses this cut.
        best_t, best_f1 = 0.5, -1.0
        for t in np.arange(0.03, 0.92, 0.01):
            cand = f1_score(cyva, (prob >= t).astype(int), zero_division=0)
            if cand > best_f1:
                best_f1, best_t = float(cand), float(t)
        clf_thresholds[name] = round(best_t, 2)
        pred = (prob >= best_t).astype(int)
        f1 = f1_score(cyva, pred, zero_division=0)
        clf_val[name] = float(f1)
        results["late_classification"][name] = {
            "val_precision": round(float(precision_score(cyva, pred, zero_division=0)), 4),
            "val_recall": round(float(recall_score(cyva, pred, zero_division=0)), 4),
            "val_f1": round(float(f1), 4),
            "val_roc_auc": round(float(roc_auc_score(cyva, prob)), 4),
            "val_pr_auc": round(float(average_precision_score(cyva, prob)), 4),
            "val_ece": round(expected_calibration_error(cyva, prob), 4),
            "val_threshold": clf_thresholds[name],
            "seconds": round(time.time() - t0, 1)}
        print(f"[LATE] {name}: val F1={f1:.3f}", flush=True)

    best_clf_name = max(clf_val, key=clf_val.get)
    if best_clf_name == "base_rate_baseline":
        best_clf_name = max((k for k in clf_val if k != "base_rate_baseline"), key=clf_val.get)
    best_clf = classifier_models()[best_clf_name]
    best_clf.fit(pd.concat([Ctr, Cva])[NUMERIC + CATEGORICAL],
                 np.concatenate([cytr, cyva]))
    test_prob = best_clf.predict_proba(Cte[NUMERIC + CATEGORICAL])[:, 1]
    test_pred = (test_prob >= clf_thresholds[best_clf_name]).astype(int)
    results["late_classification"]["best_model"] = best_clf_name
    results["late_classification"]["test"] = {
        "precision": round(float(precision_score(cyte, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(cyte, test_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(cyte, test_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(cyte, test_prob)), 4),
        "pr_auc": round(float(average_precision_score(cyte, test_prob)), 4),
        "ece": round(expected_calibration_error(cyte, test_prob), 4),
        "late_rate_test": round(float(cyte.mean()), 4),
        "threshold_from_validation": clf_thresholds[best_clf_name]}
    calibration_table(cyte, test_prob).to_csv(REPORTS / "calibration_table.csv", index=False)
    path2 = MODELS / "late_model.joblib"
    joblib.dump(best_clf, path2)
    manifest["models"]["late_classification"] = {
        "file": path2.name, "sha256": security.sha256_file(path2), "target": "is_late",
        "threshold": clf_thresholds[best_clf_name],
        "val_f1": results["late_classification"][best_clf_name]["val_f1"]}

    (REPORTS / "model_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (MODELS / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Best ETA:", best_eta, "| Best late:", best_clf_name)
    print("Saved:", MODELS / "model_manifest.json", REPORTS / "model_results.json")


if __name__ == "__main__":
    main()
