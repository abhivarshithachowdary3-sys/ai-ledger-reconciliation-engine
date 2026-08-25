"""
Trains the four models that power LedgerMatch and evaluates them honestly
against the synthetic ground truth (including the held-out novel_anomaly
class, which NO model is trained to recognize by label).

Models:
  1. pair_model       -- GradientBoosting: is this (gateway,bank) leg genuine?
                          Self-supervised from UTR match, used as the cost
                          function inside the Hungarian assignment.
  2. auto_resolve_model -- GradientBoosting: can this order be closed
                          automatically, or does it need human review?
  3. subtype_model     -- GradientBoosting (multiclass): if it needs review,
                          which of the KNOWN exception types is it?
                          Trained WITHOUT any novel_anomaly examples.
  4. anomaly_model     -- IsolationForest, trained ONLY on auto-resolved
                          ("normal") order feature vectors. This is the net
                          that catches novel_anomaly at inference time,
                          despite having zero labeled examples of it.
"""

import json
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, classification_report
from rapidfuzz import fuzz

sys.path.insert(0, "src")
from matching_engine import _block_candidates, assign_gateway_to_bank, build_order_features, PAIR_FEATURE_COLS, ORDER_FEATURE_COLS  # noqa

AUTO_RESOLVED_TYPES = {"clean", "gateway_fee", "timing_lag", "rounding_error"}
REVIEW_TYPES = {"partial_settlement", "duplicate_utr", "missing_in_gateway", "missing_in_bank", "refund_reversal"}
NOVEL_TYPE = "novel_anomaly"


def train_pair_model(gateway: pd.DataFrame, bank: pd.DataFrame):
    cand = _block_candidates(gateway, bank)
    cand["label"] = cand.apply(
        lambda r: int(gateway.loc[r["gw_idx"], "utr_ref"] == bank.loc[r["bank_idx"], "utr_ref"]), axis=1)

    X = cand[PAIR_FEATURE_COLS].values
    y = cand["label"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    model = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
    print(f"[pair_model] precision={p:.3f} recall={r:.3f} f1={f1:.3f} (n_test={len(yte)})")
    return model, {"precision": p, "recall": r, "f1": f1}


def train_order_models(ledger, gateway, bank, truth, pair_model):
    assignments, orphan_gw, orphan_bank = assign_gateway_to_bank(gateway, bank, pair_model)
    feats = build_order_features(ledger, gateway, bank, assignments, orphan_bank)
    feats = feats.merge(truth[["order_id", "mismatch_type"]], on="order_id", how="left")

    feats["auto_label"] = feats["mismatch_type"].apply(lambda t: 1 if t in AUTO_RESOLVED_TYPES else 0)

    X_all = feats[ORDER_FEATURE_COLS].astype(float).values
    y_auto = feats["auto_label"].values

    Xtr, Xte, ytr, yte, idx_tr, idx_te = train_test_split(
        X_all, y_auto, feats.index, test_size=0.25, random_state=42, stratify=y_auto)

    auto_model = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=42)
    auto_model.fit(Xtr, ytr)
    pred = auto_model.predict(Xte)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
    print(f"[auto_resolve_model] precision={p:.3f} recall={r:.3f} f1={f1:.3f} (n_test={len(yte)})")
    auto_metrics = {"precision": p, "recall": r, "f1": f1}

    # subtype classifier: only on REVIEW_TYPES, never on novel_anomaly
    review_mask = feats["mismatch_type"].isin(REVIEW_TYPES)
    Xr = feats.loc[review_mask, ORDER_FEATURE_COLS].astype(float).values
    yr = feats.loc[review_mask, "mismatch_type"].values
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.3, random_state=42, stratify=yr)
    subtype_model = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42)
    subtype_model.fit(Xr_tr, yr_tr)
    subtype_report = classification_report(yr_te, subtype_model.predict(Xr_te), output_dict=True, zero_division=0)
    print(f"[subtype_model] macro f1={subtype_report['macro avg']['f1-score']:.3f}")

    # anomaly radar: trained ONLY on clean-looking auto-resolved rows
    normal_mask = feats["mismatch_type"].isin(AUTO_RESOLVED_TYPES)
    Xn = feats.loc[normal_mask, ORDER_FEATURE_COLS].astype(float).values
    anomaly_model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    anomaly_model.fit(Xn)

    # evaluate: does the anomaly radar flag novel_anomaly rows it never saw a label for?
    novel_mask = feats["mismatch_type"] == NOVEL_TYPE
    Xnov = feats.loc[novel_mask, ORDER_FEATURE_COLS].astype(float).values
    if len(Xnov):
        nov_scores = anomaly_model.predict(Xnov)  # -1 = anomaly, 1 = normal
        caught = (nov_scores == -1).sum()
        print(f"[anomaly_model] caught {caught}/{len(Xnov)} unseen novel_anomaly cases "
              f"with zero labeled training examples")
        anomaly_metrics = {"novel_cases": int(len(Xnov)), "caught": int(caught)}
    else:
        anomaly_metrics = {"novel_cases": 0, "caught": 0}

    return auto_model, subtype_model, anomaly_model, {
        "auto_resolve": auto_metrics,
        "subtype_macro_f1": subtype_report["macro avg"]["f1-score"],
        "anomaly_radar": anomaly_metrics,
        "feature_cols": ORDER_FEATURE_COLS,
    }


def main():
    ledger = pd.read_csv("data/merchant_ledger.csv")
    gateway = pd.read_csv("data/gateway_settlement.csv")
    bank = pd.read_csv("data/bank_statement.csv")
    truth = pd.read_csv("data/ground_truth.csv")

    pair_model, pair_metrics = train_pair_model(gateway, bank)
    auto_model, subtype_model, anomaly_model, order_metrics = train_order_models(
        ledger, gateway, bank, truth, pair_model)

    joblib.dump(pair_model, "models/pair_model.pkl")
    joblib.dump(auto_model, "models/auto_resolve_model.pkl")
    joblib.dump(subtype_model, "models/subtype_model.pkl")
    joblib.dump(anomaly_model, "models/anomaly_model.pkl")

    metrics = {"pair_model": pair_metrics, **order_metrics}
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved models to models/ and metrics to models/metrics.json")


if __name__ == "__main__":
    main()
