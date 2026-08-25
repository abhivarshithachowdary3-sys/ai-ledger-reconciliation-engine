"""
Runs one full reconciliation batch end-to-end and produces the final,
judge-readable output: per-order resolution, exception subtype + confidence,
anomaly flag, orphan credits, and a timestamped audit trail per order.
"""

import datetime as dt
import joblib
import numpy as np
import pandas as pd

from matching_engine import assign_gateway_to_bank, build_order_features, ORDER_FEATURE_COLS

AUTO_RESOLVED_TYPES = {"clean", "gateway_fee", "timing_lag", "rounding_error"}
BOOL_FEATURE_COLS = {"has_orphan_credit", "missing_gateway", "missing_bank"}


def _auto_reason(row):
    if row["pct_delta"] < 0.001 and row["max_date_delta_lg"] == 0:
        return "clean"
    if row["max_date_delta_lg"] > 0 and row["pct_delta"] < 0.005:
        return "timing_lag"
    if row["pct_delta"] < 0.001:
        return "rounding_error"
    return "gateway_fee"


def run_batch(ledger, gateway, bank, models_dir="models"):
    pair_model = joblib.load(f"{models_dir}/pair_model.pkl")
    auto_model = joblib.load(f"{models_dir}/auto_resolve_model.pkl")
    subtype_model = joblib.load(f"{models_dir}/subtype_model.pkl")
    anomaly_model = joblib.load(f"{models_dir}/anomaly_model.pkl")

    assignments, orphan_gw, orphan_bank = assign_gateway_to_bank(gateway, bank, pair_model)
    feats = build_order_features(ledger, gateway, bank, assignments, orphan_bank)

    X = feats[ORDER_FEATURE_COLS].astype(float).values
    auto_pred = auto_model.predict(X)
    auto_proba = auto_model.predict_proba(X)[:, 1]

    results, audit_log = [], []
    now = dt.datetime.utcnow().isoformat()

    review_idx = np.where(auto_pred == 0)[0]
    subtype_preds = {}
    subtype_conf = {}
    if len(review_idx) > 0:
        Xr = X[review_idx]
        preds = subtype_model.predict(Xr)
        probs = subtype_model.predict_proba(Xr)
        classes = subtype_model.classes_
        for k, idx in enumerate(review_idx):
            subtype_preds[idx] = preds[k]
            subtype_conf[idx] = float(probs[k].max())

    anomaly_scores = anomaly_model.decision_function(X)  # lower = more anomalous
    anomaly_flag = anomaly_model.predict(X) == -1

    for i, row in feats.iterrows():
        oid = row["order_id"]
        entry = {
            "order_id": oid,
            "ledger_amount": round(float(row["ledger_amount"]), 2),
            "total_credited": round(float(row["total_credited"]), 2),
            "auto_resolve_confidence": round(float(auto_proba[i]), 3),
            "anomaly_score": round(float(-anomaly_scores[i]), 4),  # flip so higher = more anomalous
            "is_anomalous": bool(anomaly_flag[i]),
            "features": {c: (bool(row[c]) if c in BOOL_FEATURE_COLS else float(row[c]))
                         for c in ORDER_FEATURE_COLS},
        }

        if auto_pred[i] == 1:
            entry["status"] = "matched"
            entry["resolution"] = _auto_reason(row)
            entry["exception_type"] = None
            entry["confidence"] = round(float(auto_proba[i]), 3)
            audit_log.append(_audit(oid, now, f"Auto-matched by GradientBoosting classifier "
                                     f"(confidence {auto_proba[i]:.1%}) as '{entry['resolution']}'."))
        else:
            subtype = subtype_preds.get(i)
            conf = subtype_conf.get(i, 0.0)
            if entry["is_anomalous"] and conf < 0.55:
                entry["status"] = "unclassified_anomaly"
                entry["resolution"] = "novel_pattern_flagged"
                entry["exception_type"] = "unclassified_anomaly"
                entry["confidence"] = round(float(conf), 3)
                audit_log.append(_audit(oid, now,
                    f"No known exception type fit well (top subtype confidence {conf:.1%}). "
                    f"Anomaly radar (Isolation Forest) flagged this as a structurally novel "
                    f"pattern -- routed to manual review, not auto-classified."))
            else:
                entry["status"] = "exception"
                entry["resolution"] = "needs_review"
                entry["exception_type"] = str(subtype) if subtype is not None else "unknown"
                entry["confidence"] = round(float(conf), 3)
                audit_log.append(_audit(oid, now,
                    f"Routed to exception queue. Classified as '{entry['exception_type']}' "
                    f"with {conf:.1%} confidence by the subtype classifier."))

        results.append(entry)

    orphan_bank_records = []
    if orphan_bank:
        for bi in orphan_bank:
            b = bank.loc[bi]
            orphan_bank_records.append({
                "utr_ref": b["utr_ref"], "credited_amount": float(b["credited_amount"]),
                "credit_date": b["credit_date"], "narration": b.get("narration", ""),
            })
            audit_log.append(_audit(None, now,
                f"Unassigned bank credit: UTR {b['utr_ref']} for Rs.{b['credited_amount']} "
                f"has no genuine gateway settlement leg after optimal assignment -- "
                f"flagged as an orphan credit requiring investigation."))

    results_df = pd.DataFrame(results)
    match_rate = (results_df["status"] == "matched").mean() if len(results_df) else 0.0

    summary = {
        "total_orders": len(results_df),
        "matched": int((results_df["status"] == "matched").sum()),
        "exceptions": int((results_df["status"] == "exception").sum()),
        "unclassified_anomalies": int((results_df["status"] == "unclassified_anomaly").sum()),
        "orphan_credits": len(orphan_bank_records),
        "match_rate": round(float(match_rate), 4),
    }

    return results_df, orphan_bank_records, audit_log, summary


def _audit(order_id, ts, message):
    return {"order_id": order_id, "timestamp": ts, "message": message}
