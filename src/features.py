"""
Builds candidate (ledger, gateway, bank) triplets and engineers match features.

Every ledger row is paired with every gateway row sharing the same order_id
(0 or more), and every gateway row is paired with every bank row sharing an
exact or fuzzy UTR (0 or more). This gives an "over-generated" candidate set,
which is exactly what we want -- the assignment engine will decide what's real.
"""

import numpy as np
import pandas as pd
from rapidfuzz import fuzz


def build_candidates(ledger: pd.DataFrame, gateway: pd.DataFrame, bank: pd.DataFrame) -> pd.DataFrame:
    rows = []
    gw_by_order = gateway.groupby("order_id")
    bank_by_utr = {}
    for _, b in bank.iterrows():
        bank_by_utr.setdefault(b["utr_ref"], []).append(b)

    for _, l in ledger.iterrows():
        oid = l["order_id"]
        gw_matches = gw_by_order.get_group(oid) if oid in gw_by_order.groups else pd.DataFrame()

        if len(gw_matches) == 0:
            # ledger row with no gateway counterpart at all -> still a candidate
            # (all-zero features), so the assignment engine can route it to
            # "missing_in_gateway" instead of silently dropping it.
            rows.append(_row(l, None, None))
            continue

        for _, g in gw_matches.iterrows():
            b_candidates = bank_by_utr.get(g["utr_ref"], [None])
            for b in b_candidates:
                rows.append(_row(l, g, b))

    return pd.DataFrame(rows)


def _row(l, g, b):
    ledger_amt = l["amount"]
    settled_amt = g["settled_amount"] if g is not None else np.nan
    bank_amt = b["credited_amount"] if b is not None else np.nan

    date_l = pd.to_datetime(l["date"])
    date_g = pd.to_datetime(g["settlement_date"]) if g is not None else pd.NaT
    date_b = pd.to_datetime(b["credit_date"]) if b is not None else pd.NaT

    amt_delta_lg = abs(ledger_amt - settled_amt) if g is not None else np.nan
    amt_delta_gb = abs(settled_amt - bank_amt) if (g is not None and b is not None) else np.nan
    amt_ratio_lg = (settled_amt / ledger_amt) if (g is not None and ledger_amt) else np.nan

    date_delta_lg = abs((date_g - date_l).days) if g is not None else np.nan
    date_delta_gb = abs((date_b - date_g).days) if (g is not None and b is not None) else np.nan

    utr_l = l.get("utr_ref", "")
    utr_g = g["utr_ref"] if g is not None else ""
    utr_similarity = fuzz.ratio(str(utr_l), str(utr_g)) / 100.0 if g is not None else 0.0

    return {
        "order_id": l["order_id"],
        "ledger_amount": ledger_amt,
        "settled_amount": settled_amt,
        "bank_amount": bank_amt,
        "amt_delta_lg": amt_delta_lg,
        "amt_delta_gb": amt_delta_gb,
        "amt_ratio_lg": amt_ratio_lg,
        "date_delta_lg": date_delta_lg,
        "date_delta_gb": date_delta_gb,
        "utr_similarity": utr_similarity,
        "has_gateway": g is not None,
        "has_bank": b is not None,
        "gateway_utr": g["utr_ref"] if g is not None else None,
    }


FEATURE_COLS = [
    "amt_delta_lg", "amt_delta_gb", "amt_ratio_lg",
    "date_delta_lg", "date_delta_gb", "utr_similarity",
]


def features_matrix(df: pd.DataFrame) -> np.ndarray:
    X = df[FEATURE_COLS].copy()
    # candidates with no gateway/bank row get sentinel large values, not NaN,
    # so the model learns "this is a bad match" rather than crashing.
    X = X.fillna({"amt_delta_lg": 1e6, "amt_delta_gb": 1e6, "amt_ratio_lg": 0,
                   "date_delta_lg": 999, "date_delta_gb": 999, "utr_similarity": 0})
    return X.values
