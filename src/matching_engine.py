"""
LedgerMatch core engine.

The differentiator: gateway<->bank linking is NOT greedy nearest-match (the
approach almost every reconciliation script uses, including "sort by date and
zip"). It's framed as a bipartite optimal assignment problem, solved with
scipy's Hungarian algorithm (linear_sum_assignment), over a cost matrix built
from a learned "probability this pair is a genuine settlement leg" score.

Why this matters in practice: when a bank statement has a duplicate credit
(same UTR, same amount, same date -- a real bank-side glitch pattern), a
greedy matcher will happily pair the gateway row with WHICHEVER duplicate it
sees first, silently hiding the extra credit. Because the assignment is
solved under a cardinality constraint (each bank row used at most once, each
gateway row used at most once), the genuinely duplicate leftover row cannot
be absorbed -- it falls out as an unassigned "orphan credit", which is exactly
the signal a finance controller needs to see.

Order-level reconciliation then aggregates the assigned legs back to the
ledger, classifies the outcome, and anything that doesn't fit a known pattern
gets a second look from an unsupervised anomaly model that was never shown a
single labeled example of it.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from rapidfuzz import fuzz

PAIR_FEATURE_COLS = ["amt_delta", "date_delta", "utr_similarity", "amt_ratio"]
ORDER_FEATURE_COLS = [
    "pct_delta", "abs_delta", "n_gateway_rows", "n_bank_rows",
    "max_date_delta_lg", "max_date_delta_gb", "has_orphan_credit",
    "missing_gateway", "missing_bank",
]


def _block_candidates(gateway: pd.DataFrame, bank: pd.DataFrame):
    """Blocking step: only pairs sharing a UTR (exact or close) or a similar
    amount+date are considered candidates. Standard entity-resolution
    practice -- avoids scoring every gateway row against every bank row."""
    pairs = []
    for gi, g in gateway.iterrows():
        for bi, b in bank.iterrows():
            utr_sim = fuzz.ratio(str(g["utr_ref"]), str(b["utr_ref"])) / 100.0
            amt_close = abs(g["settled_amount"] - b["credited_amount"]) <= max(50, 0.1 * g["settled_amount"])
            if utr_sim >= 0.5 or amt_close:
                date_delta = abs((pd.to_datetime(b["credit_date"]) - pd.to_datetime(g["settlement_date"])).days)
                if date_delta > 10:
                    continue
                pairs.append({
                    "gw_idx": gi, "bank_idx": bi,
                    "amt_delta": abs(g["settled_amount"] - b["credited_amount"]),
                    "amt_ratio": b["credited_amount"] / g["settled_amount"] if g["settled_amount"] else 0,
                    "date_delta": date_delta,
                    "utr_similarity": utr_sim,
                })
    return pd.DataFrame(pairs)


def assign_gateway_to_bank(gateway: pd.DataFrame, bank: pd.DataFrame, pair_cost_model=None):
    """Returns (assignments_df, orphan_gateway_idxs, orphan_bank_idxs)."""
    cand = _block_candidates(gateway, bank)
    if cand.empty:
        return pd.DataFrame(columns=["gw_idx", "bank_idx"]), list(gateway.index), list(bank.index)

    if pair_cost_model is not None:
        X = cand[PAIR_FEATURE_COLS].values
        prob_valid = pair_cost_model.predict_proba(X)[:, 1]
    else:
        # rule-based fallback cost if no model is trained yet
        prob_valid = 1 / (1 + cand["amt_delta"] / 100 + cand["date_delta"] + (1 - cand["utr_similarity"]))
    cand["cost"] = 1 - prob_valid

    gw_ids = list(gateway.index)
    bank_ids = list(bank.index)
    gw_pos = {gid: i for i, gid in enumerate(gw_ids)}
    bank_pos = {bid: i for i, bid in enumerate(bank_ids)}

    n = max(len(gw_ids), len(bank_ids))
    BIG = 1e4
    cost_matrix = np.full((n, n), BIG)
    for _, row in cand.iterrows():
        i = gw_pos[row["gw_idx"]]
        j = bank_pos[row["bank_idx"]]
        cost_matrix[i, j] = row["cost"]

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    assignments = []
    used_gw, used_bank = set(), set()
    for i, j in zip(row_ind, col_ind):
        if i < len(gw_ids) and j < len(bank_ids) and cost_matrix[i, j] < BIG:
            assignments.append({"gw_idx": gw_ids[i], "bank_idx": bank_ids[j], "cost": cost_matrix[i, j]})
            used_gw.add(gw_ids[i])
            used_bank.add(bank_ids[j])

    orphan_gw = [g for g in gw_ids if g not in used_gw]
    orphan_bank = [b for b in bank_ids if b not in used_bank]
    return pd.DataFrame(assignments), orphan_gw, orphan_bank


def build_order_features(ledger: pd.DataFrame, gateway: pd.DataFrame, bank: pd.DataFrame,
                          assignments: pd.DataFrame, orphan_bank_idxs: list) -> pd.DataFrame:
    """Aggregate assigned gateway<->bank legs back up to the order level."""
    gw_to_bank_amt = {}
    gw_to_bank_date_delta = {}
    for _, a in assignments.iterrows():
        b = bank.loc[a["bank_idx"]]
        g = gateway.loc[a["gw_idx"]]
        gw_to_bank_amt[a["gw_idx"]] = b["credited_amount"]
        gw_to_bank_date_delta[a["gw_idx"]] = abs(
            (pd.to_datetime(b["credit_date"]) - pd.to_datetime(g["settlement_date"])).days)

    orphan_bank_utrs = set(bank.loc[orphan_bank_idxs, "utr_ref"]) if orphan_bank_idxs else set()

    rows = []
    gw_by_order = gateway.groupby("order_id")
    for _, l in ledger.iterrows():
        oid = l["order_id"]
        if oid not in gw_by_order.groups:
            rows.append({
                "order_id": oid, "ledger_amount": l["amount"], "total_settled": 0.0,
                "total_credited": 0.0, "n_gateway_rows": 0, "n_bank_rows": 0,
                "max_date_delta_lg": 999, "max_date_delta_gb": 0,
                "has_orphan_credit": l["utr_ref"] in orphan_bank_utrs,
                "missing_gateway": True, "missing_bank": False,
            })
            continue

        g_rows = gw_by_order.get_group(oid)
        total_settled = g_rows["settled_amount"].sum()
        credited_amts = [gw_to_bank_amt.get(gi, 0.0) for gi in g_rows.index]
        total_credited = sum(credited_amts)
        n_bank_matched = sum(1 for a in credited_amts if a > 0)
        date_delta_lg = [abs((pd.to_datetime(g["settlement_date"]) - pd.to_datetime(l["date"])).days)
                          for _, g in g_rows.iterrows()]
        date_delta_gb = [gw_to_bank_date_delta.get(gi, 0) for gi in g_rows.index]

        rows.append({
            "order_id": oid, "ledger_amount": l["amount"], "total_settled": total_settled,
            "total_credited": total_credited, "n_gateway_rows": len(g_rows),
            "n_bank_rows": n_bank_matched,
            "max_date_delta_lg": max(date_delta_lg) if date_delta_lg else 999,
            "max_date_delta_gb": max(date_delta_gb) if date_delta_gb else 0,
            "has_orphan_credit": l["utr_ref"] in orphan_bank_utrs,
            "missing_gateway": False, "missing_bank": n_bank_matched == 0,
        })

    df = pd.DataFrame(rows)
    df["abs_delta"] = (df["ledger_amount"] - df["total_credited"]).abs()
    df["pct_delta"] = df["abs_delta"] / df["ledger_amount"].replace(0, np.nan)
    df["pct_delta"] = df["pct_delta"].fillna(1.0)
    return df
