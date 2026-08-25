"""
LedgerMatch synthetic data generator.

Produces three linked, imperfect data sources exactly like a real merchant
reconciliation cycle:
  1. merchant_ledger.csv     -- internal order records (source of truth intent)
  2. gateway_settlement.csv  -- what the payment gateway says it settled
  3. bank_statement.csv      -- what actually landed in the bank account

Every mismatch type is injected deliberately and logged to ground_truth.csv,
so downstream matching/classification can be scored with real precision/recall
instead of eyeballed. This is the thing most reconciliation demos skip.

Mismatch taxonomy (each order gets exactly one):
  clean               - amounts/dates/ids line up across all 3 sources
  gateway_fee          - gateway settles amount minus a platform fee
  timing_lag            - bank credit lands T+1/T+2 after gateway settlement
  partial_settlement    - gateway settles in two tranches
  duplicate_utr          - same UTR appears twice in bank statement (bank-side glitch)
  missing_in_gateway   - order exists in ledger + bank, absent from gateway file
  missing_in_bank        - order exists in ledger + gateway, bank credit hasn't landed
  rounding_error         - paise-level rounding difference
  refund_reversal        - a refund partially reverses the original settlement
  novel_anomaly           - a structurally unseen pattern (e.g. amount inflated by a
                           currency-conversion-looking multiplier). NOT given to the
                           supervised classifier's training set on purpose -- this is
                           what the unsupervised anomaly radar (Isolation Forest) has
                           to catch on its own, with zero labeled examples to learn from.
"""

import random
import string
import uuid
from datetime import datetime, timedelta

import pandas as pd

random.seed(42)

MISMATCH_TYPES = [
    "clean", "clean", "clean", "clean",  # majority clean, like real life
    "gateway_fee", "gateway_fee",
    "timing_lag", "timing_lag",
    "partial_settlement",
    "duplicate_utr",
    "missing_in_gateway",
    "missing_in_bank",
    "rounding_error",
    "refund_reversal",
    "novel_anomaly",
]

MERCHANTS = ["Kirana Express", "UrbanThreads", "PixelCraft Studio", "FreshCart",
             "BoltRide Rentals", "PaperTrail Books"]


def _order_id():
    return "ORD" + "".join(random.choices(string.digits, k=8))


def _utr():
    return "UTR" + "".join(random.choices(string.ascii_uppercase + string.digits, k=10))


def generate(n_orders: int = 300, out_dir: str = "data"):
    base_date = datetime(2026, 8, 1)

    ledger_rows, gateway_rows, bank_rows, truth_rows = [], [], [], []

    for i in range(n_orders):
        oid = _order_id()
        amount = round(random.uniform(150, 45000), 2)
        order_date = base_date + timedelta(days=random.randint(0, 20))
        merchant = random.choice(MERCHANTS)
        utr = _utr()
        mismatch = random.choice(MISMATCH_TYPES)

        ledger_rows.append({
            "order_id": oid, "amount": amount, "date": order_date.date().isoformat(),
            "merchant": merchant, "utr_ref": utr,
        })

        if mismatch == "clean":
            gateway_rows.append({"order_id": oid, "settled_amount": amount,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            bank_rows.append({"utr_ref": utr, "credited_amount": amount,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant}"})
            truth_rows.append(_truth(oid, "clean", "match", amount, amount))

        elif mismatch == "gateway_fee":
            fee_pct = random.choice([0.02, 0.0177, 0.025])
            settled = round(amount * (1 - fee_pct), 2)
            gateway_rows.append({"order_id": oid, "settled_amount": settled,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            bank_rows.append({"utr_ref": utr, "credited_amount": settled,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant}"})
            truth_rows.append(_truth(oid, "gateway_fee", "match_with_fee", amount, settled))

        elif mismatch == "timing_lag":
            lag = random.choice([1, 2])
            credit_date = order_date + timedelta(days=lag)
            gateway_rows.append({"order_id": oid, "settled_amount": amount,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            bank_rows.append({"utr_ref": utr, "credited_amount": amount,
                               "credit_date": credit_date.date().isoformat(), "narration": f"NEFT {merchant}"})
            truth_rows.append(_truth(oid, "timing_lag", "match_delayed", amount, amount))

        elif mismatch == "partial_settlement":
            split1 = round(amount * 0.6, 2)
            split2 = round(amount - split1, 2)
            utr2 = _utr()
            gateway_rows.append({"order_id": oid, "settled_amount": split1,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            gateway_rows.append({"order_id": oid, "settled_amount": split2,
                                  "settlement_date": (order_date + timedelta(days=1)).date().isoformat(), "utr_ref": utr2})
            bank_rows.append({"utr_ref": utr, "credited_amount": split1,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant}"})
            bank_rows.append({"utr_ref": utr2, "credited_amount": split2,
                               "credit_date": (order_date + timedelta(days=1)).date().isoformat(), "narration": f"NEFT {merchant}"})
            truth_rows.append(_truth(oid, "partial_settlement", "exception", amount, split1 + split2))

        elif mismatch == "duplicate_utr":
            gateway_rows.append({"order_id": oid, "settled_amount": amount,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            bank_rows.append({"utr_ref": utr, "credited_amount": amount,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant}"})
            bank_rows.append({"utr_ref": utr, "credited_amount": amount,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant} DUP"})
            truth_rows.append(_truth(oid, "duplicate_utr", "exception", amount, amount * 2))

        elif mismatch == "missing_in_gateway":
            bank_rows.append({"utr_ref": utr, "credited_amount": amount,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant}"})
            truth_rows.append(_truth(oid, "missing_in_gateway", "exception", amount, amount))

        elif mismatch == "missing_in_bank":
            gateway_rows.append({"order_id": oid, "settled_amount": amount,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            truth_rows.append(_truth(oid, "missing_in_bank", "exception", amount, 0))

        elif mismatch == "rounding_error":
            settled = amount + random.choice([-0.5, -0.25, 0.25, 0.5])
            settled = round(settled, 2)
            gateway_rows.append({"order_id": oid, "settled_amount": settled,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            bank_rows.append({"utr_ref": utr, "credited_amount": settled,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant}"})
            truth_rows.append(_truth(oid, "rounding_error", "match_with_rounding", amount, settled))

        elif mismatch == "refund_reversal":
            refund = round(amount * random.uniform(0.1, 0.4), 2)
            net = round(amount - refund, 2)
            gateway_rows.append({"order_id": oid, "settled_amount": amount,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            bank_rows.append({"utr_ref": utr, "credited_amount": net,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant} REFUND ADJ"})
            truth_rows.append(_truth(oid, "refund_reversal", "exception", amount, net))

        elif mismatch == "novel_anomaly":
            # deliberately NOT a hand-crafted "typical" exception -- simulates an
            # unseen pattern (e.g. a currency-conversion-shaped inflation) that no
            # supervised class was trained on.
            weird = round(amount * random.uniform(1.3, 1.9), 2)
            gateway_rows.append({"order_id": oid, "settled_amount": weird,
                                  "settlement_date": order_date.date().isoformat(), "utr_ref": utr})
            bank_rows.append({"utr_ref": utr, "credited_amount": weird,
                               "credit_date": order_date.date().isoformat(), "narration": f"NEFT {merchant} FX?"})
            truth_rows.append(_truth(oid, "novel_anomaly", "exception", amount, weird))

    ledger_df = pd.DataFrame(ledger_rows)
    gateway_df = pd.DataFrame(gateway_rows)
    bank_df = pd.DataFrame(bank_rows)
    truth_df = pd.DataFrame(truth_rows)

    ledger_df.to_csv(f"{out_dir}/merchant_ledger.csv", index=False)
    gateway_df.to_csv(f"{out_dir}/gateway_settlement.csv", index=False)
    bank_df.to_csv(f"{out_dir}/bank_statement.csv", index=False)
    truth_df.to_csv(f"{out_dir}/ground_truth.csv", index=False)

    print(f"Generated {len(ledger_df)} orders -> {len(gateway_df)} gateway rows, "
          f"{len(bank_df)} bank rows. Mismatch mix:")
    print(truth_df["mismatch_type"].value_counts())
    return ledger_df, gateway_df, bank_df, truth_df


def _truth(order_id, mismatch_type, resolution, ledger_amt, settled_amt):
    return {
        "order_id": order_id, "mismatch_type": mismatch_type,
        "resolution": resolution, "ledger_amount": ledger_amt,
        "final_amount": settled_amt,
    }


if __name__ == "__main__":
    generate()
