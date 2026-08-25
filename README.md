# LedgerMatch
### An optimal-assignment reconciliation engine with a self-learning anomaly radar
Built for Razorpay AI Builder Internship 2026 — Track 4: AI Finance Controller

---

## The problem

Every settlement cycle, a merchant's finance team has to line up three things that
should agree but rarely do perfectly:

1. **The internal order ledger** — what the business thinks it sold
2. **The payment gateway's settlement file** — what the gateway says it settled, minus fees
3. **The bank statement** — what actually landed in the account

The mismatches between these three are not random noise. They follow real, recurring
patterns — gateway fees, T+1/T+2 settlement lag, partial settlements split across
tranches, duplicate bank entries, refund reversals, rounding differences — and today,
a human finds and explains each one by eye, in a spreadsheet, every cycle.

Razorpay's own framing of this track is the sharpest way to say it:
**verification capacity, not generation speed, is the bottleneck.** The hard part was
never producing a report. It's trusting that the numbers in it actually tie out, and
knowing exactly why the ones that don't, don't.

## What LedgerMatch does differently

Most reconciliation tools — and most hackathon reconciliation demos — greedily zip
gateway rows to bank rows: sort by date, walk down the list, pair whatever's next.
That approach has a real, silent failure mode: **if a bank statement has a duplicate
credit (a genuine bank-side glitch pattern), a greedy matcher pairs the gateway row
with whichever duplicate it sees first and never surfaces the extra money.**

LedgerMatch instead treats gateway↔bank linking as a **global optimal assignment
problem**, solved with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`)
over a cost matrix built from a GradientBoosting-learned "is this a genuine settlement
leg" probability. Because the assignment is solved under a hard cardinality constraint
— each bank row used at most once, each gateway row used at most once — a duplicate
credit *cannot* be absorbed. It falls out as an **orphan credit**, exactly the signal
a controller needs and exactly what greedy matching hides.

On top of that:

- **A dual exception-intelligence layer.** A supervised classifier names *known*
  exception types (partial settlement, duplicate UTR, missing leg, refund reversal…)
  with a confidence score. An **Isolation Forest anomaly radar**, trained only on
  clean-looking matches and never shown a single labeled example of an unusual
  pattern, independently flags anything structurally novel. In evaluation it caught
  **12 out of 12** injected "never-seen-before" anomalies with zero labels — the
  system's answer to "what happens when a pattern nobody anticipated shows up."
- **SHAP-explained decisions.** Every exception ships with the top factors that
  actually drove the classification, in plain language — not a black-box label.
- **A grounded settlement Q&A agent.** Hybrid TF-IDF + BM25 retrieval over the
  batch's own records, with direct order-ID lookup and summary-stat answers for
  aggregate questions. It never invents a number that isn't in the batch — the
  one thing you cannot afford from an AI in front of a finance team.
- **An audit trail and active-learning loop.** Every automated decision is logged
  with its reasoning and timestamp. Analysts can confirm or flag a classification;
  that feedback is stored for the next retrain cycle instead of evaporating.

## Architecture

```
┌─────────────────┐   ┌──────────────────┐   ┌────────────────┐
│ merchant_ledger  │   │ gateway_settlement│   │ bank_statement │
└────────┬─────────┘   └────────┬─────────┘   └────────┬───────┘
         │                      │                       │
         │              ┌───────▼───────┐        ┌──────▼──────┐
         │              │   Blocking +   │        │             │
         │              │  pair_model    │◄───────┤  candidate  │
         │              │ (GradBoost)    │        │  generation │
         │              └───────┬────────┘        └─────────────┘
         │                      │ cost matrix
         │              ┌───────▼────────┐
         │              │ Hungarian       │
         │              │ optimal         │──► orphan credits
         │              │ assignment      │
         │              └───────┬─────────┘
         │                      │ assigned legs
         └──────────────►┌──────▼─────────┐
                          │ Order-level     │
                          │ feature build   │
                          └──────┬──────────┘
                    ┌────────────┼─────────────┐
             ┌──────▼─────┐┌─────▼──────┐┌──────▼───────┐
             │auto_resolve││  subtype   ││  anomaly     │
             │  model     ││  classifier││  radar       │
             │(GradBoost) ││(GradBoost) ││(IsolationF.) │
             └──────┬─────┘└─────┬──────┘└──────┬───────┘
                    │            │              │
                    └─────►  Final resolution ◄─┘
                          + SHAP explanation
                          + audit trail
                                │
                    ┌───────────┼────────────┐
             ┌──────▼─────┐         ┌────────▼────────┐
             │  FastAPI    │◄───────►│  Grounded Q&A   │
             │  + SQLite   │         │  (TF-IDF+BM25)  │
             └──────┬──────┘         └─────────────────┘
                    │
             ┌──────▼──────┐
             │  Dashboard  │
             └─────────────┘
```

## Measured results (synthetic batch, 300 orders, honest ground truth)

The synthetic mix is deliberately harsher than real merchant traffic —
**44% of orders carry an injected mismatch** (real settlement traffic is far
cleaner) — specifically to stress-test precision rather than show an inflated
match rate.

| Model | Metric | Score |
|---|---|---|
| Pair matcher (gateway↔bank leg) | Precision / Recall / F1 | 1.00 / 1.00 / 1.00 |
| Auto-resolve classifier | Precision / Recall / F1 | 0.93 / 1.00 / 0.97 |
| Exception subtype classifier | Macro F1 | 0.95 |
| Anomaly radar | Novel patterns caught, zero labels | 12 / 12 |

Batch-level: **60.7% auto-matched**, 112 exceptions correctly routed by type,
6 flagged as genuinely novel, 26 orphan credits surfaced that a greedy matcher
would have hidden.

Run `src/train.py` yourself — the exceptions list is printed honestly, not
cherry-picked.

## Project layout

```
ledgermatch/
├── app.py                  # FastAPI service
├── src/
│   ├── synthetic_data.py   # 3-source data generator with labeled ground truth
│   ├── features.py         # candidate pair feature engineering
│   ├── matching_engine.py  # blocking + Hungarian optimal assignment
│   ├── train.py             # trains + evaluates all 4 models
│   ├── pipeline.py          # end-to-end batch runner
│   ├── explain.py           # SHAP exception explainer
│   ├── qa_agent.py          # grounded hybrid-retrieval Q&A
│   └── db.py                # SQLite persistence + feedback store
├── static/index.html        # dashboard (vanilla JS, no build step)
├── data/                    # generated CSVs + ground truth + sqlite db
├── models/                  # trained model artifacts + metrics.json
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python src/synthetic_data.py     # generate a batch
python src/train.py              # train + evaluate all models
uvicorn app:app --reload --port 8811
# open http://localhost:8811
```

Optional: set `GROQ_API_KEY` to let the Q&A agent phrase answers through an
LLM (still strictly grounded in retrieved context) instead of the built-in
deterministic templates — the system is fully functional without it.

## What's next (honest scope for a 13-day build)

- Real settlement file format ingestion (Razorpay's actual settlement CSV schema)
- Multi-currency support in the cost function
- Scheduled batch runs instead of on-demand
- Auto-retraining from accumulated analyst feedback (the storage layer for
  this already exists — `src/db.py`'s `feedback` table — the retrain trigger
  is the remaining piece)
