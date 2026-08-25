import sys
import os
import json
sys.path.insert(0, "src")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from synthetic_data import generate as generate_synthetic
from pipeline import run_batch
from explain import ExceptionExplainer
from qa_agent import ReconciliationQA
import db as dbmod
from matching_engine import ORDER_FEATURE_COLS

app = FastAPI(title="LedgerMatch API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

dbmod.init_db()
_qa_cache = {}


class FeedbackIn(BaseModel):
    order_id: str
    analyst_label: str
    note: str = ""


class QAIn(BaseModel):
    query: str
    batch_id: int | None = None


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/run-batch")
def run_new_batch(n_orders: int = 300):
    ledger, gateway, bank, truth = generate_synthetic(n_orders=n_orders, out_dir="data")
    results_df, orphans, audit_log, summary = run_batch(ledger, gateway, bank)
    batch_id = dbmod.save_batch(summary, results_df, audit_log, orphans)
    _qa_cache.pop(batch_id, None)
    return {"batch_id": batch_id, "summary": summary}


@app.get("/api/batch/latest")
def latest_batch():
    batch_id = dbmod.get_latest_batch_id()
    if batch_id is None:
        raise HTTPException(404, "No batches run yet. POST /api/run-batch first.")
    return {"batch_id": batch_id, **dbmod.get_batch(batch_id)}


@app.get("/api/batch/{batch_id}")
def get_batch(batch_id: int):
    data = dbmod.get_batch(batch_id)
    if data is None:
        raise HTTPException(404, "Batch not found")
    return {"batch_id": batch_id, **data}


@app.get("/api/exception/{order_id}/explain")
def explain_exception(order_id: str, batch_id: int | None = None):
    bid = batch_id or dbmod.get_latest_batch_id()
    data = dbmod.get_batch(bid)
    if data is None:
        raise HTTPException(404, "Batch not found")
    rec = next((r for r in data["results"] if r["order_id"] == order_id), None)
    if rec is None:
        raise HTTPException(404, "Order not found in this batch")
    if rec["status"] == "matched":
        return {"order_id": order_id, "message": "This order was auto-matched; no exception to explain."}

    background = pd.DataFrame([r["features"] for r in data["results"] if "features" in r])
    explainer = ExceptionExplainer(background=background)
    result = explainer.explain(rec["features"])
    result["order_id"] = order_id
    return result


@app.post("/api/qa")
def qa(payload: QAIn):
    bid = payload.batch_id or dbmod.get_latest_batch_id()
    if bid is None:
        raise HTTPException(404, "No batches run yet.")
    if bid not in _qa_cache:
        data = dbmod.get_batch(bid)
        results_df = pd.DataFrame(data["results"])
        _qa_cache[bid] = ReconciliationQA(results_df, data["audit_log"], data["orphans"], data["summary"])
    return _qa_cache[bid].answer(payload.query)


@app.post("/api/feedback")
def feedback(payload: FeedbackIn):
    bid = dbmod.get_latest_batch_id()
    if bid is None:
        raise HTTPException(404, "No batches run yet.")
    dbmod.save_feedback(bid, payload.order_id, payload.analyst_label, payload.note)
    return {"status": "saved", "note": "Feedback stored for the next active-learning retrain cycle."}


@app.get("/api/feedback")
def list_feedback():
    return dbmod.get_all_feedback()


@app.get("/api/metrics")
def metrics():
    if not os.path.exists("models/metrics.json"):
        raise HTTPException(404, "No trained model metrics found. Run src/train.py first.")
    with open("models/metrics.json") as f:
        return json.load(f)


app.mount("/", StaticFiles(directory="static", html=True), name="static")
