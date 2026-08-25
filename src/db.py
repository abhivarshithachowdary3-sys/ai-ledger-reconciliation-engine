import sqlite3
import json
import math
import datetime as dt

DB_PATH = "data/ledgermatch.db"


def _clean_nans(obj):
    """pandas' DataFrame(list_of_dicts).to_dict() silently turns None into
    float('nan') for object columns that mix None with strings. Standard JSON
    (and FastAPI's response encoder) rejects NaN, so scrub it back to None
    recursively before it ever reaches json.dumps."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean_nans(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nans(v) for v in obj]
    return obj


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS batches (
        batch_id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT, summary_json TEXT
    );
    CREATE TABLE IF NOT EXISTS results (
        batch_id INTEGER, order_id TEXT, record_json TEXT
    );
    CREATE TABLE IF NOT EXISTS audit_log (
        batch_id INTEGER, order_id TEXT, timestamp TEXT, message TEXT
    );
    CREATE TABLE IF NOT EXISTS orphans (
        batch_id INTEGER, record_json TEXT
    );
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id INTEGER, order_id TEXT,
        analyst_label TEXT, note TEXT, created_at TEXT
    );
    """)
    conn.commit()
    conn.close()


def save_batch(summary, results_df, audit_log, orphans):
    conn = get_conn()
    cur = conn.execute("INSERT INTO batches (created_at, summary_json) VALUES (?, ?)",
                        (dt.datetime.utcnow().isoformat(), json.dumps(summary)))
    batch_id = cur.lastrowid
    conn.executemany(
        "INSERT INTO results (batch_id, order_id, record_json) VALUES (?, ?, ?)",
        [(batch_id, r["order_id"], json.dumps(_clean_nans(r)))
         for r in results_df.to_dict(orient="records")],
    )
    conn.executemany(
        "INSERT INTO audit_log (batch_id, order_id, timestamp, message) VALUES (?, ?, ?, ?)",
        [(batch_id, a["order_id"], a["timestamp"], a["message"]) for a in audit_log],
    )
    conn.executemany(
        "INSERT INTO orphans (batch_id, record_json) VALUES (?, ?)",
        [(batch_id, json.dumps(o)) for o in orphans],
    )
    conn.commit()
    conn.close()
    return batch_id


def get_latest_batch_id():
    conn = get_conn()
    row = conn.execute("SELECT MAX(batch_id) as mx FROM batches").fetchone()
    conn.close()
    return row["mx"]


def get_batch(batch_id):
    conn = get_conn()
    summary = conn.execute("SELECT summary_json FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
    results = conn.execute("SELECT record_json FROM results WHERE batch_id=?", (batch_id,)).fetchall()
    audit = conn.execute("SELECT order_id, timestamp, message FROM audit_log WHERE batch_id=?",
                          (batch_id,)).fetchall()
    orphans = conn.execute("SELECT record_json FROM orphans WHERE batch_id=?", (batch_id,)).fetchall()
    conn.close()
    if summary is None:
        return None
    return {
        "summary": json.loads(summary["summary_json"]),
        "results": [json.loads(r["record_json"]) for r in results],
        "audit_log": [dict(a) for a in audit],
        "orphans": [json.loads(o["record_json"]) for o in orphans],
    }


def save_feedback(batch_id, order_id, analyst_label, note):
    conn = get_conn()
    conn.execute(
        "INSERT INTO feedback (batch_id, order_id, analyst_label, note, created_at) VALUES (?, ?, ?, ?, ?)",
        (batch_id, order_id, analyst_label, note, dt.datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


def get_all_feedback():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM feedback ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]
