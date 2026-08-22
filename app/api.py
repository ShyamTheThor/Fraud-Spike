"""
Thin API layer around the two detection layers, so this is a system a
merchant's checkout could actually call — not just a notebook.

Run locally (after `pip install fastapi uvicorn joblib`):
    uvicorn app.api:app --reload --port 8000

Endpoints:
    POST /score          -> score one transaction, get decision + explanation
    GET  /alerts          -> current spike alerts (from outputs/spike_alerts.csv)
    GET  /health           -> liveness check

This intentionally has no "auto-block" endpoint. It scores and explains;
whether to hold, review, or release a transaction is left to the merchant's
own policy layer. That boundary is the "defense-only, bounded" line from
the buildathon bar — this service cannot take a punitive action on its own.
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

OUT_DIR = Path(__file__).parent.parent / "outputs"
MODEL_PATH = OUT_DIR / "model.joblib"
FEATURE_COLS = [f"V{i+1}" for i in range(10)] + ["Amount"]

app = FastAPI(title="Fraud Spike Detector API", version="0.1.0")


class Transaction(BaseModel):
    merchant_id: int
    amount: float
    features: dict[str, float] = Field(
        ..., description="V1..V10 engineered features, e.g. {'V1': 0.4, 'V2': -1.2, ...}"
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/score")
def score_transaction(txn: Transaction):
    if not MODEL_PATH.exists():
        return {"error": "Model not found. Run `python run_pipeline.py` first and "
                          "add `joblib.dump(clf, outputs/model.joblib)` to train_classifier.py."}

    clf = joblib.load(MODEL_PATH)
    row = {**txn.features, "Amount": txn.amount}
    X = pd.DataFrame([row])[FEATURE_COLS]
    score = float(clf.predict_proba(X)[0, 1])

    with open(OUT_DIR / "classifier_results.json") as f:
        import json
        threshold = json.load(f)["chosen_threshold"]

    decision = "review" if score >= threshold else "allow"
    return {
        "merchant_id": txn.merchant_id,
        "fraud_score": round(score, 4),
        "threshold": threshold,
        "decision": decision,
        "note": "This is a review flag, not an automatic block. A human or "
                "the merchant's own policy makes the final call.",
    }


@app.get("/alerts")
def get_alerts():
    alerts_path = OUT_DIR / "spike_alerts.csv"
    if not alerts_path.exists():
        return {"alerts": []}
    df = pd.read_csv(alerts_path)
    return {"alerts": df.to_dict(orient="records")}
