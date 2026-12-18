from __future__ import annotations

import logging
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .detector import RiskModels, score_transactions, train_models

BASE = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)
app = FastAPI(
    title="FraudLens AI", description="Explainable fraud-risk triage demo", version="1.0.0"
)
models: RiskModels = train_models()
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "FraudLens AI",
        "model": "balanced logistic regression + Isolation Forest",
        "data_storage": "none",
    }


@lru_cache(maxsize=1)
def _demo_payload() -> dict:
    rows = [
        {
            "transaction_id": "TX-84021",
            "amount": 2480.00,
            "hour": 2,
            "distance_km": 884,
            "country_mismatch": 1,
            "card_present": 0,
            "account_age_days": 14,
            "velocity_1h": 6,
            "past_chargebacks": 1,
            "device_risk": 0.94,
        },
        {
            "transaction_id": "TX-84022",
            "amount": 42.80,
            "hour": 13,
            "distance_km": 3,
            "country_mismatch": 0,
            "card_present": 1,
            "account_age_days": 812,
            "velocity_1h": 1,
            "past_chargebacks": 0,
            "device_risk": 0.08,
        },
        {
            "transaction_id": "TX-84023",
            "amount": 710.25,
            "hour": 4,
            "distance_km": 340,
            "country_mismatch": 0,
            "card_present": 0,
            "account_age_days": 65,
            "velocity_1h": 4,
            "past_chargebacks": 0,
            "device_risk": 0.72,
        },
        {
            "transaction_id": "TX-84024",
            "amount": 18.40,
            "hour": 18,
            "distance_km": 1,
            "country_mismatch": 0,
            "card_present": 1,
            "account_age_days": 1400,
            "velocity_1h": 1,
            "past_chargebacks": 0,
            "device_risk": 0.03,
        },
        {
            "transaction_id": "TX-84025",
            "amount": 1900.00,
            "hour": 1,
            "distance_km": 655,
            "country_mismatch": 1,
            "card_present": 0,
            "account_age_days": 22,
            "velocity_1h": 5,
            "past_chargebacks": 2,
            "device_risk": 0.88,
        },
        {
            "transaction_id": "TX-84026",
            "amount": 95.75,
            "hour": 16,
            "distance_km": 8,
            "country_mismatch": 0,
            "card_present": 1,
            "account_age_days": 364,
            "velocity_1h": 2,
            "past_chargebacks": 0,
            "device_risk": 0.12,
        },
        {
            "transaction_id": "TX-84027",
            "amount": 540.00,
            "hour": 3,
            "distance_km": 221,
            "country_mismatch": 0,
            "card_present": 0,
            "account_age_days": 75,
            "velocity_1h": 7,
            "past_chargebacks": 1,
            "device_risk": 0.80,
        },
        {
            "transaction_id": "TX-84028",
            "amount": 22.15,
            "hour": 11,
            "distance_km": 2,
            "country_mismatch": 0,
            "card_present": 1,
            "account_age_days": 990,
            "velocity_1h": 1,
            "past_chargebacks": 0,
            "device_risk": 0.06,
        },
    ]
    alerts, summary = score_transactions(pd.DataFrame(rows), models)
    return {"alerts": alerts, "summary": summary, "model_metrics": models.metrics, "demo": True}


@app.get("/api/demo")
def demo():
    return _demo_payload()


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):  # noqa: B008
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(400, "Upload a .csv file.")
    raw = await file.read(8_000_001)
    if len(raw) > 8_000_000:
        raise HTTPException(413, "CSV files are limited to 8 MB.")
    if not raw:
        raise HTTPException(400, "The selected CSV is empty.")
    try:
        frame = pd.read_csv(BytesIO(raw))
        alerts, summary = score_transactions(frame, models)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("Unexpected CSV analysis failure (%s)", type(exc).__name__)
        raise HTTPException(
            500, "The CSV could not be analyzed because of an unexpected server error."
        ) from None
    return {"alerts": alerts, "summary": summary, "model_metrics": models.metrics, "demo": False}
