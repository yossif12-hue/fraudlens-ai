"""Training and scoring for demo financial-transaction risk triage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "amount",
    "hour",
    "distance_km",
    "country_mismatch",
    "card_present",
    "account_age_days",
    "velocity_1h",
    "past_chargebacks",
    "device_risk",
]
FEATURE_LABELS = {
    "amount": "Transaction amount",
    "hour": "Transaction hour",
    "distance_km": "Distance from usual location",
    "country_mismatch": "Country differs from profile",
    "card_present": "Card-present transaction",
    "account_age_days": "Account age",
    "velocity_1h": "Transactions in the last hour",
    "past_chargebacks": "Previous chargebacks",
    "device_risk": "Device risk score",
}


@dataclass
class RiskModels:
    classifier: Any
    anomaly: Any
    metrics: dict[str, float]


def normalize_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate columns and coerce finite numeric features into bounded ranges."""
    if frame.empty:
        raise ValueError("The CSV contains no transaction rows.")
    if len(frame) > 20_000:
        raise ValueError("Maximum upload is 20,000 transactions per analysis.")
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    data = frame.copy()
    for name in FEATURES:
        data[name] = pd.to_numeric(data[name], errors="coerce")
    if data[FEATURES].isna().any().any():
        raise ValueError("Feature columns must contain valid numeric values (no blanks or text).")
    data[FEATURES] = data[FEATURES].replace([np.inf, -np.inf], np.nan)
    if data[FEATURES].isna().any().any():
        raise ValueError("Feature columns must contain finite numeric values.")
    if (data["amount"] < 0).any() or (data["distance_km"] < 0).any():
        raise ValueError("Transaction amount and distance must be zero or greater.")
    if not data["hour"].between(0, 23).all():
        raise ValueError("hour must be an integer between 0 and 23.")
    if not np.equal(data["hour"], np.floor(data["hour"])).all():
        raise ValueError("hour must be an integer between 0 and 23.")
    if (
        not data["country_mismatch"].isin([0, 1]).all()
        or not data["card_present"].isin([0, 1]).all()
    ):
        raise ValueError("country_mismatch and card_present must be 0 or 1.")
    if (
        (data[["account_age_days", "velocity_1h", "past_chargebacks", "device_risk"]] < 0)
        .any()
        .any()
    ):
        raise ValueError("Account age, velocity, chargebacks, and device risk cannot be negative.")
    if (data["device_risk"] > 1).any():
        raise ValueError("device_risk must be between 0 and 1.")
    if "transaction_id" in data:
        normalized_ids = data["transaction_id"].map(
            lambda value: None if pd.isna(value) or not str(value).strip() else str(value).strip()
        )
        duplicate_mask = normalized_ids.notna() & normalized_ids.duplicated(keep=False)
        duplicate_ids = normalized_ids[duplicate_mask]
        if not duplicate_ids.empty:
            raise ValueError("transaction_id values must be unique when provided.")
    return data


def synthetic_training_data(n: int = 3_000, seed: int = 21) -> tuple[pd.DataFrame, np.ndarray]:
    """Deterministic educational data; not real bank data and not production training."""
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(3.3, 1.0, n).clip(1, 5000)
    hour = rng.integers(0, 24, n)
    distance = rng.exponential(80, n).clip(0, 2000)
    mismatch = rng.binomial(1, 0.035, n)
    card = rng.binomial(1, 0.81, n)
    age = rng.exponential(720, n).clip(0, 5000)
    velocity = rng.poisson(1.4, n).clip(0, 20)
    chargebacks = rng.poisson(0.08, n).clip(0, 5)
    device = rng.beta(1.2, 8, n)
    logit = (
        -4.0
        + 0.00075 * amount
        + 0.9 * mismatch
        + 0.0008 * distance
        + 0.36 * velocity
        + 0.9 * chargebacks
        + 2.8 * device
        + 0.75 * (hour < 5)
        + 0.35 * (card == 0)
        - 0.00045 * age
    )
    prob = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, prob)
    if y.sum() < 8:
        y[np.argsort(prob)[-12:]] = 1
    x = pd.DataFrame(
        {
            "amount": amount,
            "hour": hour,
            "distance_km": distance,
            "country_mismatch": mismatch,
            "card_present": card,
            "account_age_days": age,
            "velocity_1h": velocity,
            "past_chargebacks": chargebacks,
            "device_risk": device,
        }
    )
    return x, y


def train_models() -> RiskModels:
    x, y = synthetic_training_data()
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced", solver="liblinear", max_iter=1000, random_state=21
        ),
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x[FEATURES], y, test_size=0.25, random_state=21, stratify=y
    )
    clf.fit(x_train, y_train)
    iforest = IsolationForest(n_estimators=180, contamination="auto", random_state=21, n_jobs=-1)
    iforest.fit(x_train[FEATURES])
    proba = clf.predict_proba(x_test)[:, 1]
    labels = (proba >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_test, labels, average="binary", zero_division=0)
    return RiskModels(
        clf,
        iforest,
        {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "average_precision": float(average_precision_score(y_test, proba)),
            "fraud_rate": float(y.mean()),
            "training_rows": float(len(y_train)),
            "validation_rows": float(len(y_test)),
        },
    )


def _reasons(row: pd.Series, model: RiskModels) -> list[str]:
    scaler = model.classifier.named_steps["standardscaler"]
    clf = model.classifier.named_steps["logisticregression"]
    z = (row[FEATURES].to_numpy(dtype=float) - scaler.mean_) / scaler.scale_
    effects = z * clf.coef_[0]
    order = np.argsort(effects)[::-1]
    reasons = []
    for i in order:
        if effects[i] <= 0:
            continue
        field = FEATURES[i]
        value = row[field]
        readable = (
            f"{value:.0f}"
            if field in {"hour", "velocity_1h", "past_chargebacks", "account_age_days"}
            else f"{value:.2f}"
        )
        reasons.append(f"{FEATURE_LABELS[field]} contributed to model score (value: {readable}).")
        if len(reasons) == 3:
            break
    if not reasons:
        reasons.append("The supervised model score is elevated relative to its learned baseline.")
    return reasons


def score_transactions(
    frame: pd.DataFrame, model: RiskModels
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = normalize_transactions(frame)
    probabilities = model.classifier.predict_proba(data[FEATURES])[:, 1]
    anomaly_values = model.anomaly.decision_function(data[FEATURES])
    anomaly_flags = model.anomaly.predict(data[FEATURES]) == -1
    supplied_ids = (
        data["transaction_id"].tolist() if "transaction_id" in data else [None] * len(data)
    )
    normalized_ids = [
        None if pd.isna(value) or not str(value).strip() else str(value).strip()
        for value in supplied_ids
    ]
    used_ids = {value for value in normalized_ids if value is not None}
    ids: list[str] = []
    generated = 1
    for value in normalized_ids:
        if value is not None:
            ids.append(value)
            continue
        candidate = f"TX-GEN-{generated:05d}"
        while candidate in used_ids:
            generated += 1
            candidate = f"TX-GEN-{generated:05d}"
        ids.append(candidate)
        used_ids.add(candidate)
        generated += 1
    alerts: list[dict[str, Any]] = []
    for i, (_, row) in enumerate(data.iterrows()):
        prob = float(probabilities[i])
        anomaly = bool(anomaly_flags[i])
        label = "Review" if prob >= 0.65 or anomaly else ("Monitor" if prob >= 0.35 else "Normal")
        alerts.append(
            {
                "transaction_id": ids[i],
                "amount": float(row.amount),
                "hour": int(row.hour),
                "fraud_probability": round(prob, 4),
                "anomaly": anomaly,
                "anomaly_score": round(float(-anomaly_values[i]), 4),
                "risk_level": label,
                "reasons": _reasons(row, model)
                if label != "Normal"
                else ["No dominant risk driver was found by the demo model."],
                **{key: float(row[key]) for key in FEATURES},
            }
        )
    summary = {
        "total": len(alerts),
        "review": sum(x["risk_level"] == "Review" for x in alerts),
        "monitor": sum(x["risk_level"] == "Monitor" for x in alerts),
        "normal": sum(x["risk_level"] == "Normal" for x in alerts),
        "anomalies": sum(x["anomaly"] for x in alerts),
        "amount_under_review": round(
            sum(x["amount"] for x in alerts if x["risk_level"] == "Review"), 2
        ),
    }
    return alerts, summary
