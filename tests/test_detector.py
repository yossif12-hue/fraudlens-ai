import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.detector import FEATURES, normalize_transactions, score_transactions, train_models
from app.main import app, models


def valid_rows(n=3):
    return pd.DataFrame(
        {
            "transaction_id": [f"T-{i}" for i in range(n)],
            "amount": [42.0, 1200.0, 85.5][:n],
            "hour": [13, 2, 18][:n],
            "distance_km": [2, 800, 5][:n],
            "country_mismatch": [0, 1, 0][:n],
            "card_present": [1, 0, 1][:n],
            "account_age_days": [900, 10, 400][:n],
            "velocity_1h": [1, 7, 2][:n],
            "past_chargebacks": [0, 1, 0][:n],
            "device_risk": [0.05, 0.95, 0.1][:n],
        }
    )


def test_required_columns_and_bounds():
    frame = valid_rows()
    assert list(normalize_transactions(frame)[FEATURES].columns) == FEATURES
    with pytest.raises(ValueError, match="Missing required columns"):
        normalize_transactions(pd.DataFrame({"amount": [2]}))
    bad = frame.copy()
    bad.loc[0, "hour"] = 25
    with pytest.raises(ValueError, match="hour"):
        normalize_transactions(bad)
    for valid_hour in (0, 23):
        endpoint = frame.copy()
        endpoint.loc[0, "hour"] = valid_hour
        assert normalize_transactions(endpoint).loc[0, "hour"] == valid_hour
    bad = frame.copy()
    bad["hour"] = bad["hour"].astype(float)
    bad.loc[0, "hour"] = 1.5
    with pytest.raises(ValueError, match="integer"):
        normalize_transactions(bad)
    bad = frame.copy()
    bad.loc[0, "device_risk"] = 1.5
    with pytest.raises(ValueError, match="device_risk"):
        normalize_transactions(bad)


def test_blank_transaction_ids_get_unique_generated_ids():
    frame = valid_rows()
    frame["transaction_id"] = ["keep-me", None, "   "]
    alerts, _ = score_transactions(frame, models)
    ids = [alert["transaction_id"] for alert in alerts]
    assert ids[0] == "keep-me"
    assert len(set(ids)) == 3
    assert ids[1].startswith("TX-GEN-") and ids[2].startswith("TX-GEN-")


def test_generated_transaction_id_does_not_collide_with_supplied_id():
    frame = valid_rows(2)
    frame["transaction_id"] = ["TX-GEN-00001", None]
    alerts, _ = score_transactions(frame, models)
    assert len({alert["transaction_id"] for alert in alerts}) == 2


def test_duplicate_transaction_ids_are_rejected_after_trimming():
    frame = valid_rows(3)
    frame["transaction_id"] = ["same-id", " same-id ", None]
    with pytest.raises(ValueError, match="transaction_id values must be unique"):
        normalize_transactions(frame)


def test_scoring_returns_explanations_and_finite_outputs():
    alerts, summary = score_transactions(valid_rows(), models)
    assert len(alerts) == 3 and summary["total"] == 3
    assert all(0 <= x["fraud_probability"] <= 1 for x in alerts)
    assert all(x["risk_level"] in {"Review", "Monitor", "Normal"} for x in alerts)
    assert all(x["reasons"] for x in alerts)


def test_training_metrics_and_imbalance_aware_classifier():
    fitted = train_models()
    assert fitted.metrics["training_rows"] == 2250
    assert fitted.metrics["validation_rows"] == 750
    assert 0.01 < fitted.metrics["fraud_rate"] < 0.5
    assert fitted.classifier.named_steps["logisticregression"].class_weight == "balanced"
    assert fitted.metrics["average_precision"] > 0


def test_api_health_demo_and_csv_errors():
    client = TestClient(app)
    assert client.get("/api/health").json()["status"] == "ok"
    demo = client.get("/api/demo").json()
    assert demo["demo"] is True and demo["summary"]["total"] == 8
    bad = client.post("/api/analyze", files={"file": ("bad.csv", b"amount\n1\n", "text/csv")})
    assert bad.status_code == 400
    wrong = client.post("/api/analyze", files={"file": ("data.txt", b"x", "text/plain")})
    assert wrong.status_code == 400


def test_unexpected_analysis_error_is_generic_server_error(monkeypatch):
    from app import main

    def fail(*args, **kwargs):
        raise RuntimeError("private transaction details")

    monkeypatch.setattr(main, "score_transactions", fail)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/api/analyze",
        files={
            "file": ("transactions.csv", valid_rows(1).to_csv(index=False).encode(), "text/csv")
        },
    )
    assert response.status_code == 500
    assert "private transaction details" not in response.text
    assert "unexpected server error" in response.json()["detail"]


def test_api_csv_success_and_upload_size_limit():
    client = TestClient(app)
    csv = valid_rows(2).to_csv(index=False).encode()
    result = client.post("/api/analyze", files={"file": ("transactions.csv", csv, "text/csv")})
    assert result.status_code == 200
    assert result.json()["summary"]["total"] == 2
    too_big = client.post(
        "/api/analyze", files={"file": ("large.csv", b"x" * (8_000_001), "text/csv")}
    )
    assert too_big.status_code == 413
