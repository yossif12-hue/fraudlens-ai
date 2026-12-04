import pandas as pd
import pytest
from fastapi.testclient import TestClient
from app.detector import FEATURES, normalize_transactions, score_transactions, train_models
from app.main import app, models


def valid_rows(n=3):
    return pd.DataFrame({"transaction_id":[f"T-{i}" for i in range(n)],"amount":[42.0,1200.0,85.5][:n],"hour":[13,2,18][:n],"distance_km":[2,800,5][:n],"country_mismatch":[0,1,0][:n],"card_present":[1,0,1][:n],"account_age_days":[900,10,400][:n],"velocity_1h":[1,7,2][:n],"past_chargebacks":[0,1,0][:n],"device_risk":[.05,.95,.1][:n]})


def test_required_columns_and_bounds():
    frame=valid_rows()
    assert list(normalize_transactions(frame)[FEATURES].columns)==FEATURES
    with pytest.raises(ValueError,match="Missing required columns"):
        normalize_transactions(pd.DataFrame({"amount":[2]}))
    bad=frame.copy();bad.loc[0,"hour"]=25
    with pytest.raises(ValueError,match="hour"):
        normalize_transactions(bad)
    bad=frame.copy();bad.loc[0,"device_risk"]=1.5
    with pytest.raises(ValueError,match="device_risk"):
        normalize_transactions(bad)


def test_scoring_returns_explanations_and_finite_outputs():
    alerts,summary=score_transactions(valid_rows(),models)
    assert len(alerts)==3 and summary["total"]==3
    assert all(0<=x["fraud_probability"]<=1 for x in alerts)
    assert all(x["risk_level"] in {"Review","Monitor","Normal"} for x in alerts)
    assert all(x["reasons"] for x in alerts)


def test_training_metrics_and_imbalance_aware_classifier():
    fitted=train_models()
    assert fitted.metrics["training_rows"]==2250
    assert fitted.metrics["validation_rows"]==750
    assert .01<fitted.metrics["fraud_rate"]<.5
    assert fitted.classifier.named_steps["logisticregression"].class_weight=="balanced"
    assert fitted.metrics["average_precision"]>0


def test_api_health_demo_and_csv_errors():
    client=TestClient(app)
    assert client.get("/api/health").json()["status"]=="ok"
    demo=client.get("/api/demo").json()
    assert demo["demo"] is True and demo["summary"]["total"]==8
    bad=client.post("/api/analyze",files={"file":("bad.csv",b"amount\n1\n","text/csv")})
    assert bad.status_code==400
    wrong=client.post("/api/analyze",files={"file":("data.txt",b"x","text/plain")})
    assert wrong.status_code==400


def test_api_csv_success_and_upload_size_limit():
    client=TestClient(app)
    csv=valid_rows(2).to_csv(index=False).encode()
    result=client.post("/api/analyze",files={"file":("transactions.csv",csv,"text/csv")})
    assert result.status_code==200
    assert result.json()["summary"]["total"]==2
    too_big=client.post("/api/analyze",files={"file":("large.csv",b"x"*(8_000_001),"text/csv")})
    assert too_big.status_code==413
