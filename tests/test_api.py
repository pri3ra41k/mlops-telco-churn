import joblib
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import PredictResponse
from src.data import RAW_CAT_FEATURES, RAW_NUM_FEATURES
from src.train import build_pipeline
from tests.test_preprocessing import make_sample_df

VALID_PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 430.2,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    df = make_sample_df(30)
    raw_cols = RAW_NUM_FEATURES + RAW_CAT_FEATURES
    pipeline = build_pipeline("hgb", "v2", {"max_iter": 10, "min_samples_leaf": 2}, 42)
    pipeline.fit(df[raw_cols], df["Churn"])

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipeline, model_path)

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("MODEL_VERSION", "test-v1")

    with TestClient(app) as test_client:
        yield test_client


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "test-v1",
    }


def test_predict_ok(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["model_version"] == "test-v1"


def test_predict_response_schema_and_stateless(client):
    first = client.post("/predict", json=VALID_PAYLOAD)
    second = client.post("/predict", json=VALID_PAYLOAD)
    assert first.status_code == 200
    assert second.status_code == 200

    parsed = PredictResponse.model_validate(first.json())
    assert parsed.model_version == "test-v1"
    assert first.json() == second.json()


def test_predict_invalid_input(client):
    bad_payload = {
        "tenure": -5,
        "MonthlyCharges": -10,
        "Contract": "Forever",
    }
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
    assert "detail" in response.json()


def test_predict_missing_total_charges(client):
    payload = {**VALID_PAYLOAD, "TotalCharges": None}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    PredictResponse.model_validate(response.json())
