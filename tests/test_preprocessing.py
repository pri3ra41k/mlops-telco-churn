import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data import (
    RAW_CAT_FEATURES,
    RAW_NUM_FEATURES,
    add_features,
    drop_incomplete_rows,
    prepare_raw,
    save_splits,
    split_dataset,
)
from src.train import build_pipeline, evaluate_model


def make_sample_df(rows: int = 24) -> pd.DataFrame:
    data = []
    for i in range(rows):
        churn = i % 2
        data.append(
            {
                "gender": "Female" if i % 3 else "Male",
                "SeniorCitizen": int(churn),
                "Partner": "No" if churn else "Yes",
                "Dependents": "No",
                "tenure": 3 + (i % 5) if churn else 40 + (i % 20),
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if churn else "DSL",
                "OnlineSecurity": "No" if churn else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No" if churn else "Yes",
                "StreamingTV": "Yes" if churn else "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if churn else "Two year",
                "PaperlessBilling": "Yes" if churn else "No",
                "PaymentMethod": "Electronic check" if churn else "Mailed check",
                "MonthlyCharges": 90.0 if churn else 55.0 + i,
                "TotalCharges": None if i == 0 else (300.0 if churn else 2500.0 + i * 10),
                "Churn": churn,
            }
        )
    return pd.DataFrame(data)


def test_prepare_raw():
    raw = pd.DataFrame(
        {
            "customerID": ["a", "b", "b"],
            "tenure": [0, 5, 5],
            "TotalCharges": [" ", "100.5", "100.5"],
            "Churn": ["No", "Yes", "Yes"],
        }
    )
    out = prepare_raw(raw)

    assert "customerID" not in out.columns
    assert len(out) == 2
    assert pd.isna(out.loc[0, "TotalCharges"])
    assert out.loc[1, "TotalCharges"] == 100.5
    assert list(out["Churn"]) == [0, 1]


def test_add_features():
    df = make_sample_df(4)
    original_cols = list(df.columns)
    result = add_features(df)

    assert list(df.columns) == original_cols
    assert {"n_services", "avg_monthly_spend", "is_new_customer"}.issubset(result.columns)
    # i=1: churn, tenure=4, Total=300, услуги: PhoneService + StreamingTV + интернет
    assert result.loc[1, "n_services"] == 3
    assert np.isclose(result.loc[1, "avg_monthly_spend"], 300.0 / 4)
    assert result.loc[1, "is_new_customer"] == 1
    assert result.loc[2, "is_new_customer"] == 0


def test_drop_incomplete_rows():
    df = make_sample_df(4)
    cleaned = drop_incomplete_rows(df)
    assert len(cleaned) == 3
    assert cleaned["TotalCharges"].notna().all()


def test_split_dataset_and_save(tmp_path):
    df = make_sample_df(40)

    train, val, test = split_dataset(df, "Churn", test_size=0.2, val_size=0.25, random_state=42)
    assert len(train) + len(val) + len(test) == 40
    assert len(test) == 8
    assert len(val) == 8

    checksums = save_splits(train, val, test, tmp_path)
    assert set(checksums.keys()) == {"train.csv", "val.csv", "test.csv"}
    assert all(len(v) == 64 for v in checksums.values())


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_pipeline_and_evaluate(version):
    df = make_sample_df(30)
    raw_cols = RAW_NUM_FEATURES + RAW_CAT_FEATURES
    x_df = df[raw_cols]
    y = df["Churn"]

    params = {"max_iter": 10, "min_samples_leaf": 2}
    pipeline = build_pipeline("hgb", version, params, 42)
    pipeline.fit(x_df, y)

    proba = pipeline.predict_proba(x_df)
    assert proba.shape == (30, 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))

    metrics = evaluate_model(pipeline, x_df, y)
    assert set(metrics.keys()) == {"roc_auc", "pr_auc", "f1", "precision", "recall"}
    assert metrics["roc_auc"] >= 0.5


def test_load_config_and_missing_file():
    cfg = load_config("configs/config.yaml")
    assert cfg.train.target_col == "Churn"
    assert 0.0 < cfg.inference.threshold < 1.0

    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")
