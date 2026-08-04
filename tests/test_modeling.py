"""작은 데이터로 sklearn Pipeline의 fit·predict를 검증합니다."""

import pandas as pd

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.modeling import build_model_pipeline


def test_pipeline_can_fit_and_predict():
    rows = []
    for index in range(20):
        high_income = index >= 10
        row = {
            "age": 25 + index,
            "fnlwgt": 100_000 + index * 1_000,
            "education-num": 9 + (index % 5),
            "capital-gain": 5_000 if high_income else 0,
            "capital-loss": 0,
            "hours-per-week": 50 if high_income else 35,
            "workclass": "Private",
            "education": "Bachelors" if high_income else "HS-grad",
            "marital-status": "Married" if high_income else "Single",
            "occupation": "Exec-managerial" if high_income else "Sales",
            "relationship": "Husband" if high_income else "Not-in-family",
            "race": "White",
            "sex": "Male" if index % 2 == 0 else "Female",
            "native-country": "United-States",
        }
        rows.append(row)

    frame = pd.DataFrame(rows)
    features = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    target = pd.Series([0] * 10 + [1] * 10)

    pipeline = build_model_pipeline()
    pipeline.fit(features, target)
    predictions = pipeline.predict(features.head(3))

    assert len(predictions) == 3
    assert set(predictions).issubset({0, 1})
