"""전처리·분류 Pipeline의 학습, 평가, 저장 및 재로딩을 수행한다."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def build_model_pipeline() -> Pipeline:
    """전처리와 Logistic Regression을 하나의 Pipeline으로 만듭니다."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = LogisticRegression(
        max_iter=1_000,
        solver="liblinear",
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def train_evaluate_save_model(
    frame: pd.DataFrame,
    *,
    model_path: Path,
    metrics_path: Path,
    confusion_matrix_path: Path,
) -> dict[str, Any]:
    """Pipeline을 학습·예측·평가하고 joblib 파일로 저장합니다."""
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    required = set(feature_columns + [TARGET_COLUMN])
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(f"모델 필수 열이 없습니다: {sorted(missing)}")

    model_frame = frame.dropna(subset=[TARGET_COLUMN]).copy()
    target = (model_frame[TARGET_COLUMN] == ">50K").astype(int)

    # sklearn의 SimpleImputer가 안정적으로 처리하도록 pd.NA를 np.nan으로
    # 통일하고, 범주형 열은 object 자료형으로 전달합니다.
    features = model_frame[feature_columns].copy()
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].astype("object")
    features = features.where(features.notna(), np.nan)

    if target.nunique() != 2:
        raise ValueError("분류 모델 학습에는 두 개의 소득 클래스가 필요합니다.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    pipeline = build_model_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]

    metrics: dict[str, Any] = {
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    matrix = confusion_matrix(y_test, predictions)
    confusion_table = pd.DataFrame(
        matrix,
        index=["actual_<=50K", "actual_>50K"],
        columns=["predicted_<=50K", "predicted_>50K"],
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, model_path)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    confusion_table.to_csv(confusion_matrix_path)

    loaded_pipeline = joblib.load(model_path)
    before = predictions[:20]
    after = loaded_pipeline.predict(x_test.head(20))
    metrics["reload_prediction_match"] = bool(np.array_equal(before, after))

    # 재로딩 검증 결과를 포함하도록 JSON을 다시 저장합니다.
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics
