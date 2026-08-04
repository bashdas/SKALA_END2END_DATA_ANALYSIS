"""모델링 함수 단위 테스트 (작은 합성 데이터로 빠르게 검증)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.config import FEATURE_SETS, RANDOM_STATE
from src.modeling import (
    build_model,
    build_pipeline,
    build_preprocessor,
    evaluate_model,
    save_pipeline,
    verify_saved_pipeline,
)

NUMERIC = ["age", "education_num"]
CATEGORICAL = ["workclass"]


@pytest.fixture
def toy_data() -> tuple[pd.DataFrame, pd.Series]:
    """결측치와 범주형이 섞인 작은 학습용 데이터."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = 200
    X = pd.DataFrame(
        {
            "age": rng.integers(20, 60, n).astype(float),
            "education_num": rng.integers(1, 16, n).astype(float),
            "workclass": rng.choice(["Private", "State-gov", None], n),
        }
    )
    X.loc[:10, "age"] = np.nan  # 수치형 결측치도 섞는다
    y = pd.Series((X["education_num"].fillna(9) > 9).astype(int), name="income")
    return X, y


def test_feature_sets_exclude_expected_columns() -> None:
    """Feature Set 정의가 의도대로 되어 있는지 확인한다."""
    a = FEATURE_SETS["A_full"]
    b = FEATURE_SETS["B_no_sensitive"]

    all_a = a["numeric"] + a["categorical"]
    all_b = b["numeric"] + b["categorical"]

    # education 은 education_num 과 중복이므로 양쪽 모두에서 제외
    assert "education" not in all_a and "education" not in all_b
    assert "education_num" in all_a and "education_num" in all_b

    # B 는 민감 변수와 조사 가중치를 제외
    assert {"race", "sex", "fnlwgt"}.issubset(set(all_a))
    assert not {"race", "sex", "fnlwgt"} & set(all_b)


def test_preprocessor_handles_missing_and_unknown_categories(toy_data) -> None:
    """결측치 대치와 처음 보는 범주 처리(handle_unknown='ignore')를 확인한다."""
    X, _ = toy_data
    pre = build_preprocessor(NUMERIC, CATEGORICAL)
    pre.fit(X)

    unseen = pd.DataFrame(
        {"age": [np.nan], "education_num": [10.0], "workclass": ["Never-seen"]}
    )
    transformed = pre.transform(unseen)
    # ColumnTransformer 는 밀도에 따라 dense 배열 또는 sparse 행렬을 돌려준다
    dense = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert dense.shape[0] == 1
    # 결측치가 대치되었으므로 NaN 이 남아 있으면 안 된다
    assert not np.isnan(dense).any()


def test_build_model_rejects_unknown_name() -> None:
    with pytest.raises(ValueError):
        build_model("xgboost")


def test_pipeline_trains_and_predicts(toy_data) -> None:
    X, y = toy_data
    pipeline = build_pipeline(NUMERIC, CATEGORICAL, "logistic_regression")
    pipeline.fit(X, y)

    assert isinstance(pipeline, Pipeline)
    preds = pipeline.predict(X)
    assert set(np.unique(preds)).issubset({0, 1})
    assert len(preds) == len(X)


def test_evaluate_model_returns_expected_keys(toy_data) -> None:
    X, y = toy_data
    pipeline = build_pipeline(NUMERIC, CATEGORICAL, "logistic_regression")
    pipeline.fit(X, y)

    metrics = evaluate_model(pipeline, X, y, "toy", verbose=False)
    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    ]:
        assert key in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_save_and_reload_pipeline(toy_data, tmp_path) -> None:
    """joblib 저장 -> 재로딩 -> 예측이 동일한 결과를 내는지 확인한다."""
    X, y = toy_data
    pipeline = build_pipeline(NUMERIC, CATEGORICAL, "logistic_regression")
    pipeline.fit(X, y)

    path = tmp_path / "toy_pipeline.joblib"
    save_pipeline(pipeline, path)
    assert path.exists()

    assert verify_saved_pipeline(path, X, y, n_samples=3) is True

    import joblib

    reloaded = joblib.load(path)
    np.testing.assert_array_equal(pipeline.predict(X), reloaded.predict(X))
