"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: Feature Set, 전처리기, 모델 Pipeline, 저장·재로딩 동작을 검증한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): modeling 모듈 단위 테스트

[처리 흐름]
1. 테스트 의존성, 공통 컬럼, 합성 데이터 fixture를 준비한다.
2. Feature Set과 전처리 규칙을 검증한다.
3. 모델 생성, 학습, 평가 결과를 검증한다.
4. Pipeline 저장과 재로딩 후 예측 일치 여부를 검증한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 테스트 의존성 및 합성 데이터 준비
# -----------------------------------------------------------------------------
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
    # SimpleImputer가 실제로 수치형 결측을 처리하는지 확인할 수 있도록 일부 값을 비운다.
    X.loc[:10, "age"] = np.nan
    y = pd.Series((X["education_num"].fillna(9) > 9).astype(int), name="income")
    return X, y


# -----------------------------------------------------------------------------
# 2. Feature Set 및 전처리 규칙 검증
# -----------------------------------------------------------------------------
def test_feature_sets_exclude_expected_columns() -> None:
    """Feature Set 정의가 의도대로 되어 있는지 확인한다."""
    a = FEATURE_SETS["A_full"]
    b = FEATURE_SETS["B_no_sensitive"]
    c = FEATURE_SETS["C_engineered"]

    all_a = a["numeric"] + a["categorical"]
    all_b = b["numeric"] + b["categorical"]
    all_c = c["numeric"] + c["categorical"]

    # 동일한 학력 정보가 이중 투입되어 해석이 불명확해지는 상황을 방지한다.
    assert "education" not in all_a and "education" not in all_b
    assert "education_num" in all_a and "education_num" in all_b

    # 기본 모델이 민감 변수와 조사 가중치 없이도 동작하는지 설정 수준에서 보장한다.
    assert {"race", "sex", "fnlwgt"}.issubset(set(all_a))
    assert not {"race", "sex", "fnlwgt"} & set(all_b)

    # 파생변수 실험 범위를 자본활동 여부 두 개로 제한해 비교 목적을 명확히 한다.
    assert set(all_c) == set(all_b) | {"has_capital_gain", "has_capital_loss"}


def test_preprocessor_handles_missing_and_unknown_categories(toy_data) -> None:
    """결측치 대치와 처음 보는 범주 처리(handle_unknown='ignore')를 확인한다."""
    X, _ = toy_data
    pre = build_preprocessor(NUMERIC, CATEGORICAL)
    pre.fit(X)

    unseen = pd.DataFrame(
        {"age": [np.nan], "education_num": [10.0], "workclass": ["Never-seen"]}
    )
    transformed = pre.transform(unseen)
    # sklearn 버전과 범주 수에 따라 반환 형식이 달라져도 동일한 검증을 수행하도록 배열로 통일한다.
    dense = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert dense.shape[0] == 1
    # 전처리 완료 데이터에 NaN이 남으면 후속 분류기가 실패하므로 이를 명시적으로 확인한다.
    assert not np.isnan(dense).any()


# -----------------------------------------------------------------------------
# 3. 모델 생성, 학습 및 평가 검증
# -----------------------------------------------------------------------------
def test_build_model_rejects_unknown_name() -> None:
    """지원 목록에 없는 모델 이름이 명확한 예외로 거부되는지 검증한다."""
    with pytest.raises(ValueError):
        build_model("xgboost")


def test_pipeline_trains_and_predicts(toy_data) -> None:
    """전처리와 LogisticRegression Pipeline이 학습 후 이진 예측을 반환하는지 검증한다."""
    X, y = toy_data
    pipeline = build_pipeline(NUMERIC, CATEGORICAL, "logistic_regression")
    pipeline.fit(X, y)

    assert isinstance(pipeline, Pipeline)
    preds = pipeline.predict(X)
    assert set(np.unique(preds)).issubset({0, 1})
    assert len(preds) == len(X)


def test_evaluate_model_returns_expected_keys(toy_data) -> None:
    """모델 평가 결과가 필수 분류 지표와 혼동행렬을 포함하는지 검증한다."""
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


# -----------------------------------------------------------------------------
# 4. Pipeline 저장 및 재로딩 검증
# -----------------------------------------------------------------------------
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
