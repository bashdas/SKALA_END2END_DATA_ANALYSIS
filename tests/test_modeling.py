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
- 2026-08-06: 재편된 Feature Set과 HistGradientBoosting 검증으로 갱신함.
- 2026-08-06: 최종 Feature Set(A_full / B_final)과 저장 모델 검증으로 갱신함.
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

from src.config import (
    DEFAULT_FEATURE_SET,
    DEFAULT_MODEL,
    FEATURE_SETS,
    RANDOM_STATE,
)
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


def _columns_of(feature_set_name: str) -> set[str]:
    """Feature Set 의 수치형·범주형 컬럼을 하나의 집합으로 합친다."""
    features = FEATURE_SETS[feature_set_name]
    return set(features["numeric"]) | set(features["categorical"])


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
def test_feature_sets_are_the_final_two() -> None:
    """실험 종료 후 최종 Feature Set 두 개만 남아 있는지 확인한다."""
    assert set(FEATURE_SETS) == {"A_full", "B_final"}


def test_feature_sets_exclude_expected_columns() -> None:
    """Feature Set 정의가 의도대로 되어 있는지 확인한다."""
    all_a = _columns_of("A_full")
    all_b = _columns_of("B_final")

    # 동일한 학력 정보가 이중 투입되어 해석이 불명확해지는 상황을 방지한다.
    assert "education" not in all_a and "education" not in all_b
    assert "education_num" in all_a and "education_num" in all_b

    # 최종 모델이 민감 변수와 조사 가중치 없이도 동작하는지 설정 수준에서 보장한다.
    assert {"race", "sex", "fnlwgt"}.issubset(all_a)
    assert not {"race", "sex", "fnlwgt"} & all_b

    # 자본 파생변수는 EDA 근거용이므로 모델 Feature Set 에는 들어가지 않는다.
    for name in FEATURE_SETS:
        assert not {
            "has_capital_gain",
            "has_capital_loss",
            "net_capital",
        } & _columns_of(name)

    # 최종 저장 구성이 실제로 정의되어 있어야 main.py 의 모델 저장 단계가 성립한다.
    assert DEFAULT_FEATURE_SET in FEATURE_SETS


def test_final_feature_set_uses_marital_group_only() -> None:
    """B_final이 marital_group만 쓰고 원본 marital_status는 빼는지 확인한다."""
    columns = _columns_of("B_final")

    # 같은 정보를 One-Hot 으로 이중 투입하면 공선성이 생기므로 원본은 제외해야 한다.
    assert "marital_group" in columns
    assert "marital_status" not in columns

    # 자본 변수는 원본을 그대로 사용한다.
    assert {"capital_gain", "capital_loss"}.issubset(columns)


def test_full_feature_set_keeps_original_marital_status() -> None:
    """A_full이 격차 설명을 위해 원본 marital_status를 유지하는지 확인한다."""
    columns = _columns_of("A_full")

    # 두 Feature Set 의 marital 표현이 다른 것은 의도된 설계다.
    assert "marital_status" in columns
    assert "marital_group" not in columns


def test_default_model_is_supported(toy_data) -> None:
    """최종 저장 모델 이름이 실제로 학습 가능한 조합인지 확인한다."""
    X, y = toy_data
    pipeline = build_pipeline(NUMERIC, CATEGORICAL, DEFAULT_MODEL)
    pipeline.fit(X, y)

    assert set(np.unique(pipeline.predict(X))).issubset({0, 1})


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


def test_hist_gradient_boosting_pipeline_receives_dense_input(toy_data) -> None:
    """HistGradientBoosting Pipeline이 sparse 입력 오류 없이 학습되는지 검증한다."""
    X, y = toy_data
    pipeline = build_pipeline(NUMERIC, CATEGORICAL, "hist_gradient_boosting")
    pipeline.fit(X, y)

    # 이 모델은 sparse 입력을 받지 못하므로 전처리 결과가 밀집 배열이어야 한다.
    transformed = pipeline.named_steps["preprocessor"].transform(X)
    assert not hasattr(transformed, "toarray")
    assert set(np.unique(pipeline.predict(X))).issubset({0, 1})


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
