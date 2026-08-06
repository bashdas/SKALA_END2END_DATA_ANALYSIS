"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: 분석용 파생변수 생성 규칙과 원본 불변성을 검증한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): features 모듈 단위 테스트

[처리 흐름]
1. 테스트 의존성과 대상 함수를 불러온다.
2. 파생변수 값과 입력 DataFrame 불변성을 검증한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-06: net_capital·marital_group 파생변수 검증을 추가함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 테스트 의존성 및 대상 함수
# -----------------------------------------------------------------------------
from __future__ import annotations

import pandas as pd
import pytest

from src.features import MARITAL_GROUP_DEFAULT, add_analysis_features


# -----------------------------------------------------------------------------
# 2. 파생변수 생성 규칙 검증
# -----------------------------------------------------------------------------
def test_add_analysis_features_creates_expected_columns() -> None:
    """경계값 입력에서 여섯 개 파생변수가 예상 범주와 값을 생성하는지 검증한다."""
    df = pd.DataFrame(
        {
            "age": [25, 36, 66],
            "hours_per_week": [34, 41, 60],
            "capital_gain": [0, 1000, 0],
            "capital_loss": [0, 0, 500],
            "marital_status": ["Never-married", "Married-civ-spouse", "Widowed"],
        }
    )

    result = add_analysis_features(df)

    assert result["age_group"].astype(str).tolist() == ["17-25", "36-45", "66+"]
    assert result["work_hours_group"].astype(str).tolist() == [
        "34시간 이하",
        "41-49시간",
        "60시간 이상",
    ]
    assert result["has_capital_gain"].tolist() == [0, 1, 0]
    assert result["has_capital_loss"].tolist() == [0, 0, 1]
    # 순액은 이득에서 손실을 뺀 값이므로 손실만 있는 행은 음수가 되어야 한다.
    assert result["net_capital"].tolist() == [0, 1000, -500]
    assert result["marital_group"].tolist() == [
        "never_married",
        "married",
        "previously_married",
    ]


def test_marital_group_maps_unknown_value_to_default() -> None:
    """매핑에 없는 혼인상태 표기가 기본값으로 처리되는지 검증한다."""
    df = pd.DataFrame(
        {
            "age": [30, 40],
            "hours_per_week": [40, 40],
            "capital_gain": [0, 0],
            "capital_loss": [0, 0],
            "marital_status": ["Married-AF-spouse", "Unknown-status"],
        }
    )

    result = add_analysis_features(df)

    assert result["marital_group"].tolist() == ["married", MARITAL_GROUP_DEFAULT]


def test_add_analysis_features_requires_marital_status() -> None:
    """혼인상태 컬럼이 없으면 명확한 예외로 알려주는지 검증한다."""
    df = pd.DataFrame(
        {
            "age": [30],
            "hours_per_week": [40],
            "capital_gain": [0],
            "capital_loss": [0],
        }
    )
    with pytest.raises(KeyError):
        add_analysis_features(df)


def test_add_analysis_features_does_not_mutate_input() -> None:
    """파생변수 생성 함수가 입력 DataFrame을 직접 수정하지 않는지 검증한다."""
    df = pd.DataFrame(
        {
            "age": [30],
            "hours_per_week": [40],
            "capital_gain": [0],
            "capital_loss": [0],
            "marital_status": ["Divorced"],
        }
    )
    _ = add_analysis_features(df)
    assert "age_group" not in df.columns
    assert "net_capital" not in df.columns
    assert "marital_group" not in df.columns
