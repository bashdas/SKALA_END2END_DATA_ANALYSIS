"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: 컬럼 정리, 결측 토큰 변환, 타깃 인코딩, 중복 제거 규칙을 검증한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): preprocessing 모듈 단위 테스트

[처리 흐름]
1. 테스트 의존성과 원본 형태의 합성 데이터를 준비한다.
2. 컬럼명과 문자열 정리 규칙을 검증한다.
3. 결측 토큰과 타깃 변환 규칙을 검증한다.
4. 통합 정제 결과를 검증한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 테스트 의존성 및 원본 형태 데이터 준비
# -----------------------------------------------------------------------------
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    clean_data,
    encode_target,
    replace_missing_token,
    strip_string_columns,
    to_snake_case,
)


def make_raw_frame() -> pd.DataFrame:
    """테스트용 원본 형태의 작은 DataFrame 을 만든다."""
    return pd.DataFrame(
        {
            "age": [39, 50, 39, 28],
            "workclass": [" State-gov", " ?", " State-gov", " Private"],
            "education-num": [13, 13, 13, 9],
            "hours-per-week": [40, 13, 40, 55],
            "native-country": [
                " United-States",
                " United-States",
                " United-States",
                " Cuba",
            ],
            "income": [" <=50K", " <=50K", " <=50K", " >50K"],
        }
    )


# -----------------------------------------------------------------------------
# 2. 컬럼명 및 문자열 정리 검증
# -----------------------------------------------------------------------------
def test_to_snake_case() -> None:
    """하이픈, 대문자, 주변 공백이 snake_case로 통일되는지 검증한다."""
    assert to_snake_case(["education-num", "Hours-Per-Week", " native-country "]) == [
        "education_num",
        "hours_per_week",
        "native_country",
    ]


def test_strip_string_columns() -> None:
    """문자열 컬럼의 주변 공백이 제거되는지 검증한다."""
    df = strip_string_columns(make_raw_frame())
    assert df["workclass"].iloc[0] == "State-gov"
    assert df["income"].iloc[3] == ">50K"


# -----------------------------------------------------------------------------
# 3. 결측 토큰 및 타깃 변환 검증
# -----------------------------------------------------------------------------
def test_replace_missing_token() -> None:
    """결측 토큰이 NaN으로 변환되고 원문 토큰이 남지 않는지 검증한다."""
    df = replace_missing_token(strip_string_columns(make_raw_frame()))
    assert df["workclass"].isna().sum() == 1
    assert not (df["workclass"] == "?").any()


def test_encode_target_maps_to_binary() -> None:
    """소득 문자열이 0과 1의 이진 타깃으로 변환되는지 검증한다."""
    df = encode_target(strip_string_columns(make_raw_frame()))
    assert set(df["income"].unique()) == {0, 1}
    assert df["income"].sum() == 1


def test_encode_target_rejects_unknown_value() -> None:
    """정의되지 않은 소득 값이 조용히 누락되지 않고 예외를 발생시키는지 검증한다."""
    df = strip_string_columns(make_raw_frame())
    df.loc[0, "income"] = "UNKNOWN"
    with pytest.raises(ValueError):
        encode_target(df)


# -----------------------------------------------------------------------------
# 4. 통합 정제 결과 검증
# -----------------------------------------------------------------------------
def test_clean_data_removes_duplicates_and_renames() -> None:
    """통합 정제 과정이 중복 제거, 컬럼명 변환, 타깃 인코딩을 함께 수행하는지 검증한다."""
    cleaned = clean_data(make_raw_frame(), verbose=False)

    # 중복 제거 결과를 단순 shape가 아니라 의도한 중복 행 기준으로 확인한다.
    assert len(cleaned) == 3
    assert "education_num" in cleaned.columns
    assert "education-num" not in cleaned.columns
    assert cleaned["income"].dtype == np.int8
    assert cleaned["workclass"].isna().sum() == 1
