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
5. 다수 클래스 언더샘플링 규칙을 검증한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-05: undersample_majority 테스트를 추가함.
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
    undersample_majority,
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


# -----------------------------------------------------------------------------
# 5. 언더샘플링 검증
# -----------------------------------------------------------------------------
def make_imbalanced_xy() -> tuple[pd.DataFrame, pd.Series]:
    """다수 클래스 80행, 소수 클래스 20행의 불균형 학습 데이터를 만든다."""
    y = pd.Series([0] * 80 + [1] * 20, name="income")
    X = pd.DataFrame({"age": np.arange(100, dtype=float)}, index=y.index)
    return X, y


def test_undersample_balances_classes_one_to_one() -> None:
    """ratio=1.0 이 다수 클래스를 소수 클래스와 같은 개수로 줄이는지 검증한다."""
    X, y = make_imbalanced_xy()
    X_res, y_res = undersample_majority(X, y, ratio=1.0, verbose=False)

    counts = y_res.value_counts()
    assert counts[0] == 20 and counts[1] == 20
    # 소수 클래스는 한 행도 잃지 않아야 한다.
    assert (y_res == 1).sum() == (y == 1).sum()
    # X와 y의 행이 어긋나면 학습 자체가 무의미해지므로 정렬을 확인한다.
    assert len(X_res) == len(y_res)
    assert list(X_res.index) == list(y_res.index)


def test_undersample_keeps_partial_ratio() -> None:
    """ratio=2.0 이 다수 클래스를 소수 클래스의 2배만 남기는지 검증한다."""
    X, y = make_imbalanced_xy()
    _, y_res = undersample_majority(X, y, ratio=2.0, verbose=False)

    assert y_res.value_counts()[0] == 40


def test_undersample_is_reproducible_and_subsets_original() -> None:
    """같은 시드는 같은 표본을 만들고, 원본에 없는 행은 생기지 않아야 한다."""
    X, y = make_imbalanced_xy()
    _, first = undersample_majority(X, y, random_state=42, verbose=False)
    _, second = undersample_majority(X, y, random_state=42, verbose=False)

    assert sorted(first.index) == sorted(second.index)
    # 언더샘플링은 행을 덜어낼 뿐 새 행을 만들지 않는다(중복 생성 금지).
    assert set(first.index).issubset(set(y.index))
    assert first.index.is_unique


def test_undersample_rejects_invalid_input() -> None:
    """잘못된 ratio와 단일 클래스 입력이 명확한 예외로 거부되는지 검증한다."""
    X, y = make_imbalanced_xy()

    with pytest.raises(ValueError):
        undersample_majority(X, y, ratio=0.0, verbose=False)

    single_class = pd.Series([0] * 100, name="income", index=y.index)
    with pytest.raises(ValueError):
        undersample_majority(X, single_class, verbose=False)
