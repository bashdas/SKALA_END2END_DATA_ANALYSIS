"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: 평균 차이 검정과 카이제곱 검정의 효과 크기 반환 규칙을 검증한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): statistics 모듈 단위 테스트

[처리 흐름]
1. 테스트 의존성과 대상 함수를 불러온다.
2. Welch t-test 결과에 Cohen's d가 포함되는지 검증한다.
3. 카이제곱 검정 결과에 Cramér's V가 포함되는지 검증한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-06: 민감 변수 검증에 쓰는 이진 범주 카이제곱 케이스를 추가함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 테스트 의존성 및 대상 함수
# -----------------------------------------------------------------------------
from __future__ import annotations

import pandas as pd

from src.statistics import chi_square_independence, independent_ttest


# -----------------------------------------------------------------------------
# 2. Welch t-test 효과 크기 검증
# -----------------------------------------------------------------------------
def test_independent_ttest_returns_effect_size() -> None:
    """고소득 집단 평균이 더 큰 표본에서 양의 평균 차이와 Cohen's d가 반환되는지 검증한다."""
    df = pd.DataFrame(
        {
            "income": [0, 0, 0, 1, 1, 1],
            "hours_per_week": [35, 40, 45, 45, 50, 55],
        }
    )
    result = independent_ttest(df)
    assert "cohens_d" in result
    assert result["mean_difference"] > 0


# -----------------------------------------------------------------------------
# 3. 카이제곱 검정 효과 크기 검증
# -----------------------------------------------------------------------------
def test_chi_square_returns_cramers_v() -> None:
    """카이제곱 검정 결과의 Cramér's V가 유효한 효과 크기 범위에 있는지 검증한다."""
    df = pd.DataFrame(
        {
            "education": ["A", "A", "A", "B", "B", "B", "B", "B"],
            "income": [0, 0, 1, 0, 1, 1, 1, 1],
        }
    )
    result = chi_square_independence(df)
    assert "cramers_v" in result
    assert 0.0 <= float(result["cramers_v"]) <= 1.0


def test_chi_square_accepts_binary_category_column() -> None:
    """민감 변수 검증에 쓰는 이진 범주 컬럼도 같은 방식으로 처리되는지 검증한다."""
    df = pd.DataFrame(
        {
            "sex": ["Male", "Male", "Male", "Male", "Female", "Female", "Female", "Female"],
            "income": [1, 1, 1, 0, 0, 0, 0, 1],
        }
    )
    result = chi_square_independence(df, category_column="sex")

    # 2 x 2 분할표이므로 자유도는 1이고, 반환 키 구조는 education 검정과 같아야 한다.
    assert result["category_column"] == "sex"
    assert result["degrees_of_freedom"] == 1
    assert 0.0 <= float(result["cramers_v"]) <= 1.0
