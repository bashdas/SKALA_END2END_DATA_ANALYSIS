"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: EDA와 비교 모델에 사용할 해석 가능한 파생변수를 생성한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 분석용 파생변수 생성 모듈

[처리 흐름]
1. 연령과 근로시간 구간 기준을 정의한다.
2. 입력 데이터를 복사하여 네 개의 분석용 파생변수를 추가한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 파생변수 구간 기준
# -----------------------------------------------------------------------------
from __future__ import annotations

import pandas as pd

AGE_BINS: list[float] = [16, 25, 35, 45, 55, 65, float("inf")]
AGE_LABELS: list[str] = ["17-25", "26-35", "36-45", "46-55", "56-65", "66+"]

WORK_HOURS_BINS: list[float] = [0, 34, 40, 49, 59, float("inf")]
WORK_HOURS_LABELS: list[str] = [
    "34시간 이하",
    "35-40시간",
    "41-49시간",
    "50-59시간",
    "60시간 이상",
]


# -----------------------------------------------------------------------------
# 2. 분석용 파생변수 생성
# -----------------------------------------------------------------------------
def add_analysis_features(df: pd.DataFrame) -> pd.DataFrame:
    """분석용 파생변수 네 개를 추가한 복사본을 반환한다.

    생성 변수:
        age_group: 연령 구간
        work_hours_group: 주당 근로시간 구간
        has_capital_gain: capital_gain이 0보다 크면 1
        has_capital_loss: capital_loss가 0보다 크면 1

    Args:
        df: 정제된 Adult DataFrame.

    Returns:
        원본을 변경하지 않고 네 개의 파생변수가 추가된 새로운 DataFrame이다.
    """
    required = {"age", "hours_per_week", "capital_gain", "capital_loss"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"파생변수 생성에 필요한 컬럼이 없습니다: {sorted(missing)}")

    out = df.copy()
    out["age_group"] = pd.cut(
        out["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    )
    out["work_hours_group"] = pd.cut(
        out["hours_per_week"],
        bins=WORK_HOURS_BINS,
        labels=WORK_HOURS_LABELS,
        include_lowest=True,
    )
    out["has_capital_gain"] = (out["capital_gain"] > 0).astype("int8")
    out["has_capital_loss"] = (out["capital_loss"] > 0).astype("int8")
    return out
