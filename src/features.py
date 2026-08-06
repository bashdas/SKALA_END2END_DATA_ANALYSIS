"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: EDA와 비교 모델에 사용할 해석 가능한 파생변수를 생성한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 분석용 파생변수 생성 모듈

[처리 흐름]
1. 연령·근로시간 구간 기준과 혼인상태 매핑 기준을 정의한다.
2. 입력 데이터를 복사하여 여섯 개의 분석용 파생변수를 추가한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-06: net_capital 과 marital_group 파생변수를 추가함.
- 2026-08-06: 제출본 정리. net_capital 은 검증 근거용으로만 남기고 모델에서 제외함.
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

# 원본 marital_status 는 7개 범주로 나뉘어 One-Hot 차원이 불필요하게 커지고,
# 배우자 유무라는 해석 축이 흩어진다. 아래 3개 범주로 묶어 해석과 차원을 함께 정리한다.
MARITAL_GROUP_MAP: dict[str, str] = {
    "Married-civ-spouse": "married",
    "Married-AF-spouse": "married",
    "Married-spouse-absent": "married",
    "Divorced": "previously_married",
    "Separated": "previously_married",
    "Widowed": "previously_married",
    "Never-married": "never_married",
}

# 매핑에 없는 값과 결측은 미혼으로 처리한다. Adult 원본에는 위 7개 범주만 존재하므로
# 이 기본값은 예상치 못한 표기가 들어와도 파이프라인이 멈추지 않게 하는 방어값이다.
MARITAL_GROUP_DEFAULT: str = "never_married"


# -----------------------------------------------------------------------------
# 2. 분석용 파생변수 생성
# -----------------------------------------------------------------------------
def add_analysis_features(df: pd.DataFrame) -> pd.DataFrame:
    """분석용 파생변수 여섯 개를 추가한 복사본을 반환한다.

    생성 변수:
        age_group: 연령 구간 (EDA 전용)
        work_hours_group: 주당 근로시간 구간 (EDA 전용)
        has_capital_gain: capital_gain이 0보다 크면 1 (EDA·상관 분석 근거용)
        has_capital_loss: capital_loss가 0보다 크면 1 (EDA·상관 분석 근거용)
        net_capital: capital_gain - capital_loss (실험 근거용)
        marital_group: marital_status를 3범주로 축약 (최종 모델 B_final에 투입)

    has_capital_gain / has_capital_loss / net_capital 은 EDA와 상관 분석에서 근거로
    제시해야 하므로 컬럼 생성은 유지하고, 모델 Feature Set(config.FEATURE_SETS)에는
    넣지 않는다. 실험에서 성능 이득이 확인되지 않았기 때문이다.

    Args:
        df: 정제된 Adult DataFrame.

    Returns:
        원본을 변경하지 않고 여섯 개의 파생변수가 추가된 새로운 DataFrame이다.

    Raises:
        KeyError: 파생변수 계산에 필요한 원본 컬럼이 없는 경우.
    """
    required = {
        "age",
        "hours_per_week",
        "capital_gain",
        "capital_loss",
        "marital_status",
    }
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

    # 자본이득과 자본손실은 동시에 발생하는 경우가 드물어 사실상 배타적인 두 컬럼이다.
    # 순액 하나로 합치면 부호가 방향을, 절댓값이 크기를 나타내어 해석이 단순해진다.
    out["net_capital"] = out["capital_gain"] - out["capital_loss"]

    out["marital_group"] = (
        out["marital_status"].map(MARITAL_GROUP_MAP).fillna(MARITAL_GROUP_DEFAULT)
    )
    return out
