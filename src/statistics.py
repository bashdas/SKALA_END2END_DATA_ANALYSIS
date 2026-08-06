"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: 기술통계, 상관분석, 평균 차이 검정, 범주형 독립성 검정을 수행한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 통계분석 및 통계 결과 저장 모듈

[처리 흐름]
1. 통계분석에 필요한 의존성과 공통 경고 문구를 정의한다.
2. 기술통계 결과를 계산하고 저장한다.
3. 수치형 변수의 상관관계를 계산한다.
4. 소득 집단 간 근로시간 평균 차이를 검정한다.
5. 교육 수준·혼인상태·성별·인종과 소득의 독립성을 검정하고 효과 크기를 계산한다.
6. 전체 통계분석을 실행하고 핵심 결과를 반환한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-06: marital_group × income 카이제곱 검정을 추가함.
- 2026-08-06: sex·race × income 카이제곱 검정(소득 격차 검증)을 추가함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 통계 의존성 및 공통 경고
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    CORRELATION_CSV_PATH,
    DESCRIPTIVE_CSV_PATH,
    ROUND_DIGITS,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)

CAUSATION_WARNING: str = (
    "  [주의] 통계 결과는 변수 사이의 연관성만 보여줍니다. "
    "한 변수가 다른 변수의 원인이라는 뜻은 아닙니다."
)


# -----------------------------------------------------------------------------
# 2. 기술통계 계산 및 저장
# -----------------------------------------------------------------------------
def save_stat_table(table: pd.DataFrame, path: Path) -> Path:
    """통계 결과표를 UTF-8 BOM CSV로 저장한다.

    Returns:
        실제로 저장된 CSV 파일 경로이다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, encoding="utf-8-sig")
    logger.info("통계 표 저장: %s", path)
    return path


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """수치형 변수의 평균, 표준편차, 최솟값, 분위수, 최댓값을 계산한다.

    Returns:
        수치형 변수별 기술통계를 담은 DataFrame이다.
    """
    numeric = df.select_dtypes(include="number")
    summary = pd.DataFrame(
        {
            "mean": numeric.mean(),
            "std": numeric.std(),
            "min": numeric.min(),
            "q25": numeric.quantile(0.25),
            "median": numeric.median(),
            "q75": numeric.quantile(0.75),
            "max": numeric.max(),
        }
    ).round(ROUND_DIGITS)
    print(summary.to_string())
    return summary


# -----------------------------------------------------------------------------
# 3. 상관분석
# -----------------------------------------------------------------------------
def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """수치형 변수 간 상관계수 행렬을 계산하고 타깃 연관성을 출력한다.

    상관계수는 선형 연관성만 나타내므로 인과관계로 해석하지 않는다.

    Returns:
        선택한 방법으로 계산한 수치형 변수 상관행렬이다.
    """
    corr = df.select_dtypes(include="number").corr(method=method).round(ROUND_DIGITS)
    print(corr.to_string())

    if TARGET_COLUMN in corr.columns:
        target_corr = corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(ascending=False)
        print("\n  income과의 상관계수 (높은 순):")
        for var, value in target_corr.items():
            print(f"    - {var:<20} {value:+.4f}")
        top_var = target_corr.abs().idxmax()
        print(
            f"  해석: 수치형 변수 중 income과 가장 큰 선형 연관을 보인 변수는 "
            f"{top_var}입니다."
        )
    print(CAUSATION_WARNING)
    return corr


# -----------------------------------------------------------------------------
# 4. 집단 평균 차이 검정
# -----------------------------------------------------------------------------
def independent_ttest(
    df: pd.DataFrame,
    value_column: str = "hours_per_week",
    group_column: str = TARGET_COLUMN,
    alpha: float = 0.05,
) -> dict[str, float | str | bool]:
    """두 소득 집단의 평균 차이를 Welch 독립표본 t-test로 검정한다.

    두 집단의 분산이 같다고 가정하지 않으며, 큰 표본에서 p-value만 과대 해석하지 않도록 Cohen's d를 함께 계산한다.

    Returns:
        집단별 표본 수·평균·표준편차, 평균 차이, t 통계량, p-value, 유의 여부, Cohen's d를 담은 딕셔너리이다.
    """
    group0 = df.loc[df[group_column] == 0, value_column].dropna()
    group1 = df.loc[df[group_column] == 1, value_column].dropna()

    t_stat, p_value = stats.ttest_ind(group1, group0, equal_var=False)

    pooled_std = np.sqrt(
        (
            (len(group0) - 1) * group0.var(ddof=1)
            + (len(group1) - 1) * group1.var(ddof=1)
        )
        / (len(group0) + len(group1) - 2)
    )
    cohens_d = float((group1.mean() - group0.mean()) / pooled_std)
    significant = bool(p_value < alpha)

    result: dict[str, float | str | bool] = {
        "value_column": value_column,
        "group_column": group_column,
        "test": "Welch's independent two-sample t-test",
        "group0_label": "<=50K",
        "group1_label": ">50K",
        "group0_n": int(len(group0)),
        "group1_n": int(len(group1)),
        "group0_mean": round(float(group0.mean()), ROUND_DIGITS),
        "group1_mean": round(float(group1.mean()), ROUND_DIGITS),
        "group0_std": round(float(group0.std()), ROUND_DIGITS),
        "group1_std": round(float(group1.std()), ROUND_DIGITS),
        "mean_difference": round(float(group1.mean() - group0.mean()), ROUND_DIGITS),
        "t_statistic": round(float(t_stat), ROUND_DIGITS),
        "p_value": float(p_value),
        "alpha": alpha,
        "significant": significant,
        "cohens_d": round(cohens_d, ROUND_DIGITS),
    }

    print(f"  검정 대상 : {value_column}")
    print(
        f"  <=50K: n={result['group0_n']:,}, 평균={result['group0_mean']}, "
        f"표준편차={result['group0_std']}"
    )
    print(
        f"   >50K: n={result['group1_n']:,}, 평균={result['group1_mean']}, "
        f"표준편차={result['group1_std']}"
    )
    print(f"  평균 차이 (>50K - <=50K): {result['mean_difference']}")
    print(f"  t-statistic: {result['t_statistic']}")
    p_display = "< 1e-300" if p_value == 0 else f"{p_value:.4g}"
    print(f"  p-value: {p_display}")
    print(f"  Cohen's d: {result['cohens_d']}")
    print(
        f"  해석: 유의수준 {alpha}에서 평균 차이는 "
        f"{'통계적으로 유의합니다' if significant else '통계적으로 유의하지 않습니다'}."
    )
    print(
        "  참고: 표본이 크면 작은 차이도 유의해질 수 있으므로 평균 차이와 "
        "Cohen's d를 함께 봅니다."
    )
    print(CAUSATION_WARNING)
    return result


# -----------------------------------------------------------------------------
# 5. 범주형 독립성 검정 및 효과 크기
# -----------------------------------------------------------------------------
def cramers_v(contingency_table: pd.DataFrame, chi2_stat: float) -> float:
    """분할표와 카이제곱 통계량으로 Cramér's V 효과 크기를 계산한다.

    Returns:
        0.0 - 표본 수가 없거나 계산 가능한 범주 차원이 없는 경우이다.
        0.0 초과 값 - 두 범주형 변수 사이의 연관 강도이다.
    """
    n = int(contingency_table.to_numpy().sum())
    min_dimension = min(contingency_table.shape) - 1
    if n == 0 or min_dimension <= 0:
        return 0.0
    return float(np.sqrt(chi2_stat / (n * min_dimension)))


def chi_square_independence(
    df: pd.DataFrame,
    category_column: str = "education",
    target_column: str = TARGET_COLUMN,
    alpha: float = 0.05,
) -> dict[str, float | int | str | bool]:
    """범주형 변수와 소득 타깃의 독립성 카이제곱 검정을 수행한다.

    큰 표본에서 p-value가 작아지는 문제를 보완하기 위해 Cramér's V와 최소 기대빈도를 함께 반환한다.

    Returns:
        카이제곱 통계량, 자유도, p-value, 유의 여부, Cramér's V, 최소 기대빈도를 담은 딕셔너리이다.
    """
    table = pd.crosstab(df[category_column], df[target_column], dropna=False)
    chi2_stat, p_value, dof, expected = stats.chi2_contingency(table)
    effect_size = cramers_v(table, float(chi2_stat))
    significant = bool(p_value < alpha)
    min_expected = float(np.min(expected))

    result: dict[str, float | int | str | bool] = {
        "category_column": category_column,
        "target_column": target_column,
        "test": "Chi-square test of independence",
        "chi2_statistic": round(float(chi2_stat), ROUND_DIGITS),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_value),
        "alpha": alpha,
        "significant": significant,
        "cramers_v": round(effect_size, ROUND_DIGITS),
        "min_expected_count": round(min_expected, ROUND_DIGITS),
        "n": int(table.to_numpy().sum()),
    }

    print(f"  검정 대상 : {category_column} × {target_column}")
    print(f"  chi-square statistic: {result['chi2_statistic']}")
    print(f"  degrees of freedom: {result['degrees_of_freedom']}")
    p_display = "< 1e-300" if p_value == 0 else f"{p_value:.4g}"
    print(f"  p-value: {p_display}")
    print(f"  Cramér's V: {result['cramers_v']}")
    print(f"  최소 기대빈도: {result['min_expected_count']}")
    print(
        f"  해석: {category_column}과 {target_column}은 유의수준 {alpha}에서 "
        f"{'통계적으로 유의한 연관이 있습니다' if significant else '유의한 연관이 확인되지 않았습니다'}."
    )
    print(
        "  참고: 큰 표본에서는 p-value가 매우 작아질 수 있으므로 연관의 크기는 "
        "Cramér's V로 함께 판단합니다."
    )
    print(CAUSATION_WARNING)
    return result


# -----------------------------------------------------------------------------
# 6. 통계분석 통합 실행
# -----------------------------------------------------------------------------
def run_statistics(df: pd.DataFrame) -> dict[str, object]:
    """기술통계부터 가설검정까지 전체 통계분석을 실행한다.

    Returns:
        기술통계, 상관행렬, t-test, 카이제곱 검정 결과와 저장 경로를 담은 딕셔너리이다.
    """
    print("\n--- 1) 기술통계 (평균 / 표준편차 / 분위수) ---")
    summary = describe_numeric(df)
    descriptive_path = save_stat_table(summary, DESCRIPTIVE_CSV_PATH)

    print("\n--- 2) 수치형 변수 상관계수 ---")
    corr = correlation_matrix(df)
    correlation_path = save_stat_table(corr, CORRELATION_CSV_PATH)

    print("\n--- 3) Welch t-test: income 집단별 hours_per_week ---")
    ttest = independent_ttest(df)

    print("\n--- 4) 카이제곱 검정: education × income (추가 분석) ---")
    chi_square = chi_square_independence(df)

    # marital_group 을 모델 변수로 쓰기 전에, 축약된 3개 범주와 소득이
    # 통계적으로 연관되는지와 그 연관이 얼마나 큰지를 같은 방식으로 확인한다.
    print("\n--- 5) 카이제곱 검정: marital_group × income (파생변수 근거) ---")
    chi_square_marital = chi_square_independence(df, category_column="marital_group")

    # 민감 변수를 모델에서 어떻게 다룰지 정하기 전에, 소득 격차가 실제로
    # 성별·인종과 연관되는지를 같은 검정 방식으로 확인한다.
    # 검정은 연관의 유무와 크기만 알려주며, 격차의 원인은 설명하지 않는다.
    print("\n--- 6) 카이제곱 검정: sex × income (소득 격차 검증) ---")
    chi_square_sex = chi_square_independence(df, category_column="sex")

    print("\n--- 7) 카이제곱 검정: race × income (소득 격차 검증) ---")
    chi_square_race = chi_square_independence(df, category_column="race")

    return {
        "descriptive": summary.to_dict(),
        "correlation": corr.to_dict(),
        "ttest_hours_per_week": ttest,
        "chi_square_education_income": chi_square,
        "chi_square_marital_group_income": chi_square_marital,
        "chi_square_sex_income": chi_square_sex,
        "chi_square_race_income": chi_square_race,
        "saved_tables": [str(descriptive_path), str(correlation_path)],
    }
