"""기술통계 · 상관분석 · 독립표본 t-test 모듈.

주의: 이 모듈의 결과는 모두 '연관성(association)'에 대한 것이며,
      인과관계(causation)를 뜻하지 않는다.
"""

from __future__ import annotations

import logging

import pandas as pd
from scipy import stats

from src.config import ROUND_DIGITS, TARGET_COLUMN

logger = logging.getLogger(__name__)

CAUSATION_WARNING: str = (
    "  [주의] 상관계수와 t-test 결과는 두 변수 사이의 '연관성'만 보여줍니다.\n"
    "         한 변수가 다른 변수의 '원인'이라는 뜻이 아니며, 관측되지 않은"
    " 제3의 변수(교육, 직종, 경력 등)가\n"
    "         함께 영향을 줄 수 있습니다."
)


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """수치형 변수의 평균·표준편차·분위수를 계산해 출력한다.

    Args:
        df: 정제된 DataFrame.

    Returns:
        통계량 DataFrame (행: 변수, 열: 통계량).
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


def correlation_matrix(
    df: pd.DataFrame, method: str = "pearson"
) -> pd.DataFrame:
    """수치형 변수 간 상관계수 행렬을 계산해 출력한다.

    Args:
        df: 정제된 DataFrame.
        method: 상관계수 방법 ('pearson' 기본).

    Returns:
        상관계수 행렬 DataFrame.
    """
    corr = df.select_dtypes(include="number").corr(method=method).round(ROUND_DIGITS)
    print(corr.to_string())

    # 타깃과의 상관관계 상위 항목만 따로 정리
    if TARGET_COLUMN in corr.columns:
        target_corr = (
            corr[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(ascending=False)
        )
        print("\n  income 과의 상관계수 (높은 순):")
        for var, value in target_corr.items():
            print(f"    - {var:<16} {value:+.4f}")
        top_var = target_corr.abs().idxmax()
        print(
            f"  해석: 수치형 변수 중 income 과 가장 강하게 연관된 것은"
            f" {top_var} 입니다.\n"
            "        다만 상관계수는 선형 관계만 측정하므로, 값이 작다고 해서"
            " 관계가 없다는 뜻은 아닙니다."
        )
    print(CAUSATION_WARNING)
    return corr


def independent_ttest(
    df: pd.DataFrame,
    value_column: str = "hours_per_week",
    group_column: str = TARGET_COLUMN,
    alpha: float = 0.05,
) -> dict[str, float | str | bool]:
    """두 소득 집단 간 특정 수치형 변수의 평균 차이를 t-test 로 검정한다.

    두 집단의 크기와 분산이 다르므로 Welch 의 t-test(equal_var=False)를 사용한다.

    Args:
        df: 정제된 DataFrame.
        value_column: 평균을 비교할 수치형 변수명.
        group_column: 집단을 나누는 이진 컬럼명 (0/1).
        alpha: 유의수준.

    Returns:
        검정 결과 딕셔너리.
    """
    group0 = df.loc[df[group_column] == 0, value_column].dropna()
    group1 = df.loc[df[group_column] == 1, value_column].dropna()

    t_stat, p_value = stats.ttest_ind(group1, group0, equal_var=False)

    # 효과 크기(Cohen's d) — 통계적 유의성과 실질적 차이 크기를 구분하기 위해 함께 계산
    pooled_std = (
        ((group0.std() ** 2) * (len(group0) - 1) + (group1.std() ** 2) * (len(group1) - 1))
        / (len(group0) + len(group1) - 2)
    ) ** 0.5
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

    print(f"  검정 대상 : {value_column} (집단 기준: {group_column})")
    print(
        f"  집단 0 (<=50K) : n={result['group0_n']:,}, "
        f"평균={result['group0_mean']}, 표준편차={result['group0_std']}"
    )
    print(
        f"  집단 1 (>50K)  : n={result['group1_n']:,}, "
        f"평균={result['group1_mean']}, 표준편차={result['group1_std']}"
    )
    print(f"  평균 차이 (1 - 0) : {result['mean_difference']}")
    print(f"  t-statistic : {result['t_statistic']}")
    # 차이가 매우 크면 p-value 가 부동소수점 표현 한계 아래로 내려가 0.0 으로 나온다.
    p_display = "< 1e-300 (부동소수점 표현 한계 이하)" if p_value == 0 else f"{p_value:.4g}"
    print(f"  p-value     : {p_display}")
    print(f"  Cohen's d   : {result['cohens_d']} (효과 크기)")

    if significant:
        print(
            f"  해석: p-value 가 유의수준 {alpha} 보다 작으므로 귀무가설"
            "('두 집단의 평균이 같다')을 기각합니다.\n"
            f"        즉 고소득 집단의 주당 근로시간 평균이 통계적으로 유의하게"
            " 더 깁니다."
        )
    else:
        print(
            f"  해석: p-value 가 유의수준 {alpha} 이상이므로 귀무가설을 기각하지"
            " 못합니다.\n"
            "        두 집단의 평균 차이가 통계적으로 유의하다고 보기 어렵습니다."
        )
    print(
        "  참고: 표본이 3만 건 이상으로 크면 아주 작은 차이도 유의하게 나오기"
        " 쉽습니다.\n"
        "        따라서 p-value 뿐 아니라 실제 차이의 크기(평균 차이, Cohen's d)도"
        " 함께 봐야 합니다."
    )
    print(CAUSATION_WARNING)

    logger.info("t-test 완료: t=%.4f, p=%.4g", t_stat, p_value)
    return result


def run_statistics(df: pd.DataFrame) -> dict[str, object]:
    """통계분석 전체를 실행한다.

    Args:
        df: 정제된 DataFrame.

    Returns:
        기술통계·상관계수·t-test 결과를 담은 딕셔너리.
    """
    print("\n--- 1) 기술통계 (평균 / 표준편차 / 분위수) ---")
    summary = describe_numeric(df)

    print("\n--- 2) 수치형 변수 상관계수 ---")
    corr = correlation_matrix(df)

    print("\n--- 3) 독립표본 t-test: income 집단별 hours_per_week ---")
    ttest = independent_ttest(df)

    return {
        "descriptive": summary.to_dict(),
        "correlation": corr.to_dict(),
        "ttest_hours_per_week": ttest,
    }
