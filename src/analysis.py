"""EDA, 기술통계, 상관분석 및 독립표본 t-test 기능을 제공한다."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from scipy.stats import ttest_ind


@dataclass(frozen=True)
class TTestResult:
    """독립표본 t-test 결과를 전달하기 위한 데이터 구조입니다."""

    variable: str
    group_a: str
    group_b: str
    mean_a: float
    mean_b: float
    statistic: float
    p_value: float
    significance_level: float
    interpretation: str

    def to_dict(self) -> dict[str, float | str]:
        """리포트 생성에 사용할 딕셔너리로 변환합니다."""
        return asdict(self)


def build_data_quality_table(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """열별 자료형, 결측치 수와 비율, 고유값 수를 계산합니다."""
    return pd.DataFrame(
        {
            "dtype": frame.dtypes.astype(str),
            "missing_count": frame.isna().sum(),
            "missing_rate_percent": (frame.isna().mean() * 100).round(2),
            "unique_count": frame.nunique(dropna=True),
        }
    )


def compute_descriptive_statistics(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """수치형 열의 평균·표준편차·분위수를 산출합니다."""
    numeric = frame.select_dtypes(include="number")
    return numeric.describe(percentiles=[0.25, 0.5, 0.75]).T.round(3)


def compute_correlation_matrix(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """수치형 변수 사이의 Pearson 상관계수를 계산합니다."""
    numeric = frame.select_dtypes(include="number")
    return numeric.corr().round(4)


def interpret_p_value(
    p_value: float,
    significance_level: float = 0.05,
) -> str:
    """p-value와 유의수준을 비교하여 검정 결과를 문장으로 반환합니다."""
    if p_value < significance_level:
        return (
            f"p-value가 {significance_level}보다 작으므로 귀무가설을 "
            "기각합니다. 두 소득 그룹의 평균 차이는 통계적으로 "
            "유의합니다."
        )

    return (
        f"p-value가 {significance_level} 이상이므로 귀무가설을 "
        "기각할 근거가 부족합니다. 두 소득 그룹의 평균 차이가 "
        "통계적으로 유의하다고 보기 어렵습니다."
    )


def run_income_t_test(
    frame: pd.DataFrame,
    *,
    variable: str = "hours-per-week",
    significance_level: float = 0.05,
) -> TTestResult:
    """
    고소득(>50K)과 저소득(<=50K) 그룹의 수치형 변수 평균을
    Welch 독립표본 t-test로 비교합니다.
    """
    required = {variable, "income"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"t-test 필수 열이 없습니다: {sorted(missing)}")

    low_income = frame.loc[
        frame["income"] == "<=50K",
        variable,
    ].dropna()
    high_income = frame.loc[
        frame["income"] == ">50K",
        variable,
    ].dropna()

    if len(low_income) < 2 or len(high_income) < 2:
        raise ValueError("t-test를 수행하기 위한 두 그룹의 표본이 부족합니다.")

    statistic, p_value = ttest_ind(
        low_income,
        high_income,
        equal_var=False,
        nan_policy="omit",
    )

    return TTestResult(
        variable=variable,
        group_a="<=50K",
        group_b=">50K",
        mean_a=float(low_income.mean()),
        mean_b=float(high_income.mean()),
        statistic=float(statistic),
        p_value=float(p_value),
        significance_level=significance_level,
        interpretation=interpret_p_value(
            float(p_value),
            significance_level,
        ),
    )


def save_analysis_tables(
    data_quality: pd.DataFrame,
    descriptive: pd.DataFrame,
    correlation: pd.DataFrame,
    *,
    data_quality_path: Path,
    descriptive_path: Path,
    correlation_path: Path,
) -> None:
    """EDA와 통계 분석 표를 CSV 파일로 저장합니다."""
    for path in (
        data_quality_path,
        descriptive_path,
        correlation_path,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    data_quality.to_csv(data_quality_path)
    descriptive.to_csv(descriptive_path)
    correlation.to_csv(correlation_path)
