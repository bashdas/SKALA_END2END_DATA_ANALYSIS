"""
==============================================================================
작성자: 판교 1반 3조
작성 목적: 정제 데이터의 구조, 품질, 분포, 그룹별 비율을 점검하고 결과표를 저장한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 탐색적 데이터 분석 및 EDA 결과 저장 모듈

[처리 흐름]
1. EDA에 필요한 의존성과 저장 경로를 불러온다.
2. 데이터 구조와 품질을 점검한다.
3. 수치형·범주형 변수와 타깃 분포를 요약한다.
4. 근로시간 구간, 자본활동, 혼인상태, 성별·인종 그룹의 고소득 비율을 계산한다.
5. 전체 EDA를 실행하고 핵심 결과를 반환한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-06: marital_group 그룹별 고소득 비율 요약을 추가함.
- 2026-08-06: 성별·인종별 고소득 비율 요약(소득 격차 검증)을 추가함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. EDA 의존성 및 저장 경로
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import (
    CAPITAL_ACTIVITY_CSV_PATH,
    DATA_QUALITY_CSV_PATH,
    MARITAL_GROUP_SUMMARY_CSV_PATH,
    RACE_INCOME_SUMMARY_CSV_PATH,
    SEX_INCOME_SUMMARY_CSV_PATH,
    TARGET_COLUMN,
    WORK_HOURS_SUMMARY_CSV_PATH,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# 2. 데이터 구조 및 품질 점검
# -----------------------------------------------------------------------------
def show_basic_info(df: pd.DataFrame) -> None:
    """데이터의 크기, 자료형, 메모리 사용량을 출력한다.

    이후 분석 함수가 예상한 스키마를 입력받았는지 빠르게 확인하기 위한 진단 출력이다.
    """
    print(f"  shape : {df.shape[0]:,}행 x {df.shape[1]}열")
    print("  컬럼별 dtype:")
    for col, dtype in df.dtypes.items():
        print(f"    - {col:<20} {dtype}")
    mem = df.memory_usage(deep=True).sum() / 1024**2
    print(f"  메모리 사용량 : {mem:.2f} MB")


def build_data_quality_table(df: pd.DataFrame) -> pd.DataFrame:
    """컬럼별 자료형, 결측치, 고유값 수를 데이터 품질표로 정리한다.

    Returns:
        컬럼명을 인덱스로 하고 자료형·결측 개수·결측률·고유값 수를 담은 DataFrame이다.
    """
    table = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_rate_percent": (df.isna().mean() * 100).round(2),
            "unique_count": df.nunique(dropna=True),
        }
    )
    table.index.name = "column"
    return table


def save_table(table: pd.DataFrame, path: Path) -> Path:
    """EDA 결과표를 UTF-8 BOM CSV로 저장한다.

    Returns:
        실제로 저장된 CSV 파일 경로이다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, encoding="utf-8-sig")
    logger.info("EDA 표 저장: %s", path)
    return path


def show_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """결측치 현황과 중복 행 수를 출력하고 데이터 품질표를 반환한다.

    Returns:
        전체 컬럼의 데이터 품질 요약 DataFrame이다.
    """
    quality = build_data_quality_table(df)
    missing = quality.loc[quality["missing_count"] > 0, [
        "missing_count",
        "missing_rate_percent",
    ]].sort_values("missing_count", ascending=False)

    if missing.empty:
        print("  결측치 없음")
    else:
        print("  결측치가 있는 컬럼:")
        print(missing.to_string())

    n_dup = int(df.duplicated().sum())
    print(f"  중복 행 개수 : {n_dup}")
    print(
        "  해석: 중복은 정제 단계에서 제거했으며, 남은 결측은 Pipeline 안에서 "
        "학습 데이터 기준으로 대치합니다."
    )
    return quality


# -----------------------------------------------------------------------------
# 3. 변수 분포 및 타깃 요약
# -----------------------------------------------------------------------------
def show_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """수치형 변수의 기술통계를 출력한다."""
    desc = df.select_dtypes(include="number").describe().T.round(2)
    print(desc.to_string())
    print(
        "  해석: capital_gain / capital_loss는 0이 매우 많고 일부 값만 큰 "
        "오른쪽 치우침을 보이므로 평균만으로 해석하지 않습니다."
    )
    return desc


def show_categorical_summary(df: pd.DataFrame, top_n: int = 5) -> None:
    """범주형 변수별 상위 빈도값을 출력한다."""
    cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns
    for col in cat_cols:
        counts = df[col].value_counts(dropna=False).head(top_n)
        n_unique = df[col].nunique(dropna=True)
        print(f"  [{col}] 고유값 {n_unique}개 / 상위 {top_n}개")
        for value, cnt in counts.items():
            label = "결측(NaN)" if pd.isna(value) else str(value)
            print(f"    - {label:<24} {cnt:>6}건 ({cnt / len(df) * 100:.2f}%)")


def show_target_distribution(
    df: pd.DataFrame, target: str = TARGET_COLUMN
) -> pd.DataFrame:
    """타깃 클래스별 개수와 비율을 출력한다."""
    counts = df[target].value_counts().sort_index()
    ratios = df[target].value_counts(normalize=True).sort_index() * 100
    table = pd.DataFrame({"count": counts, "ratio_percent": ratios.round(2)})
    table.index = table.index.map({0: "0 (<=50K)", 1: "1 (>50K)"})
    print(table.to_string())

    minority_ratio = float(ratios.min())
    print(
        f"  해석: 고소득(>50K) 비율은 약 {minority_ratio:.1f}%입니다. "
        "Accuracy뿐 아니라 Precision, Recall, F1, PR-AUC를 함께 확인합니다."
    )
    return table


# -----------------------------------------------------------------------------
# 4. 그룹별 고소득 비율 요약
# -----------------------------------------------------------------------------
def compute_group_income_ratio(
    df: pd.DataFrame,
    group_column: str,
    count_name: str = "sample_count",
    high_income_name: str = "high_income_count",
    ratio_name: str = "high_income_rate_percent",
    round_digits: int | None = 2,
    sort_by_ratio: bool = False,
) -> pd.DataFrame:
    """그룹별 표본 수와 고소득 비율을 계산하는 공통 집계 함수이다.

    EDA 요약표와 시각화가 같은 집계를 서로 다른 컬럼명·정렬·반올림 규칙으로
    사용하므로, 계산은 여기서 한 번만 하고 표기 규칙만 인자로 받는다.

    Args:
        df: 정제된 DataFrame.
        group_column: 그룹 기준 컬럼명. 결측 행은 집계에서 제외한다.
        count_name: 표본 수 컬럼에 사용할 이름.
        high_income_name: 고소득 인원 컬럼에 사용할 이름.
        ratio_name: 고소득 비율 컬럼에 사용할 이름.
        round_digits: 비율 반올림 자리수. None이면 반올림하지 않는다.
        sort_by_ratio: True면 비율 내림차순으로 정렬한다.

    Returns:
        그룹값, 표본 수, 고소득 인원, 고소득 비율을 담은 DataFrame이다.
    """
    grouped = (
        df.dropna(subset=[group_column])
        .groupby(group_column, observed=True)[TARGET_COLUMN]
        .agg(**{count_name: "size", high_income_name: "sum"})
    )
    ratio = grouped[high_income_name] / grouped[count_name] * 100
    grouped[ratio_name] = ratio if round_digits is None else ratio.round(round_digits)

    if sort_by_ratio:
        grouped = grouped.sort_values(ratio_name, ascending=False)
    return grouped.reset_index()


def summarize_group_ratio(df: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """지정한 그룹별 표본 수와 고소득 비율을 계산한다.

    Returns:
        그룹값, 표본 수, 고소득 인원, 고소득 비율을 담은 DataFrame이다.
    """
    return compute_group_income_ratio(df, group_column)


def summarize_capital_activity(df: pd.DataFrame) -> pd.DataFrame:
    """소득 집단별 자본이득과 자본손실의 발생 비율을 계산한다.

    금액 분포의 극단적 치우침을 보완하기 위해 0 초과 여부를 비율로 요약한다.

    Returns:
        소득 집단별 표본 수와 자본활동 발생률을 담은 DataFrame이다.
    """
    rows: list[dict[str, float | int | str]] = []
    for income_value, income_label in [(0, "<=50K"), (1, ">50K")]:
        group = df[df[TARGET_COLUMN] == income_value]
        rows.append(
            {
                "income": income_label,
                "sample_count": int(len(group)),
                "capital_gain_positive_rate_percent": round(
                    float(group["has_capital_gain"].mean() * 100), 2
                ),
                "capital_loss_positive_rate_percent": round(
                    float(group["has_capital_loss"].mean() * 100), 2
                ),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 5. EDA 통합 실행
# -----------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> dict[str, object]:
    """EDA 전체를 순서대로 실행하고 주요 표를 CSV로 저장한다.

    Returns:
        데이터 크기, 품질표, 기술통계, 타깃 분포, 그룹 요약, 저장 경로를 담은 딕셔너리이다.
    """
    print("\n--- 1) 기본 정보 ---")
    show_basic_info(df)

    print("\n--- 2) 데이터 품질 / 중복 ---")
    quality = show_missing_and_duplicates(df)
    quality_path = save_table(quality, DATA_QUALITY_CSV_PATH)
    print(f"  품질 요약 저장: {quality_path}")

    print("\n--- 3) 수치형 기술통계 ---")
    desc = show_numeric_summary(df)

    print("\n--- 4) 범주형 주요 빈도 ---")
    show_categorical_summary(df)

    print("\n--- 5) 타깃 클래스 분포 ---")
    target_table = show_target_distribution(df)

    print("\n--- 6) 근로시간 구간별 고소득 비율 ---")
    work_hours_summary = summarize_group_ratio(df, "work_hours_group")
    print(work_hours_summary.to_string(index=False))
    work_hours_path = save_table(work_hours_summary, WORK_HOURS_SUMMARY_CSV_PATH)

    print("\n--- 7) 소득 집단별 자본이득·손실 발생 비율 ---")
    capital_summary = summarize_capital_activity(df)
    print(capital_summary.to_string(index=False))
    capital_path = save_table(capital_summary, CAPITAL_ACTIVITY_CSV_PATH)
    print(
        "  해석: 원금액 분포가 매우 치우쳐 있으므로, 0 초과 여부를 함께 보면 "
        "집단 차이를 더 직관적으로 확인할 수 있습니다."
    )

    # 모델에서 marital_status 를 marital_group 으로 축약해도 되는지 판단하려면,
    # 축약된 3개 범주만으로도 고소득 비율이 뚜렷하게 갈리는지 먼저 확인해야 한다.
    print("\n--- 8) 혼인상태 그룹별 고소득 비율 ---")
    marital_summary = summarize_group_ratio(df, "marital_group")
    print(marital_summary.to_string(index=False))
    marital_path = save_table(marital_summary, MARITAL_GROUP_SUMMARY_CSV_PATH)

    # 민감 변수를 모델에서 다루는 방식을 정하기 전에, 격차가 실제로 존재하는지부터
    # 같은 방식으로 확인한다. 여기서는 집단별 비율 차이를 보여줄 뿐이며,
    # 그 차이가 어디에서 비롯되었는지는 이 표만으로 알 수 없다.
    print("\n--- 9) 성별 고소득 비율 ---")
    sex_summary = summarize_group_ratio(df, "sex")
    print(sex_summary.to_string(index=False))
    sex_path = save_table(sex_summary, SEX_INCOME_SUMMARY_CSV_PATH)

    print("\n--- 10) 인종별 고소득 비율 ---")
    race_summary = summarize_group_ratio(df, "race")
    print(race_summary.to_string(index=False))
    race_path = save_table(race_summary, RACE_INCOME_SUMMARY_CSV_PATH)
    print(
        "  해석: 집단 간 비율 차이는 연관을 보여줄 뿐이며, 원인을 설명하지 않습니다. "
        "표본 수가 적은 집단은 비율이 크게 흔들릴 수 있으므로 함께 확인합니다."
    )

    logger.info("EDA 완료")
    return {
        "shape": tuple(df.shape),
        "data_quality": quality.to_dict(),
        "numeric_describe": desc.to_dict(),
        "target_distribution": target_table.to_dict(),
        "work_hours_group_summary": work_hours_summary.to_dict(orient="records"),
        "capital_activity_summary": capital_summary.to_dict(orient="records"),
        "marital_group_summary": marital_summary.to_dict(orient="records"),
        "sex_income_summary": sex_summary.to_dict(orient="records"),
        "race_income_summary": race_summary.to_dict(orient="records"),
        "saved_tables": [
            str(quality_path),
            str(work_hours_path),
            str(capital_path),
            str(marital_path),
            str(sex_path),
            str(race_path),
        ],
    }
