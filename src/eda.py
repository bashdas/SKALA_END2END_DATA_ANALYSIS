"""탐색적 데이터 분석(EDA) 출력 모듈.

숫자를 보여주기만 하지 않고, 각 출력 아래에 짧은 해석 문장을 함께 남긴다.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import TARGET_COLUMN

logger = logging.getLogger(__name__)


def show_basic_info(df: pd.DataFrame) -> None:
    """데이터 shape, 컬럼별 dtype, 메모리 사용량을 출력한다."""
    print(f"  shape : {df.shape[0]:,}행 x {df.shape[1]}열")
    print("  컬럼별 dtype:")
    for col, dtype in df.dtypes.items():
        print(f"    - {col:<18} {dtype}")
    mem = df.memory_usage(deep=True).sum() / 1024**2
    print(f"  메모리 사용량 : {mem:.2f} MB")


def show_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """결측치 개수·비율과 중복 행 개수를 출력한다.

    Returns:
        컬럼별 결측치 개수와 비율을 담은 DataFrame.
    """
    missing = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_ratio(%)": (df.isna().mean() * 100).round(2),
        }
    )
    missing = missing[missing["missing_count"] > 0].sort_values(
        "missing_count", ascending=False
    )

    if missing.empty:
        print("  결측치 없음")
    else:
        print("  결측치가 있는 컬럼:")
        print(missing.to_string())

    n_dup = int(df.duplicated().sum())
    print(f"  중복 행 개수 : {n_dup}")
    print(
        "  해석: 정제 단계에서 이미 중복을 제거했으므로 0이어야 정상입니다. "
        "결측은 응답 거부(?)에서 발생한 것으로 보이며 전체의 5~6% 수준입니다."
    )
    return missing


def show_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """수치형 변수의 기술통계를 출력한다.

    Returns:
        describe() 결과 DataFrame.
    """
    desc = df.select_dtypes(include="number").describe().T.round(2)
    print(desc.to_string())
    print(
        "  해석: capital_gain / capital_loss 는 대부분의 값이 0이고 일부만 큰 값을"
        " 가지는 심하게 치우친 분포입니다.\n"
        "        age 는 17~90세, hours_per_week 는 1~99시간으로 이상치로 보이는"
        " 극단값이 존재합니다."
    )
    return desc


def show_categorical_summary(df: pd.DataFrame, top_n: int = 5) -> None:
    """범주형 변수별 상위 빈도값을 출력한다.

    Args:
        df: 입력 DataFrame.
        top_n: 컬럼마다 출력할 상위 범주 개수.
    """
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
    """타깃 클래스별 개수와 비율을 출력한다.

    Returns:
        클래스별 개수/비율 DataFrame.
    """
    counts = df[target].value_counts().sort_index()
    ratios = df[target].value_counts(normalize=True).sort_index() * 100
    table = pd.DataFrame({"count": counts, "ratio(%)": ratios.round(2)})
    table.index = table.index.map({0: "0 (<=50K)", 1: "1 (>50K)"})
    print(table.to_string())

    minority_ratio = float(ratios.min())
    print(
        f"  해석: 고소득(>50K) 비율이 약 {minority_ratio:.1f}% 로 클래스가"
        " 불균형합니다.\n"
        "        따라서 Accuracy 단독으로는 성능을 판단하기 어렵고,"
        " Precision/Recall/PR-AUC 를 함께 봐야 합니다.\n"
        "        (다만 어떤 지표를 핵심으로 삼을지는 결과 확인 후 결정합니다.)"
    )
    return table


def run_eda(df: pd.DataFrame) -> dict[str, object]:
    """EDA 전체를 순서대로 실행한다.

    Args:
        df: 정제된 DataFrame.

    Returns:
        주요 EDA 결과 요약 딕셔너리.
    """
    print("\n--- 1) 기본 정보 ---")
    show_basic_info(df)

    print("\n--- 2) 결측치 / 중복 ---")
    missing = show_missing_and_duplicates(df)

    print("\n--- 3) 수치형 기술통계 ---")
    desc = show_numeric_summary(df)

    print("\n--- 4) 범주형 주요 빈도 ---")
    show_categorical_summary(df)

    print("\n--- 5) 타깃 클래스 분포 ---")
    target_table = show_target_distribution(df)

    logger.info("EDA 완료")
    return {
        "shape": tuple(df.shape),
        "missing": missing.to_dict(),
        "numeric_describe": desc.to_dict(),
        "target_distribution": target_table.to_dict(),
    }
