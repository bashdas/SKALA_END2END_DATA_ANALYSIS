"""데이터 정제 모듈.

Adult 데이터 고유의 정리 작업만 여기서 처리한다.
결측치 '대치(imputation)'는 여기서 하지 않고 sklearn Pipeline 안에서 수행한다.
(그래야 학습 데이터의 통계값이 테스트 데이터로 새는 문제를 막을 수 있다.)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import MISSING_TOKEN, PROCESSED_DATA_PATH, TARGET_COLUMN

logger = logging.getLogger(__name__)

# income 문자열 -> 이진 라벨 매핑
INCOME_MAPPING: dict[str, int] = {"<=50K": 0, ">50K": 1}


def to_snake_case(columns: list[str]) -> list[str]:
    """컬럼명을 snake_case 로 통일한다 (하이픈/공백 -> 밑줄, 소문자).

    Args:
        columns: 원본 컬럼명 목록.

    Returns:
        변환된 컬럼명 목록.
    """
    return [c.strip().lower().replace("-", "_").replace(" ", "_") for c in columns]


def strip_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """모든 문자열 컬럼의 양쪽 공백을 제거한다."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object" or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].str.strip()
    return out


def replace_missing_token(df: pd.DataFrame, token: str = MISSING_TOKEN) -> pd.DataFrame:
    """'?' 처럼 결측을 뜻하는 문자열을 실제 결측치(NaN)로 바꾼다."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object" or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].replace(token, np.nan)
    return out


def encode_target(df: pd.DataFrame, target: str = TARGET_COLUMN) -> pd.DataFrame:
    """타깃 문자열을 정리하고 0/1 이진 값으로 변환한다.

    '<=50K' -> 0, '>50K' -> 1.
    adult.test 파일처럼 끝에 마침표가 붙은 경우('<=50K.')도 함께 처리한다.

    Args:
        df: 입력 DataFrame.
        target: 타깃 컬럼명.

    Returns:
        타깃이 int 로 변환된 DataFrame.

    Raises:
        ValueError: 예상치 못한 타깃 값이 있어 변환에 실패한 경우.
    """
    out = df.copy()
    cleaned = out[target].astype("string").str.strip().str.rstrip(".")
    mapped = cleaned.map(INCOME_MAPPING)

    unknown = cleaned[mapped.isna()].unique().tolist()
    if unknown:
        raise ValueError(f"알 수 없는 income 값이 있습니다: {unknown}")

    out[target] = mapped.astype("int8")
    return out


def clean_data(df_raw: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """원본 DataFrame 에 정제 단계를 순서대로 적용한다.

    처리 순서:
        1) 컬럼명 snake_case
        2) 문자열 양쪽 공백 제거
        3) '?' -> 결측치
        4) 중복 행 제거
        5) income 이진 변환

    Args:
        df_raw: load_with_pandas 로 읽은 원본 DataFrame.
        verbose: 처리 전후 결과를 출력할지 여부.

    Returns:
        정제된 DataFrame.
    """
    df = df_raw.copy()
    df.columns = to_snake_case(list(df.columns))

    before_missing = int(df.isna().sum().sum())

    df = strip_string_columns(df)
    df = replace_missing_token(df)
    after_missing = int(df.isna().sum().sum())

    n_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    df = encode_target(df)

    if verbose:
        print(f"  정제 전 shape          : {df_raw.shape}")
        print(f"  '?' 변환 전 결측치 총합 : {before_missing}")
        print(f"  '?' 변환 후 결측치 총합 : {after_missing}")
        print(f"  중복 행 개수(제거함)    : {n_duplicates}")
        print(f"  정제 후 shape          : {df.shape}")
        print("  컬럼별 결측치:")
        na_counts = df.isna().sum()
        for col, cnt in na_counts[na_counts > 0].items():
            print(f"    - {col:<16} {cnt:>6}건 ({cnt / len(df) * 100:.2f}%)")
        print(
            "  해석: 결측치는 workclass / occupation / native_country 세 범주형 변수에만"
            " 나타납니다.\n"
            "        여기서는 행을 지우지 않고 Pipeline 안의 SimpleImputer"
            "(most_frequent)로 처리합니다."
        )

    logger.info(
        "정제 완료: shape=%s, 중복제거=%d행, 결측치=%d건",
        df.shape,
        n_duplicates,
        int(df.isna().sum().sum()),
    )
    return df


def save_processed(
    df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH
) -> Path:
    """정제된 데이터를 parquet 으로 저장한다. 실패 시 CSV 로 대체 저장한다.

    Args:
        df: 정제된 DataFrame.
        path: 저장 경로 (.parquet).

    Returns:
        실제로 저장된 파일 경로.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        logger.info("정제 데이터 저장: %s", path)
        return path
    except Exception as exc:  # pyarrow 미설치 등
        fallback = path.with_suffix(".csv")
        logger.warning("parquet 저장 실패(%s) -> CSV 로 저장: %s", exc, fallback)
        df.to_csv(fallback, index=False)
        return fallback
