"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: Adult 원본 데이터의 표기와 결측 토큰을 정리하고 모델링 가능한 형태로 변환한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 데이터 정제 및 정제 데이터 저장 모듈

[처리 흐름]
1. 전처리에 필요한 의존성과 타깃 매핑을 정의한다.
2. 컬럼명을 snake_case로 통일한다.
3. 문자열 공백과 결측 토큰을 정리한다.
4. 소득 타깃을 이진 값으로 변환한다.
5. 정제 단계를 순서대로 조합한다.
6. 정제 결과를 Parquet 또는 CSV로 저장한다.
7. 클래스 불균형 완화를 위한 학습 데이터 언더샘플링을 제공한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-05: 다수 클래스 랜덤 언더샘플링 함수(undersample_majority)를 추가함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 전처리 의존성 및 타깃 매핑
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    MISSING_TOKEN,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    UNDERSAMPLE_RATIO,
)

logger = logging.getLogger(__name__)

# 분류 모델과 평가 지표가 동일한 양성 클래스를 사용하도록 타깃 매핑을 한곳에서 관리한다.
INCOME_MAPPING: dict[str, int] = {"<=50K": 0, ">50K": 1}


# -----------------------------------------------------------------------------
# 2. 컬럼명 표준화
# -----------------------------------------------------------------------------
def to_snake_case(columns: list[str]) -> list[str]:
    """컬럼명을 snake_case 로 통일한다 (하이픈/공백 -> 밑줄, 소문자).

    Args:
        columns: 원본 컬럼명 목록.

    Returns:
        변환된 컬럼명 목록.
    """
    return [c.strip().lower().replace("-", "_").replace(" ", "_") for c in columns]


# -----------------------------------------------------------------------------
# 3. 문자열 및 결측 토큰 정리
# -----------------------------------------------------------------------------
def strip_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """모든 문자열 컬럼의 양쪽 공백을 제거한 복사본을 반환한다.

    원본 UCI 파일은 구분자 뒤 공백을 포함하므로 범주값이 중복 집계되지 않도록 정리한다.

    Returns:
        문자열 공백이 제거된 새로운 DataFrame이다.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object" or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].str.strip()
    return out


def replace_missing_token(df: pd.DataFrame, token: str = MISSING_TOKEN) -> pd.DataFrame:
    """결측을 뜻하는 문자열 토큰을 실제 결측치로 변환한 복사본을 반환한다.

    모델 Pipeline의 SimpleImputer가 결측치를 인식할 수 있도록 문자열 표기를 NaN으로 통일한다.

    Returns:
        지정한 결측 토큰이 NaN으로 변환된 새로운 DataFrame이다.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object" or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].replace(token, np.nan)
    return out


# -----------------------------------------------------------------------------
# 4. 타깃 이진 인코딩
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# 5. 정제 단계 통합 실행
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# 6. 정제 데이터 저장
# -----------------------------------------------------------------------------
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
    # Parquet 엔진이 없는 환경에서도 분석을 중단하지 않도록 CSV로 대체 저장한다.
    except Exception as exc:
        fallback = path.with_suffix(".csv")
        logger.warning("parquet 저장 실패(%s) -> CSV 로 저장: %s", exc, fallback)
        df.to_csv(fallback, index=False)
        return fallback


# -----------------------------------------------------------------------------
# 7. 학습 데이터 언더샘플링 (클래스 불균형 완화)
# -----------------------------------------------------------------------------
def undersample_majority(
    X: pd.DataFrame,
    y: pd.Series,
    ratio: float = UNDERSAMPLE_RATIO,
    random_state: int = RANDOM_STATE,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """다수 클래스를 무작위로 덜어내어 학습 데이터의 클래스 비율을 맞춘다.

    [반드시 학습 데이터에만 적용한다]
        train_test_split 이후의 (X_train, y_train)에만 호출해야 한다.
        테스트 데이터에 적용하면 평가 대상 분포가 실제 모집단(고소득 24.09%)과
        달라져 성능 지표 자체가 현실을 설명하지 못하게 된다.
        분할 이전 전체 DataFrame에 적용하는 것도 같은 이유로 금지한다.

    [이 데이터에서의 타당성]
        Adult 데이터의 불균형은 약 3.15:1(75.91% / 24.09%)로 심하지 않다.
        1:1로 맞추면 다수 클래스 약 16,900행이 버려져 학습 데이터가 절반 수준으로
        줄어든다. 따라서 이 함수는 class_weight='balanced'를 대체하는 기본 전략이
        아니라, 같은 조건에서 비교하기 위한 실험 수단으로 사용한다.

    [해석 시 주의]
        언더샘플링으로 학습한 모델은 사전확률이 인위적으로 바뀌므로
        predict_proba 값이 실제보다 높게 나온다(보정이 깨진다).
        확률값 자체를 의사결정에 쓰려면 별도 보정 또는 임계값 조정이 필요하다.
        Recall은 오르고 Precision은 내려가는 방향으로 움직이는 것이 일반적이다.

    Args:
        X: 학습 피처 DataFrame.
        y: 학습 타깃 Series (0/1 이진값).
        ratio: 남길 (다수 클래스 / 소수 클래스) 비율. 1.0이면 1:1 균형이다.
        random_state: 표본 재현성을 위한 난수 시드.
        verbose: 샘플링 전후 분포를 출력할지 여부.

    Returns:
        (X_resampled, y_resampled). 원본 인덱스를 유지한 채 행 순서만 섞여 있다.

    Raises:
        ValueError: 타깃 클래스가 2개가 아니거나 ratio가 0 이하인 경우.
    """
    if ratio <= 0:
        raise ValueError(f"ratio 는 0보다 커야 합니다: {ratio}")

    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError(f"이진 분류 타깃이 아닙니다. 클래스 수={len(counts)}")

    majority_label = counts.idxmax()
    minority_label = counts.idxmin()
    n_majority = int(counts[majority_label])
    n_minority = int(counts[minority_label])

    # 목표 개수가 현재 다수 클래스 수를 넘으면 샘플링 자체가 무의미하므로 상한을 둔다.
    n_keep = min(n_majority, int(round(n_minority * ratio)))

    majority_index = y.index[y == majority_label]
    minority_index = y.index[y == minority_label]

    rng = np.random.default_rng(random_state)
    kept_majority = rng.choice(majority_index.to_numpy(), size=n_keep, replace=False)

    # 클래스별로 이어 붙이면 앞뒤가 한 클래스로 몰리므로, 학습 전에 행 순서를 섞는다.
    resampled_index = np.concatenate([kept_majority, minority_index.to_numpy()])
    rng.shuffle(resampled_index)

    X_resampled = X.loc[resampled_index]
    y_resampled = y.loc[resampled_index]

    if verbose:
        print(
            f"    언더샘플링 전 : 다수({majority_label})={n_majority:,} / "
            f"소수({minority_label})={n_minority:,} "
            f"(총 {n_majority + n_minority:,}행)"
        )
        print(
            f"    언더샘플링 후 : 다수({majority_label})={n_keep:,} / "
            f"소수({minority_label})={n_minority:,} "
            f"(총 {len(y_resampled):,}행, "
            f"{n_majority - n_keep:,}행 제거)"
        )

    logger.info(
        "언더샘플링 완료: %d행 -> %d행 (다수 클래스 %d행 제거, ratio=%.2f)",
        n_majority + n_minority,
        len(y_resampled),
        n_majority - n_keep,
        ratio,
    )
    return X_resampled, y_resampled
