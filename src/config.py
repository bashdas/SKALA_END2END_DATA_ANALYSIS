"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: 프로젝트 전역에서 공유하는 경로, 상수, Feature Set, 로깅 설정을 중앙 관리한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 전역 설정 및 공통 출력 유틸리티

[처리 흐름]
1. 필요한 표준 라이브러리를 불러온다.
2. 데이터 및 산출물 경로를 정의한다.
3. 데이터 소스와 원본 스키마를 정의한다.
4. 모델링 상수와 Feature Set을 정의한다.
5. 출력 폴더 생성과 로깅 보조 함수를 제공한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 공통 의존성
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
import sys
from pathlib import Path

# -----------------------------------------------------------------------------
# 2. 프로젝트 경로 설정
# -----------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"

OUTPUT_DIR: Path = PROJECT_ROOT / "output"
IMAGE_DIR: Path = OUTPUT_DIR / "images"
INTERACTIVE_DIR: Path = OUTPUT_DIR / "interactive"
METRICS_DIR: Path = OUTPUT_DIR / "metrics"
MODEL_DIR: Path = OUTPUT_DIR / "models"

RAW_DATA_PATH: Path = RAW_DIR / "adult.data"
PROCESSED_DATA_PATH: Path = PROCESSED_DIR / "adult_clean.parquet"
METRICS_JSON_PATH: Path = METRICS_DIR / "model_metrics.json"
METRICS_CSV_PATH: Path = METRICS_DIR / "model_metrics.csv"
DATA_QUALITY_CSV_PATH: Path = METRICS_DIR / "data_quality_summary.csv"
DESCRIPTIVE_CSV_PATH: Path = METRICS_DIR / "descriptive_statistics.csv"
CORRELATION_CSV_PATH: Path = METRICS_DIR / "correlation_matrix.csv"
WORK_HOURS_SUMMARY_CSV_PATH: Path = METRICS_DIR / "work_hours_group_summary.csv"
CAPITAL_ACTIVITY_CSV_PATH: Path = METRICS_DIR / "capital_activity_summary.csv"
CONFUSION_MATRICES_CSV_PATH: Path = METRICS_DIR / "confusion_matrices.csv"
TEST_PREDICTIONS_CSV_PATH: Path = METRICS_DIR / "test_predictions.csv"
MODEL_PATH: Path = MODEL_DIR / "adult_income_pipeline.joblib"
LOG_PATH: Path = OUTPUT_DIR / "run.log"

ALL_DIRS: tuple[Path, ...] = (
    RAW_DIR,
    PROCESSED_DIR,
    IMAGE_DIR,
    INTERACTIVE_DIR,
    METRICS_DIR,
    MODEL_DIR,
)

# -----------------------------------------------------------------------------
# 3. 데이터 소스 및 원본 스키마
# -----------------------------------------------------------------------------
DATA_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
)

# adult.data 는 헤더가 없으므로 컬럼명을 직접 지정한다.
# 원본 표기는 하이픈이지만, 로딩 직후 snake_case 로 통일한다.
RAW_COLUMNS: list[str] = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

TARGET_COLUMN: str = "income"
# Adult 원본 데이터가 결측을 문자열로 표현하므로 실제 NaN 변환 기준을 상수화한다.
MISSING_TOKEN: str = "?"

# -----------------------------------------------------------------------------
# 4. 모델링 상수 및 Feature Set
# -----------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
ROUND_DIGITS: int = 4

# 언더샘플링 후 남길 (다수 클래스 / 소수 클래스) 비율이다.
# 1.0 은 완전한 1:1 균형을 의미한다.
# 원본 불균형은 약 3.15:1(75.91% / 24.09%)로 심한 편이 아니므로,
# 1:1 로 맞추면 다수 클래스 약 16,900행이 버려진다는 점을 감안해 해석해야 한다.
UNDERSAMPLE_RATIO: float = 1.0

# education과 education_num은 동일한 학력 정보를 중복 표현하므로 수치형 표현만 사용한다.
# fnlwgt는 개인 특성보다 조사 가중치에 가까워 제외 모델을 별도로 비교한다.
# race와 sex는 민감 변수이므로 포함 여부를 Feature Set으로 명시적으로 분리한다.
NUMERIC_FEATURES_FULL: list[str] = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

CATEGORICAL_FEATURES_FULL: list[str] = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

# Feature Set A: 전체 기본 변수 (education 만 제외)
FEATURE_SET_A: dict[str, list[str]] = {
    "numeric": NUMERIC_FEATURES_FULL,
    "categorical": CATEGORICAL_FEATURES_FULL,
}

# Feature Set B: 민감 변수(race, sex)와 조사 가중치(fnlwgt) 제외 -> 기본 모델
FEATURE_SET_B: dict[str, list[str]] = {
    "numeric": [c for c in NUMERIC_FEATURES_FULL if c != "fnlwgt"],
    "categorical": [
        c for c in CATEGORICAL_FEATURES_FULL if c not in {"race", "sex"}
    ],
}

# Feature Set C: B에 자본이득·손실 발생 여부만 추가한 비교용 파생변수 모델
FEATURE_SET_C: dict[str, list[str]] = {
    "numeric": FEATURE_SET_B["numeric"] + ["has_capital_gain", "has_capital_loss"],
    "categorical": FEATURE_SET_B["categorical"],
}

FEATURE_SETS: dict[str, dict[str, list[str]]] = {
    "A_full": FEATURE_SET_A,
    "B_no_sensitive": FEATURE_SET_B,
    "C_engineered": FEATURE_SET_C,
}

# 1차 구현에서 joblib 으로 저장할 기본 조합.
# (성능 기준 자동 선택은 특정 지표를 미리 고정하는 셈이므로 2차로 미룬다.)
DEFAULT_FEATURE_SET: str = "B_no_sensitive"
DEFAULT_MODEL: str = "logistic_regression"

# 시각화 공통 설정
FIG_DPI: int = 120
SEABORN_STYLE: str = "whitegrid"
SEABORN_PALETTE: str = "Set2"


# -----------------------------------------------------------------------------
# 5. 폴더 생성 및 로깅 보조 함수
# -----------------------------------------------------------------------------
def ensure_directories() -> None:
    """프로젝트에서 사용하는 모든 출력 폴더를 준비한다.

    기존 폴더가 있어도 오류를 발생시키지 않아 반복 실행이 가능하도록 한다.
    """
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """콘솔과 output/run.log 에 동시에 기록하는 로거를 만든다.

    Args:
        level: 로깅 레벨 (기본 INFO).

    Returns:
        설정이 완료된 루트 로거.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(level)
    # Notebook이나 테스트에서 재호출해도 로그가 중복 출력되지 않도록 기존 핸들러를 제거한다.
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


def section(title: str) -> None:
    """실행 로그에서 단계 경계를 식별할 수 있도록 제목과 구분선을 출력한다.

    Args:
        title: 현재 실행 단계의 제목이다.
    """
    line = "=" * 70
    print(f"\n{line}\n  {title}\n{line}")
