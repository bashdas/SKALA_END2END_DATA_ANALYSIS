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
- 2026-08-06: 기준 Feature Set에서 한 항목씩만 바꾸는 파생변수 실험 구성을 도입함.
- 2026-08-06: marital_group 단독 효과 측정용 Feature Set과 요약표 경로를 추가함.
- 2026-08-06: 실험 종료 후 Feature Set을 A_full / B_final 두 개로 확정하고,
              최종 저장 모델을 B_final + Balanced Logistic Regression 으로 선정함.
- 2026-08-06: 민감 변수 격차 검증용 요약표 경로를 추가함.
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
MARITAL_GROUP_SUMMARY_CSV_PATH: Path = METRICS_DIR / "marital_group_summary.csv"
# 민감 변수(sex, race)의 소득 격차를 데이터로 확인하기 위한 요약표 경로이다.
SEX_INCOME_SUMMARY_CSV_PATH: Path = METRICS_DIR / "sex_income_summary.csv"
RACE_INCOME_SUMMARY_CSV_PATH: Path = METRICS_DIR / "race_income_summary.csv"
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

# [marital 변수 표현이 두 Feature Set에서 다른 것은 의도된 설계다]
#   - A_full : 격차 설명용이라 원본 marital_status 를 그대로 유지한다.
#              7개 범주별 차이를 있는 그대로 제시해야 하므로 축약하지 않는다.
#   - B_final: 실무 활용용이라 marital_group 으로 축약한다.
#              해석이 단순해지고 One-Hot 차원이 줄며, 성능 손실은 거의 없음을 실험으로 확인했다.

# Feature Set A_full: 전체 기본 변수 (education 만 제외)
# race·sex·fnlwgt 와 원본 marital_status 를 포함한 기준선으로, 집단 간 격차 설명에 사용한다.
FEATURE_SET_A: dict[str, list[str]] = {
    "numeric": NUMERIC_FEATURES_FULL,
    "categorical": CATEGORICAL_FEATURES_FULL,
}

# Feature Set B_final: 최종 활용 구성.
# A에서 민감 변수(race, sex)와 조사 가중치(fnlwgt)를 제외하고,
# 원본 marital_status 대신 3범주로 축약한 marital_group 을 사용한다.
# 자본 변수는 원본 capital_gain·capital_loss 를 그대로 쓴다.
# net_capital 과 has_capital_gain / has_capital_loss 는 EDA·상관 분석의 근거로만 남기고
# 모델에는 투입하지 않는다. (실험에서 성능 이득이 확인되지 않았다.)
FEATURE_SET_B_FINAL: dict[str, list[str]] = {
    "numeric": [c for c in NUMERIC_FEATURES_FULL if c != "fnlwgt"],
    "categorical": [
        c
        for c in CATEGORICAL_FEATURES_FULL
        if c not in {"race", "sex", "marital_status"}
    ]
    + ["marital_group"],
}

FEATURE_SETS: dict[str, dict[str, list[str]]] = {
    "A_full": FEATURE_SET_A,
    "B_final": FEATURE_SET_B_FINAL,
}

# [최종 저장 모델 선정 근거]
# 활용 컨셉(1차 스크리닝, 미탐 최소화)상 Recall 을 우선한다.
# RF+undersample 이 Recall·F2 는 최고였으나 오탐이 많고 다수 클래스 정보를 버려
# 최종 저장 모델로는 공격적이다. Balanced LR 은 전체 데이터를 쓰면서 Recall 이
# 충분히 높고(0.857) 계수 해석·임계값 조정이 가능해 최종 저장 모델로 선정한다.
# HGB 는 종합 성능 최우수 모델로 비교표에 남긴다.
DEFAULT_FEATURE_SET: str = "B_final"
DEFAULT_MODEL: str = "logistic_regression_balanced"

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
