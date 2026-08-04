"""프로젝트 전역 설정: 경로, 상수, 컬럼 정의, 로깅.

이 파일 하나만 고치면 경로/난수시드/피처 구성을 전부 바꿀 수 있도록
'설정값'을 한곳에 모아 둔다.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# 1. 경로 설정 (pathlib.Path 사용)
# --------------------------------------------------------------------------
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

# --------------------------------------------------------------------------
# 2. 데이터 소스
# --------------------------------------------------------------------------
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
MISSING_TOKEN: str = "?"  # Adult 데이터에서 결측을 뜻하는 문자열

# --------------------------------------------------------------------------
# 3. 모델링 상수
# --------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
ROUND_DIGITS: int = 4

# --------------------------------------------------------------------------
# 4. Feature Set 정의
#
#  - education(문자열)과 education_num(숫자)은 같은 정보의 다른 표현이므로
#    두 모델 모두에서 education 을 제외하고 education_num 만 사용한다.
#  - fnlwgt 는 인구조사 가중치라 개인 소득의 설명 변수로 보기 어렵다.
#  - race, sex 는 민감 변수이므로 포함 여부를 Feature Set 으로 명확히 구분한다.
# --------------------------------------------------------------------------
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

FEATURE_SETS: dict[str, dict[str, list[str]]] = {
    "A_full": FEATURE_SET_A,
    "B_no_sensitive": FEATURE_SET_B,
}

# 1차 구현에서 joblib 으로 저장할 기본 조합.
# (성능 기준 자동 선택은 특정 지표를 미리 고정하는 셈이므로 2차로 미룬다.)
DEFAULT_FEATURE_SET: str = "B_no_sensitive"
DEFAULT_MODEL: str = "logistic_regression"

# 시각화 공통 설정
FIG_DPI: int = 120
SEABORN_STYLE: str = "whitegrid"
SEABORN_PALETTE: str = "Set2"


# --------------------------------------------------------------------------
# 5. 폴더 생성 / 로깅
# --------------------------------------------------------------------------
def ensure_directories() -> None:
    """프로젝트에서 사용하는 출력 폴더를 없으면 생성한다."""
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
    logger.handlers.clear()  # 중복 실행 시 핸들러가 쌓이는 것을 방지

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


def section(title: str) -> None:
    """실행 로그를 읽기 쉽게 구분선과 함께 단계 제목을 출력한다."""
    line = "=" * 70
    print(f"\n{line}\n  {title}\n{line}")
