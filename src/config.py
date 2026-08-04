"""프로젝트 경로, 데이터 스키마 및 분석 설정값을 관리한다."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"
TEMPLATE_DIR = PROJECT_ROOT / "templates"

RAW_DATA_PATH = RAW_DIR / "adult.data"
PROCESSED_DATA_PATH = PROCESSED_DIR / "adult_cleaned.csv"

STATIC_CHART_PATH = OUTPUT_DIR / "adult_eda_dashboard.png"
INTERACTIVE_CHART_PATH = OUTPUT_DIR / "income_rate_by_occupation.html"
DESCRIPTIVE_STATS_PATH = OUTPUT_DIR / "descriptive_statistics.csv"
CORRELATION_PATH = OUTPUT_DIR / "correlation_matrix.csv"
DATA_QUALITY_PATH = OUTPUT_DIR / "data_quality_summary.csv"
MODEL_METRICS_PATH = OUTPUT_DIR / "model_metrics.json"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "confusion_matrix.csv"
MODEL_PATH = MODEL_DIR / "adult_income_pipeline.joblib"
REPORT_PATH = PROJECT_ROOT / "report.md"
PIPELINE_LOG_PATH = LOG_DIR / "pipeline.log"

DEFAULT_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
)
DATA_URL = os.getenv("ADULT_DATA_URL", DEFAULT_DATA_URL)

RANDOM_STATE = 42
SIGNIFICANCE_LEVEL = 0.05
TEST_SIZE = 0.2
VISUAL_SAMPLE_SIZE = 20_000

ADULT_COLUMNS = [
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

NUMERIC_FEATURES = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

TARGET_COLUMN = "income"


def ensure_project_directories() -> None:
    """파이프라인 실행에 필요한 폴더를 모두 생성합니다."""
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        OUTPUT_DIR,
        MODEL_DIR,
        LOG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
