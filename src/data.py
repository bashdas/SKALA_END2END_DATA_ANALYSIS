"""Adult 데이터를 준비하고 Pandas·Polars 로딩 및 정제를 수행한다."""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ADULT_COLUMNS


def download_dataset(url: str, output_path: Path) -> Path:
    """UCI Adult 데이터셋을 다운로드합니다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            output_path.write_bytes(response.read())
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(
            "데이터 다운로드에 실패했습니다. 인터넷 연결을 확인하거나 "
            f"Adult 원본 파일을 '{output_path}'에 수동 배치하세요: {error}"
        ) from error

    if output_path.stat().st_size == 0:
        raise RuntimeError("다운로드한 데이터 파일이 비어 있습니다.")

    return output_path


def ensure_dataset(
    data_path: Path,
    data_url: str,
    *,
    allow_download: bool = True,
) -> Path:
    """로컬 원본 파일을 확인하고, 없으면 선택적으로 다운로드합니다."""
    if data_path.exists() and data_path.stat().st_size > 0:
        return data_path

    if not allow_download:
        raise FileNotFoundError(f"원본 데이터가 없습니다: {data_path}")

    return download_dataset(data_url, data_path)


def load_with_pandas(data_path: Path) -> tuple[pd.DataFrame, float]:
    """Adult 원본 데이터를 Pandas DataFrame으로 읽고 시간을 반환합니다."""
    started = time.perf_counter()

    try:
        frame = pd.read_csv(
            data_path,
            header=None,
            names=ADULT_COLUMNS,
            na_values=["?", " ?"],
            skipinitialspace=True,
        )
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise RuntimeError(
            f"Pandas가 원본 데이터를 읽지 못했습니다: {error}"
        ) from error

    elapsed = time.perf_counter() - started
    validate_columns(frame.columns)
    return frame, elapsed


def load_with_polars(data_path: Path) -> tuple[Any, float]:
    """Adult 원본 데이터를 Polars DataFrame으로 읽고 시간을 반환합니다."""
    try:
        import polars as pl
    except ImportError as error:
        raise RuntimeError(
            "Polars가 설치되어 있지 않습니다. "
            "'python -m pip install -r requirements.txt'를 실행하세요."
        ) from error

    started = time.perf_counter()

    try:
        frame = pl.read_csv(
            data_path,
            has_header=False,
            new_columns=ADULT_COLUMNS,
            separator=",",
            null_values=["?", " ?"],
            infer_schema_length=10_000,
        )
    except Exception as error:
        raise RuntimeError(
            f"Polars가 원본 데이터를 읽지 못했습니다: {error}"
        ) from error

    elapsed = time.perf_counter() - started
    validate_columns(frame.columns)
    return frame, elapsed


def validate_columns(columns: list[str] | pd.Index) -> None:
    """필수 열이 모두 존재하는지 검사합니다."""
    missing = set(ADULT_COLUMNS) - set(columns)
    if missing:
        raise ValueError(f"필수 열이 없습니다: {sorted(missing)}")


def clean_pandas(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    문자열 공백과 결측 표시를 정리하고 완전 중복 행을 제거합니다.

    결측치는 모델 Pipeline의 SimpleImputer에서 처리하므로 여기에서는
    임의로 값을 채우지 않고 결측 상태를 보존합니다.
    """
    cleaned = frame.copy()

    string_columns = cleaned.select_dtypes(include=["object", "string"]).columns

    for column in string_columns:
        cleaned[column] = (
            cleaned[column]
            .astype("string")
            .str.strip()
            .replace({"?": pd.NA, "": pd.NA})
        )

    # Adult 테스트셋에 붙을 수 있는 마침표도 함께 정규화합니다.
    cleaned["income"] = cleaned["income"].str.replace(".", "", regex=False).str.strip()

    # Pandas는 보통 빈 줄을 건너뛰지만, 엔진별 결과를 확실히 맞추기 위해
    # 모든 열이 결측치인 빈 행을 명시적으로 제거합니다.
    cleaned = cleaned.dropna(how="all").reset_index(drop=True)

    duplicate_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    quality = {
        "rows_before": int(len(frame)),
        "rows_after": int(len(cleaned)),
        "duplicates_removed": duplicate_count,
        "missing_values_after": int(cleaned.isna().sum().sum()),
    }
    return cleaned, quality


def clean_polars(frame: Any) -> tuple[Any, dict[str, int]]:
    """Polars에서도 동일하게 문자열 정리와 완전 중복 제거를 수행합니다."""
    try:
        import polars as pl
    except ImportError as error:
        raise RuntimeError("Polars가 설치되어 있지 않습니다.") from error

    string_columns = [
        name for name, dtype in frame.schema.items() if dtype == pl.String
    ]

    expressions = []
    for column in string_columns:
        stripped = pl.col(column).str.strip_chars()
        expressions.append(
            pl.when(stripped.is_in(["?", ""]))
            .then(None)
            .otherwise(stripped)
            .alias(column)
        )

    cleaned = frame.with_columns(expressions)

    # income의 끝 마침표를 제거하여 Pandas 처리와 맞춥니다.
    cleaned = cleaned.with_columns(
        pl.col("income").str.replace(r"\.$", "").str.strip_chars().alias("income")
    )

    # UCI 원본 파일 끝의 공백 줄을 Polars가 모든 열이 null인 한 행으로
    # 읽을 수 있습니다. 하나 이상의 값이 존재하는 행만 남겨 Pandas와
    # 동일한 정제 기준을 적용합니다.
    non_empty_row = pl.any_horizontal(
        *[pl.col(column).is_not_null() for column in cleaned.columns]
    )
    cleaned = cleaned.filter(non_empty_row)

    rows_before_deduplication = cleaned.height
    cleaned = cleaned.unique(maintain_order=True)
    duplicate_count = rows_before_deduplication - cleaned.height

    null_count_frame = cleaned.null_count()
    missing_total = int(sum(null_count_frame.row(0)))

    quality = {
        "rows_before": int(frame.height),
        "rows_after": int(cleaned.height),
        "duplicates_removed": duplicate_count,
        "missing_values_after": missing_total,
    }
    return cleaned, quality


def compare_engine_results(
    pandas_frame: pd.DataFrame,
    polars_frame: Any,
) -> None:
    """Pandas와 Polars 정제 결과의 행·열 크기가 같은지 확인합니다."""
    pandas_shape = pandas_frame.shape
    polars_shape = polars_frame.shape

    if pandas_shape != polars_shape:
        raise ValueError(
            "Pandas와 Polars 정제 결과 크기가 다릅니다: "
            f"Pandas={pandas_shape}, Polars={polars_shape}"
        )


def save_processed_data(frame: pd.DataFrame, output_path: Path) -> Path:
    """정제된 데이터를 processed 폴더에 CSV로 저장합니다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return output_path
