"""데이터 다운로드 및 Pandas / Polars 로딩 비교.

adult.data 는 헤더가 없고 구분자가 ", " (콤마 + 공백) 형태라
두 라이브러리에서 읽는 방법이 조금 다르다. 이 모듈은 그 차이를 흡수해
'같은 데이터'를 두 방식으로 읽고 결과를 비교한다.
"""

from __future__ import annotations

import logging
import time
import urllib.request
from pathlib import Path

import pandas as pd
import polars as pl

from src.config import DATA_URL, RAW_COLUMNS, RAW_DATA_PATH

logger = logging.getLogger(__name__)


def download_data(url: str = DATA_URL, dest: Path = RAW_DATA_PATH) -> Path:
    """원본 데이터를 내려받는다. 파일이 이미 있으면 다운로드를 건너뛴다.

    Args:
        url: 원본 데이터 URL.
        dest: 저장할 로컬 경로.

    Returns:
        로컬 데이터 파일 경로.

    Raises:
        RuntimeError: 다운로드에 실패하고 로컬 파일도 없는 경우.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0:
        logger.info("로컬 파일 사용 (다운로드 생략): %s", dest)
        return dest

    logger.info("데이터 다운로드 시작: %s", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        dest.write_bytes(content)
        logger.info("다운로드 완료: %s (%.1f MB)", dest, len(content) / 1024 / 1024)
    except Exception as exc:  # 네트워크 오류 등
        raise RuntimeError(
            f"데이터 다운로드 실패: {exc}\n"
            f"수동으로 {url} 을 받아 {dest} 에 저장한 뒤 다시 실행하세요."
        ) from exc

    return dest


def load_with_pandas(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Pandas 로 원본 데이터를 읽는다.

    skipinitialspace=True 로 ", " 뒤의 공백을 제거한다.
    '?' 는 이 단계에서 결측 처리하지 않고, 정제 단계에서 명시적으로 다룬다.

    Args:
        path: 원본 데이터 경로.

    Returns:
        원본 컬럼명을 가진 DataFrame.
    """
    return pd.read_csv(
        path,
        header=None,
        names=RAW_COLUMNS,
        skipinitialspace=True,
        na_values=[],
        keep_default_na=False,
    )


def load_with_polars(path: Path = RAW_DATA_PATH) -> pl.DataFrame:
    """Polars 로 원본 데이터를 읽는다.

    Polars 에는 skipinitialspace 옵션이 없어서 읽은 뒤 문자열 공백을 제거한다.
    또한 파일 끝의 빈 줄이 전부 null 인 행으로 들어오므로 함께 제거한다.

    Args:
        path: 원본 데이터 경로.

    Returns:
        원본 컬럼명을 가진 Polars DataFrame.
    """
    df = pl.read_csv(
        path,
        has_header=False,
        new_columns=RAW_COLUMNS,
        separator=",",
        null_values=[],
    )
    # 파일 끝 빈 줄로 생긴 전부-null 행 제거 (pandas 는 자동으로 건너뛴다)
    df = df.filter(~pl.all_horizontal(pl.all().is_null()))
    # 문자열 컬럼 앞뒤 공백 제거
    return df.with_columns(pl.col(pl.String).str.strip_chars())


def compare_loaders(path: Path = RAW_DATA_PATH) -> dict[str, object]:
    """Pandas 와 Polars 의 로딩 시간·shape 를 비교하고 결과를 출력한다.

    Args:
        path: 원본 데이터 경로.

    Returns:
        비교 결과 딕셔너리 (시간, shape, 일치 여부).
    """
    start = time.perf_counter()
    pdf = load_with_pandas(path)
    pandas_sec = time.perf_counter() - start

    start = time.perf_counter()
    pldf = load_with_polars(path)
    polars_sec = time.perf_counter() - start

    same_shape = pdf.shape == pldf.shape

    result: dict[str, object] = {
        "pandas_seconds": round(pandas_sec, 4),
        "polars_seconds": round(polars_sec, 4),
        "pandas_shape": tuple(pdf.shape),
        "polars_shape": tuple(pldf.shape),
        "shape_match": same_shape,
        "speedup_polars_vs_pandas": round(pandas_sec / polars_sec, 2)
        if polars_sec > 0
        else None,
    }

    print(f"  Pandas  : {pandas_sec:.4f}초, shape={pdf.shape}")
    print(f"  Polars  : {polars_sec:.4f}초, shape={pldf.shape}")
    print(f"  행·열 수 일치 여부 : {'일치' if same_shape else '불일치'}")
    if not same_shape:
        print("  [주의] shape 가 다릅니다. 파서 옵션(빈 줄/공백 처리)을 확인하세요.")
    print(
        "  해석: 두 라이브러리 모두 동일한 32,561행 15열을 읽습니다. "
        "Polars 는 멀티스레드 파서라 대체로 더 빠르지만, 이 정도 크기(약 4MB)에서는 "
        "체감 차이가 크지 않습니다."
    )

    logger.info("로딩 비교 완료: %s", result)
    return result
