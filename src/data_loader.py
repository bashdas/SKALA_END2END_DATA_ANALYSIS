"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: UCI Adult 원본 데이터를 내려받고 Pandas와 Polars의 로딩 결과를 비교한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 원본 데이터 다운로드 및 로더 비교 모듈

[처리 흐름]
1. 데이터 로딩에 필요한 의존성과 설정을 불러온다.
2. 원본 데이터가 없을 때 지정 경로로 내려받는다.
3. Pandas로 원본 데이터를 읽는다.
4. Polars로 원본 데이터를 읽고 파서 차이를 보정한다.
5. 두 로더의 로딩 시간(반복 측정 중앙값)과 데이터 형태를 비교한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-06: 로딩 시간을 5회 반복 측정의 중앙값으로 비교하도록 변경함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 데이터 로딩 의존성 및 설정
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from statistics import median  # 표준 라이브러리이며 src/statistics.py 와는 다른 모듈이다.
from typing import Any

import pandas as pd
import polars as pl

from src.config import DATA_URL, RAW_COLUMNS, RAW_DATA_PATH

logger = logging.getLogger(__name__)

# 로딩 시간 측정 반복 횟수.
# 첫 실행에는 파일 캐시 적재와 파서 초기화 비용이 섞여 들어가고, 단일 측정은
# 순간적인 시스템 부하에 그대로 흔들린다. 여러 번 재서 중앙값을 쓰면 이런 일회성
# 영향을 줄일 수 있다. 5회는 실행 시간을 크게 늘리지 않으면서 중앙값을 얻을 수 있는 값이다.
LOADER_BENCHMARK_REPEAT: int = 5


# -----------------------------------------------------------------------------
# 2. 원본 데이터 다운로드
# -----------------------------------------------------------------------------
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
    # 네트워크 예외를 실행 환경에 종속된 오류 그대로 노출하지 않고 재실행 방법과 함께 전달한다.
    except Exception as exc:
        raise RuntimeError(
            f"데이터 다운로드 실패: {exc}\n"
            f"수동으로 {url} 을 받아 {dest} 에 저장한 뒤 다시 실행하세요."
        ) from exc

    return dest


# -----------------------------------------------------------------------------
# 3. Pandas 데이터 로딩
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# 4. Polars 데이터 로딩
# -----------------------------------------------------------------------------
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
    # Pandas와 동일한 행 수를 보장하기 위해 Polars가 읽은 파일 끝의 전부-null 행을 제거한다.
    df = df.filter(~pl.all_horizontal(pl.all().is_null()))
    # Polars에는 skipinitialspace 옵션이 없어 문자열 컬럼을 로딩 후 정규화한다.
    return df.with_columns(pl.col(pl.String).str.strip_chars())


# -----------------------------------------------------------------------------
# 5. 로더 성능 및 결과 비교
# -----------------------------------------------------------------------------
def measure_load_seconds(
    loader: Callable[[Path], Any],
    path: Path,
    repeat: int = LOADER_BENCHMARK_REPEAT,
) -> tuple[float, Any]:
    """로더를 여러 번 실행해 소요 시간의 중앙값과 마지막 결과를 돌려준다.

    Args:
        loader: 경로 하나를 받아 DataFrame 을 반환하는 로딩 함수.
        path: 원본 데이터 경로.
        repeat: 측정 반복 횟수.

    Returns:
        (소요 시간 중앙값(초), 마지막 실행이 반환한 DataFrame)
    """
    durations: list[float] = []
    frame: Any = None
    for _ in range(repeat):
        start = time.perf_counter()
        frame = loader(path)
        durations.append(time.perf_counter() - start)
    return median(durations), frame


def compare_loaders(path: Path = RAW_DATA_PATH) -> dict[str, object]:
    """Pandas 와 Polars 의 로딩 시간·shape 를 비교하고 결과를 출력한다.

    각 로더를 LOADER_BENCHMARK_REPEAT 회 실행한 뒤 중앙값으로 비교한다.
    비교 범위는 파일 로딩까지이며, 로딩 이후 연산 성능은 다루지 않는다.

    Args:
        path: 원본 데이터 경로.

    Returns:
        로더별 소요 시간(중앙값), shape, shape 일치 여부, 상대 속도를 담은 딕셔너리이다.
    """
    pandas_sec, pdf = measure_load_seconds(load_with_pandas, path)
    polars_sec, pldf = measure_load_seconds(load_with_polars, path)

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

    print(f"  측정 방식 : 각 로더 {LOADER_BENCHMARK_REPEAT}회 실행 후 중앙값")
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
