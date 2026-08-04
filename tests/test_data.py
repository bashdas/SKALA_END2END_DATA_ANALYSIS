"""데이터 정제 함수의 기본 동작을 검증합니다."""

import pandas as pd
import polars as pl

from src.data import clean_pandas, clean_polars


def test_clean_pandas_normalizes_missing_and_removes_duplicates():
    frame = pd.DataFrame(
        {
            "age": [25, 25, 42, None],
            "workclass": [" Private ", " Private ", " ? ", None],
            "income": [" <=50K ", " <=50K ", " >50K ", None],
        }
    )

    cleaned, quality = clean_pandas(frame)

    assert len(cleaned) == 2
    assert quality["duplicates_removed"] == 1
    assert pd.isna(cleaned.loc[1, "workclass"])
    assert cleaned["income"].tolist() == ["<=50K", ">50K"]


def test_clean_polars_reports_rows_actually_removed_as_duplicates():
    frame = pl.DataFrame(
        {
            "age": [25, 25, 42, None],
            "workclass": [" Private ", " Private ", " ? ", None],
            "income": [" <=50K ", " <=50K ", " >50K ", None],
        }
    )

    cleaned, quality = clean_polars(frame)

    assert cleaned.height == 2
    assert quality["duplicates_removed"] == 1
    assert quality["rows_before"] == 4
