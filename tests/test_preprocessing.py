"""전처리 함수 단위 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    clean_data,
    encode_target,
    replace_missing_token,
    strip_string_columns,
    to_snake_case,
)


def make_raw_frame() -> pd.DataFrame:
    """테스트용 원본 형태의 작은 DataFrame 을 만든다."""
    return pd.DataFrame(
        {
            "age": [39, 50, 39, 28],
            "workclass": [" State-gov", " ?", " State-gov", " Private"],
            "education-num": [13, 13, 13, 9],
            "hours-per-week": [40, 13, 40, 55],
            "native-country": [
                " United-States",
                " United-States",
                " United-States",
                " Cuba",
            ],
            "income": [" <=50K", " <=50K", " <=50K", " >50K"],
        }
    )


def test_to_snake_case() -> None:
    assert to_snake_case(["education-num", "Hours-Per-Week", " native-country "]) == [
        "education_num",
        "hours_per_week",
        "native_country",
    ]


def test_strip_string_columns() -> None:
    df = strip_string_columns(make_raw_frame())
    assert df["workclass"].iloc[0] == "State-gov"
    assert df["income"].iloc[3] == ">50K"


def test_replace_missing_token() -> None:
    df = replace_missing_token(strip_string_columns(make_raw_frame()))
    assert df["workclass"].isna().sum() == 1
    assert not (df["workclass"] == "?").any()


def test_encode_target_maps_to_binary() -> None:
    df = encode_target(strip_string_columns(make_raw_frame()))
    assert set(df["income"].unique()) == {0, 1}
    assert df["income"].sum() == 1


def test_encode_target_rejects_unknown_value() -> None:
    df = strip_string_columns(make_raw_frame())
    df.loc[0, "income"] = "UNKNOWN"
    with pytest.raises(ValueError):
        encode_target(df)


def test_clean_data_removes_duplicates_and_renames() -> None:
    cleaned = clean_data(make_raw_frame(), verbose=False)

    # 1행과 3행이 완전히 같으므로 한 행이 제거되어야 한다
    assert len(cleaned) == 3
    assert "education_num" in cleaned.columns
    assert "education-num" not in cleaned.columns
    assert cleaned["income"].dtype == np.int8
    assert cleaned["workclass"].isna().sum() == 1
