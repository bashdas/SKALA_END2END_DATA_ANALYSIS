"""Adult Census Income 전체 분석 파이프라인.

실행 한 번으로 다음 작업을 수행한다.
1. UCI 원본 데이터 다운로드 및 Pandas/Polars 로딩 결과 비교
2. 결측치·중복 처리와 기본 EDA
3. Seaborn 정적 차트와 Plotly 인터랙티브 차트 생성
4. 기술통계·상관계수·Welch 독립표본 t-test 수행
5. 전처리와 로지스틱 회귀를 결합한 sklearn Pipeline 학습/평가/저장
6. 모든 결과를 report.md로 자동 작성
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# GUI가 없는 실행 환경에서도 PNG를 저장할 수 있도록 백엔드를 먼저 지정한다.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import seaborn as sns
from scipy.stats import ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
COLS = [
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
NUMERIC_COLS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]
TARGET = "income"
POSITIVE_LABEL = ">50K"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adult Census Income end-to-end analysis")
    parser.add_argument("--data-url", default=DATA_URL, help="원본 Adult data URL")
    parser.add_argument("--data-path", default="data/raw/adult.data", help="원본 저장 경로")
    parser.add_argument("--output-dir", default="outputs", help="표와 차트 저장 폴더")
    parser.add_argument("--model-path", default="models/adult_income_pipeline.joblib")
    parser.add_argument("--report-path", default="report.md")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="로컬 원본이 있어도 다시 다운로드",
    )
    return parser.parse_args()


def download_data(url: str, destination: Path, force: bool = False) -> None:
    """재현 가능하도록 URL 데이터를 로컬에 한 번 저장한다."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"[데이터] 기존 파일 사용: {destination}")
        return

    print(f"[데이터] 다운로드: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        destination.write_bytes(response.read())
    print(f"[데이터] 저장 완료: {destination}")


def load_with_pandas(path: Path) -> pd.DataFrame:
    """Pandas로 원본을 읽는다.

    skipinitialspace=True 적용 후 물음표는 ' ?'가 아니라 '?'가 되므로 둘 다
    결측치 후보로 지정한다. 범주형 문자열의 양쪽 공백도 추가로 제거한다.
    """
    frame = pd.read_csv(
        path,
        header=None,
        names=COLS,
        na_values=["?", " ?"],
        skipinitialspace=True,
    )
    object_cols = frame.select_dtypes(include="object").columns
    frame[object_cols] = frame[object_cols].apply(lambda col: col.str.strip())
    return frame


def load_with_polars(path: Path) -> pl.DataFrame:
    """Polars로 동일 원본을 직접 읽고 Pandas와 같은 규칙으로 정리한다."""
    frame = pl.read_csv(
        path,
        has_header=False,
        new_columns=COLS,
        null_values=["?", " ?"],
        infer_schema_length=10_000,
    )

    # Polars에는 Pandas의 skipinitialspace와 정확히 같은 옵션이 없으므로
    # 문자열 열을 strip한 뒤 남아 있는 '?'를 null로 바꾼다.
    string_cols = [name for name, dtype in frame.schema.items() if dtype == pl.String]
    if string_cols:
        frame = frame.with_columns(
            [
                pl.when(pl.col(col).str.strip_chars() == "?")
                .then(None)
                .otherwise(pl.col(col).str.strip_chars())
                .alias(col)
                for col in string_cols
            ]
        )
    # UCI 파일 마지막의 공백 줄을 Polars가 완전-null 행으로 읽을 수 있다.
    # Pandas와 같은 기준이 되도록 모든 열이 null인 행만 제거한다.
    frame = frame.filter(~pl.all_horizontal(pl.all().is_null()))
    # null이 섞인 CSV에서 일부 수치 열이 문자열로 추론될 수 있어 명시적으로 맞춘다.
    frame = frame.with_columns([pl.col(col).cast(pl.Int64, strict=False) for col in NUMERIC_COLS])
    return frame


def compare_engines(pandas_df: pd.DataFrame, polars_df: pl.DataFrame) -> dict[str, Any]:
    """두 엔진의 행/열 수, 결측치 수, 중복 수를 같은 기준으로 비교한다."""
    pandas_missing = int(pandas_df.isna().sum().sum())
    polars_missing = int(polars_df.null_count().sum_horizontal().item())
    pandas_duplicates = int(pandas_df.duplicated().sum())
    polars_duplicates = polars_df.height - polars_df.unique().height

    comparison = {
        "Pandas shape": str(pandas_df.shape),
        "Polars shape": str(polars_df.shape),
        "Pandas missing cells": pandas_missing,
        "Polars missing cells": polars_missing,
        "Pandas duplicate rows": pandas_duplicates,
        "Polars duplicate rows": polars_duplicates,
        "Shapes match": pandas_df.shape == polars_df.shape,
        "Missing counts match": pandas_missing == polars_missing,
    }
    return comparison


def prepare_eda_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, int]:
    """EDA용 데이터에서 중복을 제거하고 결측치를 명시적인 규칙으로 채운다.

    - 중복 행: 같은 관측치의 과대표현을 막기 위해 제거
    - 수치형: 극단값에 덜 민감한 중앙값으로 대치
    - 범주형: 최빈값으로 대치(해당 열이 전부 결측이면 'Unknown')

    ML에는 이 완성 데이터를 그대로 넣지 않는다. ML 함수 안에서 분할 후
    Pipeline이 대치하도록 하여 test 정보가 train 전처리에 새지 않게 한다.
    """
    duplicate_count = int(raw_df.duplicated().sum())
    frame = raw_df.drop_duplicates().copy()
    missing_before = frame.isna().sum()

    for col in NUMERIC_COLS:
        frame[col] = frame[col].fillna(frame[col].median())

    categorical_cols = [col for col in frame.columns if col not in NUMERIC_COLS]
    for col in categorical_cols:
        mode = frame[col].mode(dropna=True)
        fill_value = mode.iloc[0] if not mode.empty else "Unknown"
        frame[col] = frame[col].fillna(fill_value)

    return frame, missing_before, duplicate_count


def run_eda(eda_df: pd.DataFrame, output_dir: Path) -> dict[str, Any]:
    """기본 EDA 표를 계산하고 CSV로 저장한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    numeric_summary = (
        eda_df[NUMERIC_COLS]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
    )

    correlation_input = eda_df[NUMERIC_COLS].copy()
    correlation_input["income_binary"] = (eda_df[TARGET] == POSITIVE_LABEL).astype(int)
    correlation = correlation_input.corr(method="pearson")
    income_counts = eda_df[TARGET].value_counts().sort_index()

    numeric_summary.to_csv(output_dir / "descriptive_statistics.csv", encoding="utf-8-sig")
    correlation.to_csv(output_dir / "correlation_matrix.csv", encoding="utf-8-sig")
    income_counts.rename("count").to_csv(output_dir / "income_counts.csv", encoding="utf-8-sig")

    return {
        "numeric_summary": numeric_summary,
        "correlation": correlation,
        "income_counts": income_counts,
    }


def create_visualizations(eda_df: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    """Seaborn PNG 1개와 Plotly HTML 1개를 생성한다."""
    sns.set_theme(style="whitegrid")

    # 정적 차트: 소득 그룹별 나이 분포를 한 그림에서 비교한다.
    static_path = output_dir / "seaborn_age_distribution.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(
        data=eda_df,
        x="age",
        hue=TARGET,
        bins=30,
        stat="density",
        common_norm=False,
        element="step",
        alpha=0.35,
        ax=ax,
    )
    ax.set_title("Age Distribution by Income Group")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(static_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 인터랙티브 차트: 점에 마우스를 올려 그룹별 근무시간 분포를 탐색한다.
    interactive_path = output_dir / "plotly_hours_by_income.html"
    plotly_fig = px.box(
        eda_df,
        x=TARGET,
        y="hours-per-week",
        color=TARGET,
        points="outliers",
        title="Weekly Work Hours by Income Group",
        labels={TARGET: "Income group", "hours-per-week": "Hours per week"},
        category_orders={TARGET: ["<=50K", ">50K"]},
    )
    plotly_fig.update_layout(showlegend=False)
    # 인터넷 연결 없이도 발표장에서 열 수 있도록 Plotly JS를 HTML에 포함한다.
    plotly_fig.write_html(interactive_path, include_plotlyjs=True)

    return static_path, interactive_path


def run_t_test(eda_df: pd.DataFrame, alpha: float = 0.05) -> dict[str, Any]:
    """소득 그룹 간 주당 근무시간 평균 차이를 Welch t-test로 검정한다.

    등분산을 미리 가정하기 어려우므로 scipy.stats.ttest_ind에서
    equal_var=False를 사용한다. 두 집단은 서로 다른 사람이므로 독립표본이다.
    """
    low = eda_df.loc[eda_df[TARGET] == "<=50K", "hours-per-week"].dropna()
    high = eda_df.loc[eda_df[TARGET] == ">50K", "hours-per-week"].dropna()
    result = ttest_ind(low, high, equal_var=False, nan_policy="omit")
    p_value = float(result.pvalue)
    return {
        "variable": "hours-per-week",
        "group_low_n": int(low.size),
        "group_high_n": int(high.size),
        "group_low_mean": float(low.mean()),
        "group_high_mean": float(high.mean()),
        "t_statistic": float(result.statistic),
        "p_value": p_value,
        "alpha": alpha,
        "significant": p_value < alpha,
    }


def train_model(
    raw_deduplicated_df: pd.DataFrame,
    model_path: Path,
    test_size: float,
    random_state: int,
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    """전처리+모델 Pipeline을 학습하고 평가한 뒤 joblib으로 저장한다."""
    frame = raw_deduplicated_df.copy()
    # UCI test 파일 형식까지 재사용할 수 있도록 끝의 마침표가 있으면 제거한다.
    frame[TARGET] = frame[TARGET].str.rstrip(".")
    frame = frame[frame[TARGET].isin(["<=50K", POSITIVE_LABEL])].copy()

    X = frame.drop(columns=TARGET)
    y = (frame[TARGET] == POSITIVE_LABEL).astype(int)
    categorical_cols = [col for col in X.columns if col not in NUMERIC_COLS]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,  # 불균형 타깃 비율이 train/test에 유지되도록 한다.
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLS),
            ("categorical", categorical_pipeline, categorical_cols),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=2_000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    matrix = confusion_matrix(y_test, predictions)

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_test": float(y_test.mean()),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["<=50K", ">50K"],
            output_dict=True,
            zero_division=0,
        ),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    evaluation_rows = pd.DataFrame(
        {
            "actual": y_test.map({0: "<=50K", 1: ">50K"}),
            "predicted": pd.Series(predictions, index=y_test.index).map({0: "<=50K", 1: ">50K"}),
            "probability_>50K": probabilities,
        }
    )
    return pipeline, metrics, evaluation_rows


def markdown_table(frame: pd.DataFrame, decimals: int = 3) -> str:
    """보고서 표의 숫자를 읽기 좋은 자릿수로 변환한다."""
    printable = frame.copy()
    numeric_cols = printable.select_dtypes(include=np.number).columns
    printable[numeric_cols] = printable[numeric_cols].round(decimals)
    return printable.to_markdown()


def generate_report(
    report_path: Path,
    raw_df: pd.DataFrame,
    eda_df: pd.DataFrame,
    comparison: dict[str, Any],
    missing_before: pd.Series,
    duplicate_count: int,
    eda: dict[str, Any],
    t_test: dict[str, Any],
    metrics: dict[str, Any],
    static_path: Path,
    interactive_path: Path,
    model_path: Path,
) -> None:
    """분석 중 계산한 값을 삽입해 제출용 Markdown 보고서를 자동 생성한다."""
    comparison_df = pd.DataFrame(
        [(key, value) for key, value in comparison.items()], columns=["항목", "결과"]
    )
    missing_df = pd.DataFrame(
        {
            "처리 전 결측치": missing_before,
            "처리 후 결측치": eda_df.isna().sum(),
        }
    )
    target_counts = eda["income_counts"].rename_axis("income").reset_index(name="count")
    target_counts["ratio"] = target_counts["count"] / target_counts["count"].sum()
    corr_with_income = (
        eda["correlation"]["income_binary"]
        .drop("income_binary")
        .sort_values(key=np.abs, ascending=False)
        .to_frame("Pearson r")
    )
    cm = metrics["confusion_matrix"]
    # 매우 작은 p-value는 부동소수점 한계로 0.0이 될 수 있으며 실제 확률 0을 뜻하지 않는다.
    p_text = (
        "< 1e-300 (수치 정밀도 한계)"
        if t_test["p_value"] == 0.0
        else f"{t_test['p_value']:.3e}"
    )
    if t_test["p_value"] == 0.0:
        test_interpretation = (
            "계산된 p-value가 부동소수점 표현 한계보다 작아 0.0으로 표시되었다. "
            f"이는 p-value가 사실상 매우 작고 {t_test['alpha']:.2f}보다 작다는 뜻이므로 "
            "귀무가설을 기각한다. 즉, 두 소득 집단의 평균 주당 근무시간에는 "
            "통계적으로 유의한 차이가 있다."
        )
    elif t_test["significant"]:
        test_interpretation = (
            f"p-value={p_text} < {t_test['alpha']:.2f}이므로 귀무가설을 기각한다. "
            "즉, 두 소득 집단의 평균 주당 근무시간에는 통계적으로 유의한 차이가 있다."
        )
    else:
        test_interpretation = (
            f"p-value={p_text} >= {t_test['alpha']:.2f}이므로 귀무가설을 기각하지 못한다. "
            "두 소득 집단의 평균 주당 근무시간 차이가 유의하다는 근거가 충분하지 않다."
        )

    report = f"""# Adult Census Income 분석 보고서

생성 시각: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}

## 1. 분석 목적과 데이터

UCI Adult Census Income 데이터로 연 소득이 `>50K`인지 예측한다. 원본은 {raw_df.shape[0]:,}행, {raw_df.shape[1]}열이며, 타깃은 `income`이다.

## 2. Pandas와 Polars 로딩 비교

같은 로컬 원본 파일을 두 라이브러리로 직접 읽고 행·열, 결측치, 중복을 비교했다.

{markdown_table(comparison_df)}

## 3. 데이터 품질과 전처리

- 중복 행 {duplicate_count:,}개를 제거하여 EDA/학습 데이터의 과대표현을 방지했다.
- EDA용 데이터는 수치형을 중앙값, 범주형을 최빈값으로 대치했다.
- ML은 데이터 누수를 방지하기 위해 train/test 분할 후 `Pipeline` 내부에서 수치형 중앙값·범주형 최빈값 대치를 수행했다.
- 원본 코드에서 `skipinitialspace=True`를 사용하면 ` ?`가 `?`로 읽히므로 두 표현 모두 결측치로 지정했다.

{markdown_table(missing_df)}

정제 후 데이터 크기: {eda_df.shape[0]:,}행 × {eda_df.shape[1]}열

### 타깃 분포

{markdown_table(target_counts)}

## 4. 시각화

### Seaborn 정적 차트: 소득 그룹별 나이 분포

![Age distribution]({static_path.as_posix()})

### Plotly 인터랙티브 차트: 소득 그룹별 주당 근무시간

[인터랙티브 HTML 열기]({interactive_path.as_posix()})

## 5. 기술통계와 상관관계

### 수치형 변수 기술통계

{markdown_table(eda['numeric_summary'])}

### 소득 이진 변수와 수치형 변수의 Pearson 상관계수

`income_binary`는 `<=50K=0`, `>50K=1`로 정의했다. 상관은 선형 연관성이지 인과관계를 뜻하지 않는다.

{markdown_table(corr_with_income)}

전체 상관행렬은 `outputs/correlation_matrix.csv`에 저장했다.

## 6. 독립표본 t-test

- 검정 변수: `{t_test['variable']}`
- 귀무가설 H0: `<=50K`와 `>50K` 집단의 평균 주당 근무시간이 같다.
- 대립가설 H1: 두 집단의 평균 주당 근무시간이 다르다.
- 방법: Welch 독립표본 t-test (`scipy.stats.ttest_ind`, `equal_var=False`)
- `<=50K`: n={t_test['group_low_n']:,}, 평균={t_test['group_low_mean']:.3f}
- `>50K`: n={t_test['group_high_n']:,}, 평균={t_test['group_high_mean']:.3f}
- t-statistic={t_test['t_statistic']:.4f}, p-value={p_text}

해석: {test_interpretation} 표본 수가 커서 작은 차이도 유의해질 수 있으므로 평균 차이의 실질적 크기도 함께 확인해야 한다.

## 7. Machine Learning Pipeline

`ColumnTransformer`로 수치형과 범주형 전처리를 나누고, 전체 전처리와 `LogisticRegression`을 하나의 `sklearn.pipeline.Pipeline`으로 묶었다. 타깃 불균형을 고려해 `class_weight='balanced'`를 사용했다.

| 지표 | 값 |
|---|---:|
| Accuracy | {metrics['accuracy']:.4f} |
| Precision (`>50K`) | {metrics['precision']:.4f} |
| Recall (`>50K`) | {metrics['recall']:.4f} |
| F1 (`>50K`) | {metrics['f1']:.4f} |
| ROC-AUC | {metrics['roc_auc']:.4f} |

테스트셋 {metrics['test_rows']:,}개, 양성 비율 {metrics['positive_rate_test']:.2%}. Confusion matrix는 `[[TN, FP], [FN, TP]] = {cm}`이다.

저장 모델: `{model_path.as_posix()}`

## 8. 결론 및 권고

- Accuracy만 보면 다수 클래스 성능에 가려질 수 있어 F1, Recall, ROC-AUC를 함께 해석한다.
- `fnlwgt`, 자본소득처럼 치우친 수치형 변수는 후속 실험에서 로그 변환 또는 강건한 스케일링을 비교할 수 있다.
- Census 특성에는 `sex`, `race` 같은 민감 정보가 포함되므로 실제 의사결정에 배포하기 전 집단별 오류율과 공정성 검토가 필요하다.
- 본 결과는 관측 데이터의 예측·연관 분석이며 인과관계로 해석하지 않는다.

## 9. 5분 발표 구성

1. **0:00–0:40 문제/데이터** — 32K여 개 Census 행으로 `>50K` 여부를 예측한다고 소개한다.
2. **0:40–1:30 데이터 품질** — Pandas/Polars 결과 일치, 결측치와 중복 처리, 누수 방지 원칙을 설명한다.
3. **1:30–2:20 시각화** — 나이 분포 PNG와 근무시간 Plotly 상자그림에서 그룹 차이를 보여준다.
4. **2:20–3:15 통계** — 기술통계, 상관계수, Welch t-test의 p-value와 해석을 제시한다.
5. **3:15–4:30 ML** — 전처리+모델 Pipeline, 데이터 분할, Accuracy/F1/ROC-AUC를 설명한다.
6. **4:30–5:00 결론** — 모델 한계, 불균형, 민감 특성의 공정성 점검을 언급한다.

## 10. 재현 방법

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_analysis.py
```
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    model_path = Path(args.model_path)
    report_path = Path(args.report_path)

    download_data(args.data_url, data_path, args.force_download)
    pandas_raw = load_with_pandas(data_path)
    polars_raw = load_with_polars(data_path)

    comparison = compare_engines(pandas_raw, polars_raw)
    print("\n[Pandas vs Polars]")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))

    eda_df, missing_before, duplicate_count = prepare_eda_data(pandas_raw)
    print("\n[결측치 - 중복 제거 후/대치 전]")
    print(missing_before[missing_before > 0].to_string())
    print(f"중복 제거: {duplicate_count:,}개")

    eda = run_eda(eda_df, output_dir)
    print("\n[기술통계]")
    print(eda["numeric_summary"].round(3).to_string())
    print("\n[상관계수 - income_binary 기준]")
    print(eda["correlation"]["income_binary"].sort_values(ascending=False).round(4).to_string())

    static_path, interactive_path = create_visualizations(eda_df, output_dir)
    t_test = run_t_test(eda_df)
    print("\n[Welch t-test]")
    print(json.dumps(t_test, ensure_ascii=False, indent=2))

    raw_deduplicated = pandas_raw.drop_duplicates().copy()
    _, metrics, evaluation_rows = train_model(
        raw_deduplicated,
        model_path,
        args.test_size,
        args.random_state,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_rows.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (output_dir / "model_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n[모델 평가]")
    for name in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"{name}: {metrics[name]:.4f}")

    generate_report(
        report_path=report_path,
        raw_df=pandas_raw,
        eda_df=eda_df,
        comparison=comparison,
        missing_before=missing_before,
        duplicate_count=duplicate_count,
        eda=eda,
        t_test=t_test,
        metrics=metrics,
        static_path=static_path,
        interactive_path=interactive_path,
        model_path=model_path,
    )
    print(f"\n[완료] 보고서: {report_path}")
    print(f"[완료] 모델: {model_path}")
    print(f"[완료] 결과 폴더: {output_dir}")


if __name__ == "__main__":
    main()
