"""데이터 준비부터 분석, 모델링, 보고서 생성까지 순차 실행한다."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis import (
    build_data_quality_table,
    compute_correlation_matrix,
    compute_descriptive_statistics,
    run_income_t_test,
    save_analysis_tables,
)
from src.config import (
    CONFUSION_MATRIX_PATH,
    CORRELATION_PATH,
    DATA_QUALITY_PATH,
    DATA_URL,
    DESCRIPTIVE_STATS_PATH,
    INTERACTIVE_CHART_PATH,
    MODEL_METRICS_PATH,
    MODEL_PATH,
    PIPELINE_LOG_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REPORT_PATH,
    SIGNIFICANCE_LEVEL,
    STATIC_CHART_PATH,
    TEMPLATE_DIR,
    VISUAL_SAMPLE_SIZE,
    ensure_project_directories,
)
from src.data import (
    clean_pandas,
    clean_polars,
    compare_engine_results,
    ensure_dataset,
    load_with_pandas,
    load_with_polars,
    save_processed_data,
)
from src.logging_utils import configure_logging
from src.modeling import train_evaluate_save_model
from src.reporting import render_report
from src.visualization import (
    create_interactive_chart,
    create_static_dashboard,
)


def parse_arguments() -> argparse.Namespace:
    """명령행 옵션을 읽습니다."""
    parser = argparse.ArgumentParser(description="Adult Census Income End-to-End 분석")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=RAW_DATA_PATH,
        help="Adult 원본 데이터 경로",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="원본 파일이 없어도 자동 다운로드하지 않음",
    )
    return parser.parse_args()


def dataframe_to_markdown(
    frame: pd.DataFrame,
    *,
    max_rows: int = 20,
) -> str:
    """리포트에 넣기 위해 DataFrame 일부를 Markdown 표로 변환합니다."""
    return frame.head(max_rows).to_markdown()


def build_report_context(
    *,
    raw_rows: int,
    cleaned_rows: int,
    pandas_seconds: float,
    polars_seconds: float,
    pandas_quality: dict[str, int],
    polars_quality: dict[str, int],
    data_quality: pd.DataFrame,
    descriptive: pd.DataFrame,
    correlation: pd.DataFrame,
    t_test: Any,
    metrics: dict[str, Any],
    occupation_summary: pd.DataFrame,
) -> dict[str, Any]:
    """Jinja2 리포트 생성에 필요한 값을 하나의 딕셔너리로 정리합니다."""
    high_income_rate = (
        metrics.get("positive_rate") if "positive_rate" in metrics else None
    )

    top_occupation = (
        occupation_summary.iloc[0]["occupation"]
        if not occupation_summary.empty
        else "확인 불가"
    )
    top_occupation_rate = (
        float(occupation_summary.iloc[0]["high_income_rate"])
        if not occupation_summary.empty
        else 0.0
    )

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": "UCI Adult Census Income",
        "raw_rows": raw_rows,
        "cleaned_rows": cleaned_rows,
        "pandas_seconds": pandas_seconds,
        "polars_seconds": polars_seconds,
        "pandas_quality": pandas_quality,
        "polars_quality": polars_quality,
        "data_quality_table": dataframe_to_markdown(
            data_quality,
            max_rows=30,
        ),
        "descriptive_table": dataframe_to_markdown(
            descriptive,
            max_rows=30,
        ),
        "correlation_table": dataframe_to_markdown(
            correlation,
            max_rows=30,
        ),
        "ttest": t_test.to_dict(),
        "metrics": metrics,
        "top_occupation": top_occupation,
        "top_occupation_rate": top_occupation_rate,
        "high_income_rate": high_income_rate,
        "static_chart": "outputs/adult_eda_dashboard.png",
        "interactive_chart": ("outputs/income_rate_by_occupation.html"),
        "model_file": "models/adult_income_pipeline.joblib",
    }


def run_pipeline(
    *,
    data_path: Path,
    allow_download: bool,
) -> None:
    """데이터 준비부터 report.md 생성까지 전체 파이프라인을 실행합니다."""
    ensure_project_directories()
    logger = configure_logging(PIPELINE_LOG_PATH)

    logger.info("End-to-End 분석 파이프라인을 시작합니다.")

    resolved_data_path = ensure_dataset(
        data_path,
        DATA_URL,
        allow_download=allow_download,
    )
    logger.info("원본 데이터 준비 완료: %s", resolved_data_path)

    pandas_raw, pandas_seconds = load_with_pandas(resolved_data_path)
    polars_raw, polars_seconds = load_with_polars(resolved_data_path)

    logger.info(
        "로딩 시간 — Pandas %.4f초 / Polars %.4f초",
        pandas_seconds,
        polars_seconds,
    )

    pandas_clean, pandas_quality = clean_pandas(pandas_raw)
    polars_clean, polars_quality = clean_polars(polars_raw)
    compare_engine_results(pandas_clean, polars_clean)

    processed_path = save_processed_data(
        pandas_clean,
        PROCESSED_DATA_PATH,
    )
    logger.info(
        "정제 완료: %s행 → %s행",
        f"{len(pandas_raw):,}",
        f"{len(pandas_clean):,}",
    )
    logger.info("정제 데이터 저장: %s", processed_path)

    print("\n[기본 EDA]")
    print(f"원본 크기       : {pandas_raw.shape}")
    print(f"정제 후 크기    : {pandas_clean.shape}")
    print(f"중복 제거 행 수 : {pandas_quality['duplicates_removed']:,}")
    print("\n[소득 클래스 분포]")
    print(pandas_clean["income"].value_counts(dropna=False))

    data_quality = build_data_quality_table(pandas_clean)
    descriptive = compute_descriptive_statistics(pandas_clean)
    correlation = compute_correlation_matrix(pandas_clean)

    save_analysis_tables(
        data_quality,
        descriptive,
        correlation,
        data_quality_path=DATA_QUALITY_PATH,
        descriptive_path=DESCRIPTIVE_STATS_PATH,
        correlation_path=CORRELATION_PATH,
    )

    t_test = run_income_t_test(
        pandas_clean,
        variable="hours-per-week",
        significance_level=SIGNIFICANCE_LEVEL,
    )
    logger.info(
        "t-test 완료: t=%.4f, p=%.6g",
        t_test.statistic,
        t_test.p_value,
    )

    create_static_dashboard(
        pandas_clean,
        correlation,
        STATIC_CHART_PATH,
        sample_size=VISUAL_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )
    _, occupation_summary = create_interactive_chart(
        pandas_clean,
        INTERACTIVE_CHART_PATH,
    )
    logger.info("정적·인터랙티브 차트 저장 완료")

    metrics = train_evaluate_save_model(
        pandas_clean,
        model_path=MODEL_PATH,
        metrics_path=MODEL_METRICS_PATH,
        confusion_matrix_path=CONFUSION_MATRIX_PATH,
    )
    metrics["positive_rate"] = float((pandas_clean["income"] == ">50K").mean())
    logger.info(
        "모델 평가 완료: accuracy=%.4f, f1=%.4f, roc_auc=%.4f",
        metrics["accuracy"],
        metrics["f1_score"],
        metrics["roc_auc"],
    )

    report_context = build_report_context(
        raw_rows=len(pandas_raw),
        cleaned_rows=len(pandas_clean),
        pandas_seconds=pandas_seconds,
        polars_seconds=polars_seconds,
        pandas_quality=pandas_quality,
        polars_quality=polars_quality,
        data_quality=data_quality,
        descriptive=descriptive,
        correlation=correlation,
        t_test=t_test,
        metrics=metrics,
        occupation_summary=occupation_summary,
    )
    render_report(
        template_dir=TEMPLATE_DIR,
        output_path=REPORT_PATH,
        context=report_context,
    )

    print("\n[통계 검정]")
    print(f"저소득 평균 근무시간 : {t_test.mean_a:.2f}")
    print(f"고소득 평균 근무시간 : {t_test.mean_b:.2f}")
    print(f"t 통계량             : {t_test.statistic:.4f}")
    print(f"p-value              : {t_test.p_value:.6g}")
    print(f"해석                 : {t_test.interpretation}")

    print("\n[모델 평가]")
    for name in (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ):
        print(f"{name:<10}: {metrics[name]:.4f}")

    print("\n[생성 결과]")
    for path in (
        PROCESSED_DATA_PATH,
        STATIC_CHART_PATH,
        INTERACTIVE_CHART_PATH,
        MODEL_PATH,
        REPORT_PATH,
        PIPELINE_LOG_PATH,
    ):
        print(f"- {path}")

    logger.info("End-to-End 분석 파이프라인이 완료되었습니다.")


def main() -> int:
    """명령행 인자를 받아 전체 파이프라인을 안전하게 실행합니다."""
    arguments = parse_arguments()

    try:
        run_pipeline(
            data_path=arguments.data_path,
            allow_download=not arguments.no_download,
        )
    except (
        FileNotFoundError,
        RuntimeError,
        ValueError,
        OSError,
    ) as error:
        logger = configure_logging(PIPELINE_LOG_PATH)
        logger.error("파이프라인 실행 실패: %s", error)
        print(f"[실행 오류] {error}")
        return 1
    except Exception as error:
        logger = configure_logging(PIPELINE_LOG_PATH)
        logger.exception("예상하지 못한 오류가 발생했습니다.")
        print(f"[예상하지 못한 오류] {type(error).__name__}: {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
