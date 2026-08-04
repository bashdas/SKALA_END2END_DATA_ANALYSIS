"""Adult Census Income End-to-End 파이프라인 (1차 구현).

python main.py 한 번 실행으로 아래 15단계가 순서대로 수행된다.

    1. 폴더 생성                   9. Plotly HTML 저장
    2. 데이터 다운로드/로드        10. 데이터 분할
    3. Pandas/Polars 비교          11. Pipeline 학습
    4. 데이터 정제                 12. 모델 평가
    5. 정제 데이터 저장            13. 평가 결과 저장
    6. EDA 출력                    14. 모델 저장
    7. 통계분석                    15. 모델 재로딩 및 예측 확인
    8. Seaborn 차트 저장

이번 단계에서는 report.md 자동 생성을 하지 않는다.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any

from src import config
from src.config import section
from src.data_loader import compare_loaders, download_data, load_with_pandas
from src.eda import run_eda
from src.modeling import (
    get_top_coefficients,
    save_metrics,
    save_pipeline,
    split_data,
    train_and_evaluate,
    verify_saved_pipeline,
)
from src.preprocessing import clean_data, save_processed
from src.statistics import run_statistics
from src.visualization import create_plotly_charts, create_seaborn_charts

logger = logging.getLogger(__name__)

# 이번 단계에서 비교해볼 조합
# (특정 지표를 미리 핵심으로 고정하지 않고, 지표를 모두 남겨 나중에 판단한다.)
MODEL_NAMES: list[str] = [
    "logistic_regression",
    "logistic_regression_balanced",
    "random_forest",
]


def run() -> int:
    """전체 파이프라인을 실행한다.

    Returns:
        종료 코드 (0=성공, 1=실패).
    """
    started = time.perf_counter()

    # ---------------------------------------------------------------- 1
    section("1단계. 출력 폴더 생성")
    config.ensure_directories()
    config.setup_logging()
    print(f"  프로젝트 루트 : {config.PROJECT_ROOT}")
    for directory in config.ALL_DIRS:
        print(f"  준비 완료 : {directory.relative_to(config.PROJECT_ROOT)}")

    # ---------------------------------------------------------------- 2
    section("2단계. 데이터 다운로드 또는 로컬 로드")
    raw_path = download_data()
    print(f"  원본 데이터 : {raw_path} ({raw_path.stat().st_size / 1024**2:.2f} MB)")

    # ---------------------------------------------------------------- 3
    section("3단계. Pandas / Polars 로딩 비교")
    loader_comparison = compare_loaders(raw_path)

    # ---------------------------------------------------------------- 4
    section("4단계. 데이터 정제")
    df_raw = load_with_pandas(raw_path)
    df = clean_data(df_raw)

    # ---------------------------------------------------------------- 5
    section("5단계. 정제 데이터 저장")
    processed_path = save_processed(df)
    print(f"  저장 경로 : {processed_path}")

    # ---------------------------------------------------------------- 6
    section("6단계. EDA")
    eda_summary = run_eda(df)

    # ---------------------------------------------------------------- 7
    section("7단계. 통계분석 (기술통계 / 상관분석 / t-test)")
    stats_summary = run_statistics(df)

    # ---------------------------------------------------------------- 8
    section("8단계. Seaborn 정적 차트 저장 (PNG)")
    png_paths = create_seaborn_charts(df)

    # ---------------------------------------------------------------- 9
    section("9단계. Plotly 인터랙티브 차트 저장 (HTML)")
    html_paths = create_plotly_charts(df)

    # --------------------------------------------------------- 10 ~ 12
    section("10~12단계. 데이터 분할 / Pipeline 학습 / 모델 평가")
    print(
        "  Feature Set 구성\n"
        "    - A_full        : education 제외, fnlwgt·race·sex 포함\n"
        "    - B_no_sensitive: 위에서 fnlwgt·race·sex 까지 제외 (기본 모델)\n"
        "  * education 과 education_num 은 같은 정보이므로 education_num 만 사용합니다."
    )

    all_metrics: list[dict[str, Any]] = []
    trained: dict[str, Any] = {}

    for feature_set_name in config.FEATURE_SETS:
        for model_name in MODEL_NAMES:
            pipeline, metrics, (X_test, y_test) = train_and_evaluate(
                df, feature_set_name, model_name
            )
            all_metrics.append(metrics)
            trained[f"{feature_set_name}|{model_name}"] = pipeline

    print("\n  --- 전체 비교 요약 ---")
    header = f"  {'조합':<46}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}{'ROC':>8}{'PR':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for m in all_metrics:
        print(
            f"  {m['label']:<46}{m['accuracy']:>8.4f}{m['precision']:>8.4f}"
            f"{m['recall']:>8.4f}{m['f1']:>8.4f}{m['roc_auc']:>8.4f}{m['pr_auc']:>8.4f}"
        )
    print(
        "\n  해석 참고: class_weight='balanced' 는 Recall 을 올리는 대신 Precision 을"
        " 낮추는 경향이 있습니다.\n"
        "             어떤 쪽이 더 적절한지는 활용 사례가 정해진 뒤 판단합니다"
        " (2차 단계 과제)."
    )

    # ---------------------------------------------------------------- 13
    section("13단계. 평가 지표 저장")
    json_path, csv_path = save_metrics(
        all_metrics,
        extra={
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "data_shape": eda_summary["shape"],
            "loader_comparison": loader_comparison,
            "target_distribution": eda_summary["target_distribution"],
            "ttest_hours_per_week": stats_summary["ttest_hours_per_week"],
            "note": (
                "1차 구현 결과. 핵심 지표와 최종 모델 선정은 2차 단계에서 결정한다."
            ),
        },
    )
    print(f"  JSON : {json_path}")
    print(f"  CSV  : {csv_path}")

    # ---------------------------------------------------------------- 14
    section("14단계. 모델 저장 (joblib)")
    default_key = f"{config.DEFAULT_FEATURE_SET}|{config.DEFAULT_MODEL}"
    final_pipeline = trained[default_key]
    print(f"  저장 대상 : {default_key}")
    print(
        "  (성능 기준 자동 선택은 특정 지표를 미리 고정하는 셈이므로,\n"
        "   1차에서는 기본 조합을 그대로 저장하고 최종 선정은 2차로 미룹니다.)"
    )
    model_path = save_pipeline(final_pipeline)

    # ---------------------------------------------------------------- 15
    section("15단계. 모델 재로딩 및 예측 확인")
    _, X_test_default, _, y_test_default = split_data(df, config.DEFAULT_FEATURE_SET)
    ok = verify_saved_pipeline(model_path, X_test_default, y_test_default)
    if not ok:
        return 1

    coef_table = get_top_coefficients(final_pipeline)
    if coef_table is not None:
        print("\n  [참고] LogisticRegression 계수 상위/하위 10개")
        print("  " + coef_table.to_string().replace("\n", "\n  "))
        print(
            "  주의: 계수는 다른 변수를 통제했을 때의 연관 방향을 뜻할 뿐,"
            " 인과관계가 아닙니다."
        )

    elapsed = time.perf_counter() - started
    section(f"완료 — 총 소요 시간 {elapsed:.1f}초")
    print("  생성된 산출물:")
    print(f"    - 정제 데이터 : {processed_path}")
    for path in png_paths:
        print(f"    - 정적 차트   : {path}")
    for path in html_paths:
        print(f"    - 인터랙티브  : {path}")
    print(f"    - 평가 지표   : {json_path}")
    print(f"    - 저장 모델   : {model_path}")
    print(f"    - 실행 로그   : {config.LOG_PATH}")
    print("\n  다음 단계(2차)에서 할 일: 활용 사례 확정 -> 핵심 지표 선정 ->")
    print("  임계값 조정 및 리팩토링 -> report.md 자동 생성")
    return 0


def main() -> int:
    """예외를 처리하며 파이프라인을 실행하는 진입점."""
    try:
        return run()
    except Exception as exc:
        logging.exception("파이프라인 실행 중 오류 발생: %s", exc)
        print(f"\n[오류] 파이프라인이 중단되었습니다: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
