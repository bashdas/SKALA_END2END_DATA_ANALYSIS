"""
==============================================================================
작성자: SKALA 4기 데이터 분석 프로젝트 팀
작성 목적: Adult Census Income 분석의 전체 실행 순서와 산출물 생성을 통합 관리한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): Adult Census Income End-to-End 분석 파이프라인 실행 진입점

[처리 흐름]
1. 공통 모듈과 프로젝트 설정을 불러온다.
2. 비교할 Feature Set과 모델 조합을 정의한다.
3. 데이터 수집부터 모델 검증까지 전체 파이프라인을 순차 실행한다.
4. 최상위 예외를 처리하고 운영체제 종료 코드를 반환한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 공통 모듈 및 프로젝트 설정
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
import sys
import time
from typing import Any

from src import config
from src.config import section
from src.data_loader import compare_loaders, download_data, load_with_pandas
from src.eda import run_eda
from src.features import add_analysis_features
from src.modeling import (
    get_top_coefficients,
    save_confusion_matrices,
    save_metrics,
    save_test_predictions,
    save_pipeline,
    split_data,
    train_and_evaluate,
    verify_saved_pipeline,
)
from src.preprocessing import clean_data, save_processed, undersample_majority
from src.report import generate_report
from src.statistics import run_statistics
from src.visualization import (
    create_plotly_charts,
    create_seaborn_charts,
    plot_undersampling_balance,
)

logger = logging.getLogger(__name__)

# 이번 단계에서 비교해볼 조합
# (특정 지표를 미리 핵심으로 고정하지 않고, 지표를 모두 남겨 나중에 판단한다.)
# -----------------------------------------------------------------------------
# 2. 모델 비교 계획
# -----------------------------------------------------------------------------
# (Feature Set, 모델, 학습 데이터 언더샘플링 여부)
# 불균형 대응 방식 3가지를 같은 Feature Set(B)에서 비교한다.
#   1) 아무 처리 없음  2) class_weight='balanced'  3) 다수 클래스 언더샘플링
MODEL_PLAN: list[tuple[str, str, bool]] = [
    ("A_full", "logistic_regression", False),
    ("B_no_sensitive", "logistic_regression", False),
    ("B_no_sensitive", "logistic_regression_balanced", False),
    ("B_no_sensitive", "logistic_regression", True),
    ("B_no_sensitive", "random_forest", False),
    ("B_no_sensitive", "random_forest", True),
    ("C_engineered", "logistic_regression", False),
]


# -----------------------------------------------------------------------------
# 3. 전체 파이프라인 실행
# -----------------------------------------------------------------------------
def run() -> int:
    """전체 파이프라인을 실행한다.

    Returns:
        종료 코드 (0=성공, 1=실패).
    """
    started = time.perf_counter()

    # -----------------------------------------------------------------------------
    # 3-1. 출력 폴더 생성
    # -----------------------------------------------------------------------------
    section("1단계. 출력 폴더 생성")
    config.ensure_directories()
    config.setup_logging()
    print(f"  프로젝트 루트 : {config.PROJECT_ROOT}")
    for directory in config.ALL_DIRS:
        print(f"  준비 완료 : {directory.relative_to(config.PROJECT_ROOT)}")

    # -----------------------------------------------------------------------------
    # 3-2. 데이터 다운로드 또는 로컬 로드
    # -----------------------------------------------------------------------------
    section("2단계. 데이터 다운로드 또는 로컬 로드")
    raw_path = download_data()
    print(f"  원본 데이터 : {raw_path} ({raw_path.stat().st_size / 1024**2:.2f} MB)")

    # -----------------------------------------------------------------------------
    # 3-3. Pandas와 Polars 로딩 결과 비교
    # -----------------------------------------------------------------------------
    section("3단계. Pandas / Polars 로딩 비교")
    loader_comparison = compare_loaders(raw_path)

    # -----------------------------------------------------------------------------
    # 3-4. 데이터 정제 및 파생변수 생성
    # -----------------------------------------------------------------------------
    section("4단계. 데이터 정제")
    df_raw = load_with_pandas(raw_path)
    df = clean_data(df_raw)
    df = add_analysis_features(df)
    print(
        "  파생변수 추가: age_group, work_hours_group, "
        "has_capital_gain, has_capital_loss"
    )

    # -----------------------------------------------------------------------------
    # 3-5. 정제 데이터 저장
    # -----------------------------------------------------------------------------
    section("5단계. 정제 데이터 저장")
    processed_path = save_processed(df)
    print(f"  저장 경로 : {processed_path}")

    # -----------------------------------------------------------------------------
    # 3-6. 탐색적 데이터 분석
    # -----------------------------------------------------------------------------
    section("6단계. EDA")
    eda_summary = run_eda(df)

    # -----------------------------------------------------------------------------
    # 3-7. 통계분석
    # -----------------------------------------------------------------------------
    section("7단계. 통계분석 (기술통계 / 상관 / t-test / 카이제곱)")
    stats_summary = run_statistics(df)

    # -----------------------------------------------------------------------------
    # 3-8. Seaborn 정적 차트 저장
    # -----------------------------------------------------------------------------
    section("8단계. Seaborn 정적 차트 저장 (PNG)")
    png_paths = create_seaborn_charts(df)

    # -----------------------------------------------------------------------------
    # 3-9. Plotly 인터랙티브 차트 저장
    # -----------------------------------------------------------------------------
    section("9단계. Plotly 인터랙티브 차트 저장 (HTML)")
    html_paths = create_plotly_charts(df)

    # -----------------------------------------------------------------------------
    # 3-10. 데이터 분할, Pipeline 학습 및 모델 평가
    # -----------------------------------------------------------------------------
    section("10~12단계. 데이터 분할 / Pipeline 학습 / 모델 평가")
    print(
        "  Feature Set 구성\n"
        "    - A_full        : education 제외, fnlwgt·race·sex 포함\n"
        "    - B_no_sensitive: 위에서 fnlwgt·race·sex 까지 제외 (기본 모델)\n"
        "    - C_engineered   : B에 자본이득·손실 발생 여부 파생변수 추가\n"
        "  * age_group과 work_hours_group은 EDA용이며 모델에는 중복 투입하지 않습니다."
    )

    all_metrics: list[dict[str, Any]] = []
    trained: dict[str, Any] = {}

    for feature_set_name, model_name, undersample in MODEL_PLAN:
        pipeline, metrics, _ = train_and_evaluate(
            df, feature_set_name, model_name, undersample=undersample
        )
        all_metrics.append(metrics)
        suffix = "|undersample" if undersample else ""
        trained[f"{feature_set_name}|{model_name}{suffix}"] = pipeline

    print("\n  --- 전체 비교 요약 ---")
    header = (
        f"  {'조합':<52}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}"
        f"{'ROC':>8}{'PR':>8}{'n_train':>9}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for m in all_metrics:
        print(
            f"  {m['label']:<52}{m['accuracy']:>8.4f}{m['precision']:>8.4f}"
            f"{m['recall']:>8.4f}{m['f1']:>8.4f}{m['roc_auc']:>8.4f}"
            f"{m['pr_auc']:>8.4f}{m['n_train']:>9,}"
        )
    print(
        "\n  해석 참고: class_weight='balanced' 는 Recall 을 올리는 대신 Precision 을"
        " 낮추는 경향이 있습니다.\n"
        "             어떤 쪽이 더 적절한지는 활용 사례가 정해진 뒤 판단합니다"
        " (2차 단계 과제)."
    )
    print(
        "\n  불균형 대응 비교 시 유의사항:\n"
        "    - 언더샘플링은 학습 데이터에만 적용했고, 테스트셋은 원본 비율"
        " (고소득 24.09%)을 유지합니다.\n"
        "      따라서 모든 행의 지표는 동일한 기준으로 비교할 수 있습니다.\n"
        "    - 언더샘플링 모델은 n_train 열에서 보이듯 학습 데이터를 절반 가까이"
        " 버립니다.\n"
        "      같은 균형 효과를 데이터 손실 없이 얻으려면 class_weight='balanced'"
        " 가 유리합니다.\n"
        "    - ROC-AUC / PR-AUC 는 임계값과 무관한 순위 지표이므로, 불균형 처리로"
        " 크게 개선되지 않는다면\n"
        "      실제로 필요한 것은 재표본추출이 아니라 임계값 조정일 가능성이"
        " 높습니다.\n"
        "    - 언더샘플링 모델의 predict_proba 는 사전확률이 바뀌어 보정이 깨진"
        " 상태이므로,\n"
        "      확률값 자체를 그대로 의사결정에 사용하면 안 됩니다."
    )

    # 언더샘플링이 실제로 적용되었는지 눈으로 확인할 수 있도록 전후 분포를 남긴다.
    # (01_income_distribution.png 는 전체 데이터의 원본 분포이므로 균형을 이루지 않는다.)
    X_train_before, _, y_train_before, y_test_balance = split_data(
        df, config.DEFAULT_FEATURE_SET
    )
    _, y_train_after = undersample_majority(
        X_train_before, y_train_before, verbose=False
    )
    balance_path = plot_undersampling_balance(
        y_train_before, y_train_after, y_test_balance
    )
    print(f"\n  언더샘플링 전후 분포 차트 : {balance_path}")

    # -----------------------------------------------------------------------------
    # 3-11. 평가 지표 및 상세 결과 저장
    # -----------------------------------------------------------------------------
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
            "chi_square_education_income": stats_summary[
                "chi_square_education_income"
            ],
            "note": (
                "1차 구현 결과. 핵심 지표와 최종 모델 선정은 2차 단계에서 결정한다."
            ),
        },
    )
    confusion_path = save_confusion_matrices(all_metrics)
    print(f"  JSON       : {json_path}")
    print(f"  CSV        : {csv_path}")
    print(f"  혼동행렬   : {confusion_path}")

    # -----------------------------------------------------------------------------
    # 3-12. 대표 Pipeline 저장
    # -----------------------------------------------------------------------------
    section("14단계. 모델 저장 (joblib)")
    default_key = f"{config.DEFAULT_FEATURE_SET}|{config.DEFAULT_MODEL}"
    final_pipeline = trained[default_key]
    print(f"  저장 대상 : {default_key}")
    print(
        "  (성능 기준 자동 선택은 특정 지표를 미리 고정하는 셈이므로,\n"
        "   1차에서는 기본 조합을 그대로 저장하고 최종 선정은 2차로 미룹니다.)"
    )
    model_path = save_pipeline(final_pipeline)

    # -----------------------------------------------------------------------------
    # 3-13. 저장 Pipeline 재로딩 및 예측 검증
    # -----------------------------------------------------------------------------
    section("15단계. 모델 재로딩 및 예측 확인")
    _, X_test_default, _, y_test_default = split_data(df, config.DEFAULT_FEATURE_SET)
    prediction_path = save_test_predictions(
        final_pipeline, X_test_default, y_test_default
    )
    print(f"  테스트 예측 저장 : {prediction_path}")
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

    # -----------------------------------------------------------------------------
    # 3-14. 분석 리포트 자동 생성
    # -----------------------------------------------------------------------------
    section("16단계. report.md 자동 생성")
    report_path = generate_report(
        eda_summary,
        stats_summary,
        all_metrics,
        loader_comparison,
        png_paths + [balance_path],
        html_paths,
    )
    print(f"  리포트 저장 : {report_path}")

    elapsed = time.perf_counter() - started
    section(f"완료 — 총 소요 시간 {elapsed:.1f}초")
    print("  생성된 산출물:")
    print(f"    - 정제 데이터 : {processed_path}")
    for path in png_paths:
        print(f"    - 정적 차트   : {path}")
    for path in html_paths:
        print(f"    - 인터랙티브  : {path}")
    print(f"    - 균형 차트   : {balance_path}")
    print(f"    - 평가 지표   : {json_path}")
    print(f"    - 혼동행렬   : {confusion_path}")
    print(f"    - 테스트 예측 : {prediction_path}")
    print(f"    - 저장 모델   : {model_path}")
    print(f"    - 실행 로그   : {config.LOG_PATH}")
    print(f"    - 분석 리포트 : {report_path}")
    print("\n  다음 단계(2차)에서 할 일: 활용 사례 확정 -> 핵심 지표 선정 ->")
    print("  임계값 조정 및 리팩토링 -> report.md 자동 생성")
    return 0


# -----------------------------------------------------------------------------
# 4. 예외 처리 및 프로그램 종료
# -----------------------------------------------------------------------------
def main() -> int:
    """최상위 예외를 처리하며 전체 파이프라인을 실행한다.

    Returns:
        0 - 전체 파이프라인이 정상 종료된 경우.
        1 - 실행 중 예외가 발생하거나 저장 모델 검증에 실패한 경우.
    """
    try:
        return run()
    except Exception as exc:
        logging.exception("파이프라인 실행 중 오류 발생: %s", exc)
        print(f"\n[오류] 파이프라인이 중단되었습니다: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
