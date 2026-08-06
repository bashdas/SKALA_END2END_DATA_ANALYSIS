"""
==============================================================================
작성자: 판교 1반 3조
작성 목적: Adult Census Income 분석의 전체 실행 순서와 산출물 생성을 통합 관리한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): Adult Census Income End-to-End 분석 파이프라인 실행 진입점

[처리 흐름]
1. 공통 모듈과 프로젝트 설정을 불러온다.
2. 비교할 Feature Set과 모델 조합을 정의한다.
3. 데이터 수집부터 모델 검증, 리포트 생성까지 전체 파이프라인을 순차 실행한다.
4. 최상위 예외를 처리하고 운영체제 종료 코드를 반환한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-06: 파생변수 실험용 Feature Set과 부스팅 모델을 MODEL_PLAN에 반영함.
- 2026-08-06: 실험을 종료하고 최종 파이프라인(A_full / B_final, 저장 모델 확정)으로 정리함.
- 2026-08-06: 제출본 정리. A_full 계수 참고 출력을 추가하고 과거 단계 문구를 정리함.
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

# -----------------------------------------------------------------------------
# 2. 모델 비교 계획
# -----------------------------------------------------------------------------
# (Feature Set, 모델, 학습 데이터 언더샘플링 여부)
# 파생변수 실험은 종료했고, 최종 비교표에는 역할이 분명한 조합만 남긴다.
# 각 행이 보고서에서 답하는 질문이 서로 겹치지 않도록 구성했다.
MODEL_PLAN: list[tuple[str, str, bool]] = [
    # 민감 변수를 포함했을 때의 집단 간 격차를 설명하기 위한 기준선
    ("A_full", "logistic_regression", False),
    # 최종 구성에서 불균형 보정을 하지 않았을 때의 기준
    ("B_final", "logistic_regression", False),
    # 최종 저장 모델 (config.DEFAULT_FEATURE_SET / DEFAULT_MODEL 과 일치)
    ("B_final", "logistic_regression_balanced", False),
    # Precision 중심 후보
    ("B_final", "random_forest", False),
    # Recall·F2 최고. 미탐을 최소화해야 하는 시나리오의 참고안
    ("B_final", "random_forest", True),
    # 종합 성능 최우수
    ("B_final", "hist_gradient_boosting", False),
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
        "has_capital_gain, has_capital_loss,\n"
        "                 net_capital, marital_group"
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
        "  Feature Set 구성 (실험 종료 후 최종 2종)\n"
        "    - A_full : education 제외, fnlwgt·race·sex 포함, 원본 marital_status 유지\n"
        "               -> 집단 간 격차 설명용 기준선\n"
        "    - B_final: 위에서 fnlwgt·race·sex 제외, marital_status 대신 marital_group\n"
        "               -> 실무 활용용 최종 구성 (최종 저장 모델의 Feature Set)\n"
        "  * marital 표현이 서로 다른 것은 의도된 설계입니다."
        " (격차 설명은 원본 범주, 활용은 축약 범주)\n"
        "  * age_group과 work_hours_group은 EDA용이며 모델에는 중복 투입하지 않습니다.\n"
        "  * net_capital·has_capital_gain·has_capital_loss는 EDA 근거용으로만 남기고"
        " 모델에는 넣지 않습니다."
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
        "             기본 저장 모델은 종합 성능이 가장 좋은 조합으로 두고,\n"
        "             어떤 지표를 우선할지는 활용 목적에 따라 리포트의"
        " 의사결정 표에서 선택합니다."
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
                "최종 파이프라인 결과. 종합 성능(Accuracy·F1·PR-AUC)이 가장 우수한"
                " B_final + HistGradientBoosting 을 범용 기본 모델로 저장했으며,"
                " 목적별 권장 모델은 리포트의 의사결정 표로 제시한다."
            ),
        },
    )
    confusion_path = save_confusion_matrices(all_metrics)
    print(f"  JSON       : {json_path}")
    print(f"  CSV        : {csv_path}")
    print(f"  혼동행렬   : {confusion_path}")

    # -----------------------------------------------------------------------------
    # 3-12. 최종 Pipeline 저장
    # -----------------------------------------------------------------------------
    section("14단계. 모델 저장 (joblib)")
    default_key = f"{config.DEFAULT_FEATURE_SET}|{config.DEFAULT_MODEL}"
    final_pipeline = trained[default_key]
    print(f"  저장 대상 : {default_key}")
    print(
        "  (모델 비교표에서 Accuracy·F1·PR-AUC 가 가장 우수한 조합을 범용 기본"
        " 모델로 저장합니다.\n"
        "   활용 목적에 따라 우선 지표가 달라지므로, 목적별 권장 모델은\n"
        "   리포트의 의사결정 표로 함께 제시합니다.)"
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

    # 저장 모델(HistGradientBoosting)은 계수가 없으므로 변수 방향은 로지스틱 회귀
    # 조합에서 따로 확인한다. 예측은 HGB 로 하고, 설명은 아래 계수를 참고하는 구성이다.
    #   - A_full : race·sex 를 포함해 격차 방향까지 볼 수 있다.
    #   - B_final: 저장 모델과 같은 변수 구성이라 해석을 그대로 대응시킬 수 있다.
    print(
        "\n  [참고] 변수 방향 해석용 로지스틱 계수"
        f" (저장 모델 {config.DEFAULT_MODEL} 은 계수를 제공하지 않습니다)"
    )
    for coef_key, coef_note in [
        ("A_full|logistic_regression", "race·sex 포함, 격차 방향 참고"),
        ("B_final|logistic_regression", "저장 모델과 동일한 변수 구성"),
    ]:
        coef_table = get_top_coefficients(trained[coef_key])
        if coef_table is None:
            continue
        print(f"\n  [{coef_key}] 계수 상위/하위 10개 — {coef_note}")
        print("  " + coef_table.to_string().replace("\n", "\n  "))
        sensitive_coef = coef_table[
            coef_table["feature"].str.contains("race|sex", case=False)
        ]
        if not sensitive_coef.empty:
            print("\n  이 중 race·sex 관련 계수:")
            print("  " + sensitive_coef.to_string(index=False).replace("\n", "\n  "))
    print(
        "\n  주의: 예측은 HistGradientBoosting 으로 하고, 변수 방향 설명은 위 로지스틱"
        " 계수로 참고합니다.\n"
        "        계수는 다른 변수를 통제했을 때의 연관 방향을 뜻할 뿐, 인과관계가"
        " 아닙니다.\n"
        "        상위/하위 10개에 들지 않으면 여기에 표시되지 않을 수 있습니다."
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
    print("\n  최종 저장 모델:")
    print("    Feature Set : B_final")
    print("    Model       : HistGradientBoosting")
    print("    선정 기준   : 종합 성능(Accuracy·F1·PR-AUC) 최우수")
    print("  (목적별 권장 모델은 리포트의 의사결정 표 참고)")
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
