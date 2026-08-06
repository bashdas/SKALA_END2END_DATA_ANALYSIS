"""
==============================================================================
작성자: 판교 1반 3조
작성 목적: 이미 계산된 분석 결과와 산출물을 모아 report.md 문서를 자동 생성한다.
작성일: 2026-08-06
과제명(또는 파일명·역할): 분석 결과 마크다운 리포트 자동 생성 모듈

[처리 흐름]
1. 리포트 생성에 필요한 의존성과 저장 경로를 정의한다.
2. 마크다운 표와 수치 표기를 위한 보조 함수를 제공한다.
3. 개요와 데이터 준비 단계를 서술한다.
4. EDA 결과와 생성된 차트를 정리한다.
5. 통계분석 결과를 유의성에 따라 해석 문장과 함께 정리한다.
6. 모델 비교표와 최종 저장 모델을 정리한다.
7. 생성 산출물 목록을 정리한다.
8. 전체 섹션을 조립해 report.md로 저장한다.

[설계 원칙]
- 이 모듈은 데이터를 다시 처리하거나 모델을 다시 학습하지 않는다.
  main.py가 이미 들고 있는 결과 dict와 저장된 산출물 경로만 읽어 문자열로 조립한다.
- 모델 조합 개수를 하드코딩하지 않고 all_metrics를 그대로 순회하므로,
  조합이 추가되거나 제거되어도 표가 자동으로 반영된다.

[변경 내역]
- 2026-08-06: 최초 작성. report.md 자동 생성 기능을 추가함.
- 2026-08-06: marital_group 그룹 요약표와 카이제곱 검정 결과를 섹션에 반영함.
- 2026-08-06: 최종 저장 모델 선정 근거와 반복 측정 표기로 문구를 정리함.
- 2026-08-06: 성별·인종 소득 격차 검증 결과(EDA 표, 카이제곱 검정)를 섹션에 반영함.
- 2026-08-06: 제출본 정리. 저장 모델 표현을 '최종'으로 통일함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 리포트 의존성 및 저장 경로
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.config import (
    CONFUSION_MATRICES_CSV_PATH,
    DEFAULT_FEATURE_SET,
    DEFAULT_MODEL,
    METRICS_CSV_PATH,
    METRICS_JSON_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    RANDOM_STATE,
    TEST_PREDICTIONS_CSV_PATH,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)

# config.py에 리포트 전용 상수가 없으므로 OUTPUT_DIR 기준으로 이 모듈에서 구성한다.
REPORT_PATH: Path = OUTPUT_DIR / "report.md"

# report.md는 output/ 안에 저장되므로 이미지와 HTML은 output/ 를 뺀 상대경로로 참조한다.
IMAGE_REL_DIR: str = "images"
INTERACTIVE_REL_DIR: str = "interactive"

# 차트 파일명에 대응하는 한글 제목이다. 목록에 없는 파일은 파일명을 그대로 제목으로 쓴다.
CHART_TITLES: dict[str, str] = {
    "01_income_distribution.png": "소득 클래스 분포 (전체 데이터, 원본 비율)",
    "02_age_by_income.png": "소득 클래스별 연령 분포",
    "03_high_income_ratio_by_education.png": "학력별 고소득(>50K) 비율",
    "04_high_income_ratio_by_occupation.png": "직업군별 고소득(>50K) 비율",
    "05_correlation_heatmap.png": "수치형 변수 상관 히트맵",
    "06_high_income_ratio_by_work_hours_group.png": "근로시간 구간별 고소득 비율",
    "07_capital_activity_by_income.png": "소득 집단별 자본활동 발생률",
    "08_undersampling_class_balance.png": "언더샘플링 전후 클래스 균형",
}

# 모델링 맥락의 차트는 EDA 절이 아니라 모델 절에 배치한다.
MODEL_SECTION_CHART_KEYWORDS: tuple[str, ...] = ("undersampling",)


# -----------------------------------------------------------------------------
# 2. 마크다운 표기 보조 함수
# -----------------------------------------------------------------------------
def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """헤더와 행 목록을 마크다운 표 문자열로 변환한다.

    셀 안의 '|' 문자는 표 구조를 깨뜨리므로 이스케이프한다.

    Args:
        headers: 표의 열 제목 목록.
        rows: 각 행을 나타내는 값 목록의 반복 가능 객체.

    Returns:
        헤더 행, 구분 행, 데이터 행을 합친 마크다운 표 문자열이다.
    """
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|")

    lines = [
        "| " + " | ".join(cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def _format_p_value(p_value: float) -> str:
    """p-value를 문서에 넣기 좋은 형태로 표기한다.

    부동소수 하한에서 0.0으로 출력되면 '차이가 없다'는 오해를 부르므로
    statistics 모듈의 콘솔 출력과 동일한 표기를 사용한다.

    Returns:
        p-value가 0이면 '< 1e-300', 그 외에는 유효숫자 4자리 표기이다.
    """
    return "< 1e-300" if p_value == 0 else f"{p_value:.4g}"


def _describe_cohens_d(cohens_d: float) -> str:
    """Cohen's d 절댓값을 관례적인 효과 크기 구간으로 설명한다.

    Returns:
        '매우 작음' / '작음' / '중간' / '큼' 중 하나이다.
    """
    magnitude = abs(cohens_d)
    if magnitude < 0.2:
        return "매우 작음"
    if magnitude < 0.5:
        return "작음"
    if magnitude < 0.8:
        return "중간"
    return "큼"


def _describe_cramers_v(cramers_v: float) -> str:
    """Cramér's V를 관례적인 연관 강도 구간으로 설명한다.

    Returns:
        '매우 약함' / '약함' / '중간' / '강함' 중 하나이다.
    """
    if cramers_v < 0.1:
        return "매우 약함"
    if cramers_v < 0.3:
        return "약함"
    if cramers_v < 0.5:
        return "중간"
    return "강함"


def _group_ratio_rows(
    records: Sequence[Mapping[str, Any]], group_key: str
) -> list[tuple[str, str, str, str]]:
    """그룹별 고소득 비율 레코드를 표 행으로 바꾼다.

    summarize_group_ratio 가 만든 레코드는 그룹 컬럼 이름만 다르고 나머지 키가 같으므로,
    그룹 컬럼 이름만 받아 동일한 형식으로 변환한다.

    Returns:
        (그룹값, 표본 수, 고소득 인원, 고소득 비율) 문자열 튜플 목록이다.
    """
    return [
        (
            str(record[group_key]),
            f"{record['sample_count']:,}",
            f"{record['high_income_count']:,}",
            f"{record['high_income_rate_percent']:.2f}%",
        )
        for record in records
    ]


def _chi_square_rows(chi: Mapping[str, Any]) -> list[tuple[str, str]]:
    """카이제곱 검정 결과를 항목·값 표 행으로 바꾼다.

    Returns:
        통계량, 자유도, p-value, Cramér's V, 최소 기대빈도, 표본 수 행 목록이다.
    """
    return [
        ("카이제곱 통계량", f"{chi['chi2_statistic']}"),
        ("자유도", f"{chi['degrees_of_freedom']}"),
        ("p-value", _format_p_value(float(chi["p_value"]))),
        (
            "Cramér's V",
            f"{chi['cramers_v']} ({_describe_cramers_v(float(chi['cramers_v']))})",
        ),
        ("최소 기대빈도", f"{chi['min_expected_count']}"),
        ("표본 수", f"{chi['n']:,}"),
    ]


def _find_metrics(
    all_metrics: Sequence[Mapping[str, Any]],
    model_name: str,
    undersample: bool = False,
) -> Mapping[str, Any] | None:
    """모델 이름과 언더샘플링 여부로 지표 딕셔너리를 찾는다.

    라벨 문자열을 파싱하지 않고 metrics 안의 키로 찾으므로, 라벨 표기가 바뀌어도
    영향을 받지 않는다.

    Returns:
        조건에 맞는 첫 지표 딕셔너리. 없으면 None.
    """
    for metrics in all_metrics:
        if metrics.get("model") == model_name and bool(
            metrics.get("undersample", False)
        ) == undersample:
            return metrics
    return None


def _chart_title(filename: str) -> str:
    """차트 파일명에 대응하는 한글 제목을 찾는다.

    Returns:
        등록된 제목이 있으면 그 제목, 없으면 확장자를 제거한 파일명이다.
    """
    return CHART_TITLES.get(filename, Path(filename).stem)


def _embed_images(paths: Iterable[Path | str]) -> str:
    """PNG 경로 목록을 report.md 기준 상대경로 이미지 임베드로 변환한다.

    png_paths는 절대경로로 전달될 수 있으므로 파일명만 추출해 'images/파일명.png'
    형태로 바꾼다. report.md와 images/ 폴더가 모두 output/ 안에 있으므로
    경로 앞에 output/을 붙이지 않는다.

    Returns:
        이미지 임베드 구문을 줄바꿈으로 이어붙인 문자열이다. 경로가 없으면 안내 문장이다.
    """
    blocks = []
    for path in paths:
        filename = Path(path).name
        title = _chart_title(filename)
        blocks.append(f"**{title}**\n\n![{title}]({IMAGE_REL_DIR}/{filename})")
    if not blocks:
        return "_생성된 정적 차트가 없습니다._"
    return "\n\n".join(blocks)


def _split_charts(
    png_paths: Iterable[Path | str],
) -> tuple[list[Path | str], list[Path | str]]:
    """정적 차트를 EDA용과 모델링용으로 나눈다.

    Returns:
        (EDA 절에 넣을 경로 목록, 모델 절에 넣을 경로 목록)이다.
    """
    eda_charts: list[Path | str] = []
    model_charts: list[Path | str] = []
    for path in png_paths:
        name = Path(path).name.lower()
        if any(keyword in name for keyword in MODEL_SECTION_CHART_KEYWORDS):
            model_charts.append(path)
        else:
            eda_charts.append(path)
    return eda_charts, model_charts


# -----------------------------------------------------------------------------
# 3. 개요 및 데이터 준비 섹션
# -----------------------------------------------------------------------------
def build_overview_section(eda_summary: Mapping[str, Any]) -> str:
    """데이터 규모와 타깃 분포를 요약한 개요 섹션을 만든다.

    Returns:
        '## 1. 개요' 마크다운 섹션 문자열이다.
    """
    n_rows, n_cols = tuple(eda_summary["shape"])
    target = eda_summary["target_distribution"]
    counts = target["count"]
    ratios = target["ratio_percent"]

    rows = [
        (label, f"{counts[label]:,}", f"{ratios[label]:.2f}%") for label in counts
    ]
    high_income_ratio = float(ratios["1 (>50K)"])

    return (
        "## 1. 개요\n\n"
        "UCI Adult Census Income 데이터로 연 소득이 50K를 넘는지 예측하는 "
        "이진 분류 문제를 분석했다.\n\n"
        f"- 정제 후 데이터 규모: **{n_rows:,}행 × {n_cols}열**\n"
        f"- 고소득(>50K) 비율: **{high_income_ratio:.2f}%**\n"
        f"- 학습/테스트 분할: test_size={TEST_SIZE}, random_state={RANDOM_STATE} "
        "(stratify 적용)\n\n"
        "### 타깃 클래스 분포\n\n"
        + _md_table(["소득 구간", "표본 수", "비율"], rows)
        + "\n\n"
        f"타깃이 약 {100 - high_income_ratio:.1f} : {high_income_ratio:.1f} 로 "
        "불균형하므로, Accuracy만으로 성능을 판단하지 않고 "
        "Precision·Recall·F1·PR-AUC를 함께 확인한다."
    )


def build_data_preparation_section(
    eda_summary: Mapping[str, Any], loader_comparison: Mapping[str, Any]
) -> str:
    """로딩 비교와 결측·중복 처리 내용을 정리한 데이터 준비 섹션을 만든다.

    Returns:
        '## 2. 데이터 준비' 마크다운 섹션 문자열이다.
    """
    n_rows, n_cols = tuple(eda_summary["shape"])

    loader_rows = [
        (
            "Pandas",
            f"{loader_comparison['pandas_seconds']:.4f}초",
            f"{tuple(loader_comparison['pandas_shape'])}",
        ),
        (
            "Polars",
            f"{loader_comparison['polars_seconds']:.4f}초",
            f"{tuple(loader_comparison['polars_shape'])}",
        ),
    ]
    shape_match = "일치" if loader_comparison["shape_match"] else "불일치"
    # speedup_polars_vs_pandas 는 (Pandas 시간 / Polars 시간)이므로
    # 1보다 작으면 이번 실행에서 Polars가 오히려 느렸다는 뜻이다.
    speedup = float(loader_comparison["speedup_polars_vs_pandas"])
    speedup_note = (
        f"Polars가 Pandas보다 **{speedup}배 빠름**"
        if speedup > 1
        else f"이번 실행에서는 Polars가 오히려 느림 (배수 {speedup})"
    )

    quality = eda_summary["data_quality"]
    missing_counts = quality["missing_count"]
    missing_rates = quality["missing_rate_percent"]
    missing_rows = [
        (column, f"{count:,}", f"{missing_rates[column]:.2f}%")
        for column, count in missing_counts.items()
        if count > 0
    ]

    if missing_rows:
        missing_block = (
            _md_table(["컬럼", "결측 수", "결측률"], missing_rows)
            + "\n\n결측은 행을 삭제하지 않고 Pipeline 안의 `SimpleImputer`로 처리한다. "
            "대치 기준을 학습 데이터에서만 학습하므로 테스트 정보가 새어 들어가지 않는다."
        )
    else:
        missing_block = "결측치가 있는 컬럼이 없다."

    return (
        "## 2. 데이터 준비\n\n"
        "### Pandas / Polars 로딩 비교\n\n"
        + _md_table(["라이브러리", "로딩 시간 (반복 측정 중앙값)", "shape"], loader_rows)
        + "\n\n"
        f"- 행·열 수 {shape_match} (`shape_match={loader_comparison['shape_match']}`)\n"
        f"- 속도 배수(Pandas 시간 ÷ Polars 시간): {speedup} — {speedup_note}\n"
        "- 약 4MB 규모에서는 두 라이브러리의 체감 차이가 크지 않다.\n\n"
        "### 정제 결과\n\n"
        "원본 표기를 정리하고 결측 토큰과 중복을 처리했다.\n\n"
        "1. 컬럼명을 snake_case로 통일\n"
        "2. 문자열 양쪽 공백 제거\n"
        "3. `?` 토큰을 결측치(NaN)로 변환\n"
        "4. 중복 행 제거\n"
        "5. `income`을 0/1 이진값으로 인코딩\n\n"
        f"정제 후 데이터는 **{n_rows:,}행 × {n_cols}열**이다.\n\n"
        "### 결측치 현황\n\n" + missing_block
    )


# -----------------------------------------------------------------------------
# 4. EDA 섹션
# -----------------------------------------------------------------------------
def build_eda_section(
    eda_summary: Mapping[str, Any],
    png_paths: Iterable[Path | str],
    html_paths: Iterable[Path | str],
) -> str:
    """그룹별 요약표와 생성된 차트를 담은 EDA 섹션을 만든다.

    Returns:
        '## 3. EDA 요약' 마크다운 섹션 문자열이다.
    """
    work_hours = eda_summary["work_hours_group_summary"]
    work_hours_rows = [
        (
            record["work_hours_group"],
            f"{record['sample_count']:,}",
            f"{record['high_income_count']:,}",
            f"{record['high_income_rate_percent']:.2f}%",
        )
        for record in work_hours
    ]

    capital = eda_summary["capital_activity_summary"]
    capital_rows = [
        (
            record["income"],
            f"{record['sample_count']:,}",
            f"{record['capital_gain_positive_rate_percent']:.2f}%",
            f"{record['capital_loss_positive_rate_percent']:.2f}%",
        )
        for record in capital
    ]

    # marital_group 요약은 나중에 추가된 항목이므로, 없는 결과 dict가 들어와도 깨지지 않게 한다.
    marital = eda_summary.get("marital_group_summary", [])
    marital_rows = [
        (
            record["marital_group"],
            f"{record['sample_count']:,}",
            f"{record['high_income_count']:,}",
            f"{record['high_income_rate_percent']:.2f}%",
        )
        for record in marital
    ]
    marital_block = (
        "### 혼인상태 그룹별 고소득 비율\n\n"
        + _md_table(
            ["혼인상태 그룹", "표본 수", "고소득 인원", "고소득 비율"],
            marital_rows,
        )
        + "\n\n"
        "원본 marital_status 7개 범주를 결혼·이혼사별·미혼 3개로 축약한 결과다. "
        "축약 후에도 그룹 간 고소득 비율 차이가 뚜렷하면, 모델에서 원본 대신 "
        "marital_group 을 써도 정보 손실이 크지 않다고 볼 근거가 된다.\n\n"
        if marital_rows
        else ""
    )

    # 민감 변수 격차 요약도 나중에 추가된 항목이므로 같은 방식으로 방어한다.
    sex_rows = _group_ratio_rows(eda_summary.get("sex_income_summary", []), "sex")
    race_rows = _group_ratio_rows(eda_summary.get("race_income_summary", []), "race")
    if sex_rows or race_rows:
        sensitive_block = (
            "### 성별·인종별 고소득 비율\n\n"
            "민감 변수를 모델에서 어떻게 다룰지 정하기 전에, 소득 격차가 성별·인종과 "
            "실제로 연관되는지를 데이터로 먼저 확인한다.\n\n"
        )
        if sex_rows:
            sensitive_block += (
                _md_table(["성별", "표본 수", "고소득 인원", "고소득 비율"], sex_rows)
                + "\n\n"
            )
        if race_rows:
            sensitive_block += (
                _md_table(["인종", "표본 수", "고소득 인원", "고소득 비율"], race_rows)
                + "\n\n"
            )
        sensitive_block += (
            "집단 간 비율 차이는 연관을 보여줄 뿐 원인을 설명하지 않는다. "
            "표본 수가 적은 집단은 비율이 크게 흔들릴 수 있으므로 표본 수와 함께 읽는다.\n\n"
        )
    else:
        sensitive_block = ""

    html_lines = []
    for path in html_paths:
        filename = Path(path).name
        html_lines.append(
            f"- [{Path(filename).stem}]({INTERACTIVE_REL_DIR}/{filename}) "
            "— 브라우저에서 열면 인터랙티브 확인 가능"
        )
    html_block = (
        "\n".join(html_lines)
        if html_lines
        else "_생성된 인터랙티브 차트가 없습니다._"
    )

    return (
        "## 3. EDA 요약\n\n"
        "### 근로시간 구간별 고소득 비율\n\n"
        + _md_table(
            ["근로시간 구간", "표본 수", "고소득 인원", "고소득 비율"],
            work_hours_rows,
        )
        + "\n\n"
        "### 소득 집단별 자본활동 발생률\n\n"
        + _md_table(
            ["소득 구간", "표본 수", "자본이득 발생률", "자본손실 발생률"],
            capital_rows,
        )
        + "\n\n"
        "자본이득·자본손실 금액은 0이 대부분이고 일부 값만 매우 큰 치우친 분포이므로, "
        "금액 평균 대신 0 초과 여부의 비율로 비교했다.\n\n"
        + marital_block
        + sensitive_block
        + "### 정적 차트 (Seaborn)\n\n" + _embed_images(png_paths) + "\n\n"
        "### 인터랙티브 차트 (Plotly)\n\n" + html_block
    )


# -----------------------------------------------------------------------------
# 5. 통계분석 섹션
# -----------------------------------------------------------------------------
def build_statistics_section(stats_summary: Mapping[str, Any]) -> str:
    """기술통계 요약과 두 가설검정 결과를 해석과 함께 정리한다.

    해석 문장은 각 검정 결과의 significant 값에 따라 분기해서 생성한다.

    Returns:
        '## 4. 통계 분석' 마크다운 섹션 문자열이다.
    """
    descriptive = stats_summary["descriptive"]
    means = descriptive["mean"]
    stds = descriptive["std"]
    medians = descriptive["median"]
    mins = descriptive["min"]
    maxes = descriptive["max"]
    descriptive_rows = [
        (
            column,
            f"{means[column]:,.2f}",
            f"{stds[column]:,.2f}",
            f"{mins[column]:,.2f}",
            f"{medians[column]:,.2f}",
            f"{maxes[column]:,.2f}",
        )
        for column in means
    ]

    # 상관행렬 전체 대신 타깃과의 상관만 뽑아 문서 분량을 조절한다.
    correlation = stats_summary["correlation"]
    target_corr = correlation.get("income", {})
    corr_items = sorted(
        ((k, v) for k, v in target_corr.items() if k != "income"),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    corr_rows = [(name, f"{value:+.4f}") for name, value in corr_items]

    ttest = stats_summary["ttest_hours_per_week"]
    ttest_significant = bool(ttest["significant"])
    ttest_verdict = (
        "통계적으로 유의하다" if ttest_significant else "통계적으로 유의하지 않다"
    )
    d_label = _describe_cohens_d(float(ttest["cohens_d"]))

    chi = stats_summary["chi_square_education_income"]
    chi_significant = bool(chi["significant"])
    chi_verdict = (
        "유의한 연관이 있다" if chi_significant else "유의한 연관이 확인되지 않았다"
    )
    v_label = _describe_cramers_v(float(chi["cramers_v"]))

    # marital_group 검정은 나중에 추가된 항목이므로, 없는 결과 dict가 들어와도 깨지지 않게 한다.
    marital_chi = stats_summary.get("chi_square_marital_group_income")
    if marital_chi:
        marital_v = float(marital_chi["cramers_v"])
        marital_v_label = _describe_cramers_v(marital_v)
        marital_verdict = (
            "유의한 연관이 있다"
            if bool(marital_chi["significant"])
            else "유의한 연관이 확인되지 않았다"
        )
        marital_chi_block = (
            f"### 카이제곱 검정: {marital_chi['category_column']} × "
            f"{marital_chi['target_column']}\n\n"
            + _md_table(["항목", "값"], _chi_square_rows(marital_chi))
            + "\n\n"
            f"**해석**: 유의수준 {marital_chi['alpha']}에서 "
            f"{marital_chi['category_column']}과 {marital_chi['target_column']}은 "
            f"{marital_verdict}. Cramér's V는 {marital_chi['cramers_v']}로 연관 강도는 "
            f"{marital_v_label} 수준이며, 이는 3개 범주로 축약한 뒤에도 소득과의 연관이 "
            "남아 있음을 뜻한다. 모델에서 원본 marital_status 대신 marital_group 을 쓰는 "
            "선택의 근거로 사용한다.\n\n"
        )
    else:
        marital_chi_block = ""

    # 민감 변수 검정도 나중에 추가된 항목이므로 같은 방식으로 방어한다.
    sensitive_chi_block = ""
    sensitive_tests = [
        ("성별", stats_summary.get("chi_square_sex_income")),
        ("인종", stats_summary.get("chi_square_race_income")),
    ]
    if any(test for _, test in sensitive_tests):
        sensitive_chi_block = (
            "### 소득 격차 검증: sex / race × income\n\n"
            "소득 격차가 성별·인종과 실제로 연관되는지 검정한다. "
            "공정성을 이유로 변수를 먼저 제외하는 대신, 격차의 존재 여부를 "
            "같은 검정 방식으로 확인한 뒤 그 결과를 근거로 삼는다.\n\n"
        )
        for group_label, test in sensitive_tests:
            if not test:
                continue
            test_v = float(test["cramers_v"])
            test_verdict = (
                "유의한 연관이 있다"
                if bool(test["significant"])
                else "유의한 연관이 확인되지 않았다"
            )
            sensitive_chi_block += (
                f"**{group_label} — {test['category_column']} × "
                f"{test['target_column']}**\n\n"
                + _md_table(["항목", "값"], _chi_square_rows(test))
                + "\n\n"
                f"**해석**: 유의수준 {test['alpha']}에서 {test['category_column']}과 "
                f"{test['target_column']}은 {test_verdict}. Cramér's V는 "
                f"{test['cramers_v']}로 연관 강도는 {_describe_cramers_v(test_v)} "
                "수준이다.\n\n"
            )
        sensitive_chi_block += (
            "이 검정은 연관의 유무와 크기만 알려준다. 격차가 왜 생겼는지, "
            "다른 변수(학력·직업·근로시간 등)를 통제해도 남는지는 이 결과만으로 "
            "판단할 수 없다.\n\n"
        )

    return (
        "## 4. 통계 분석\n\n"
        "### 기술통계 (수치형 변수)\n\n"
        + _md_table(
            ["변수", "평균", "표준편차", "최솟값", "중앙값", "최댓값"],
            descriptive_rows,
        )
        + "\n\n"
        "### income과의 상관계수 (절댓값 큰 순)\n\n"
        + _md_table(["변수", "상관계수"], corr_rows)
        + "\n\n"
        "상관계수는 선형 연관성만 나타내며 인과관계를 뜻하지 않는다.\n\n"
        f"### Welch t-test: 소득 집단별 {ttest['value_column']}\n\n"
        + _md_table(
            ["항목", "값"],
            [
                (
                    f"{ttest['group0_label']} 평균",
                    f"{ttest['group0_mean']} (n={ttest['group0_n']:,})",
                ),
                (
                    f"{ttest['group1_label']} 평균",
                    f"{ttest['group1_mean']} (n={ttest['group1_n']:,})",
                ),
                ("평균 차이 (>50K − <=50K)", f"{ttest['mean_difference']}"),
                ("t 통계량", f"{ttest['t_statistic']}"),
                ("p-value", _format_p_value(float(ttest["p_value"]))),
                ("Cohen's d", f"{ttest['cohens_d']} ({d_label})"),
            ],
        )
        + "\n\n"
        f"**해석**: 유의수준 {ttest['alpha']}에서 두 소득 집단의 "
        f"{ttest['value_column']} 평균 차이는 {ttest_verdict}. "
        f"평균 차이는 {ttest['mean_difference']}시간이고 Cohen's d는 "
        f"{ttest['cohens_d']}로 효과 크기는 {d_label} 수준이다. "
        "표본이 크면 작은 차이도 유의해질 수 있으므로 p-value와 효과 크기를 함께 본다.\n\n"
        f"### 카이제곱 검정: {chi['category_column']} × {chi['target_column']}\n\n"
        + _md_table(["항목", "값"], _chi_square_rows(chi))
        + "\n\n"
        f"**해석**: 유의수준 {chi['alpha']}에서 {chi['category_column']}과 "
        f"{chi['target_column']}은 {chi_verdict}. Cramér's V는 {chi['cramers_v']}로 "
        f"연관 강도는 {v_label} 수준이다. 큰 표본에서는 p-value가 매우 작아지므로 "
        "연관의 크기는 Cramér's V로 판단한다.\n\n"
        + marital_chi_block
        + sensitive_chi_block
        + "> 통계 결과는 변수 사이의 연관성만 보여주며, 한 변수가 다른 변수의 원인이라는 "
        "뜻은 아니다."
    )


# -----------------------------------------------------------------------------
# 6. 모델 비교 섹션
# -----------------------------------------------------------------------------
def build_model_section(
    all_metrics: Sequence[Mapping[str, Any]],
    model_charts: Iterable[Path | str],
) -> str:
    """모든 모델 조합의 지표를 표로 정리하고 최종 저장 모델을 표시한다.

    조합 개수를 하드코딩하지 않고 all_metrics를 그대로 순회하므로,
    조합이 추가되거나 제거되어도 표가 자동으로 반영된다.

    Returns:
        '## 5. 모델 비교' 마크다운 섹션 문자열이다.
    """
    default_label = f"{DEFAULT_FEATURE_SET} + {DEFAULT_MODEL}"

    rows = []
    for metrics in all_metrics:
        label = metrics.get("label", "-")
        # 언더샘플링 조합도 동일한 키를 갖지만, 과거 결과 dict를 넣어도 깨지지 않도록
        # 선택 키는 get으로 접근한다.
        is_undersampled = bool(metrics.get("undersample", False))
        is_default = label == default_label and not is_undersampled

        n_train = metrics.get("n_train")
        rows.append(
            (
                f"**{label}**" if is_default else label,
                f"{metrics['accuracy']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1']:.4f}",
                f"{metrics['pr_auc']:.4f}",
                f"{n_train:,}" if isinstance(n_train, int) else "-",
                "O" if is_undersampled else "-",
                "저장됨" if is_default else "",
            )
        )

    table = _md_table(
        [
            "조합",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "PR-AUC",
            "학습 표본",
            "언더샘플링",
            "비고",
        ],
        rows,
    )

    undersampled = [m for m in all_metrics if m.get("undersample", False)]
    if undersampled:
        sample_sizes = {
            m.get("n_train") for m in undersampled if isinstance(m.get("n_train"), int)
        }
        baseline_sizes = {
            m.get("n_train")
            for m in all_metrics
            if not m.get("undersample", False) and isinstance(m.get("n_train"), int)
        }
        size_note = ""
        if sample_sizes and baseline_sizes:
            size_note = (
                f" 학습 표본이 {max(baseline_sizes):,}행에서 "
                f"{min(sample_sizes):,}행으로 줄어든다."
            )
        undersample_note = (
            "\n\n### 클래스 불균형 대응 비교\n\n"
            "언더샘플링은 `train_test_split` 이후 **학습 데이터에만** 적용했고, "
            "테스트 데이터는 원본 클래스 비율을 그대로 유지한다. "
            "따라서 위 표의 모든 행은 동일한 기준으로 비교할 수 있다.\n\n"
            f"- 언더샘플링은 다수 클래스를 무작위로 덜어내므로 데이터가 버려진다."
            f"{size_note}\n"
            "- `class_weight='balanced'`는 데이터를 버리지 않고 비슷한 효과를 내므로, "
            "두 방식을 함께 비교해야 한다.\n"
            "- 언더샘플링 모델은 사전확률이 바뀌어 `predict_proba` 보정이 깨진 상태이므로, "
            "확률값을 그대로 의사결정에 사용하면 안 된다."
        )
    else:
        undersample_note = ""

    # 활용 목적별 권장 모델. 상황·지표·모델 매핑은 고정 서술이고,
    # 근거 수치는 all_metrics 에서 실제 값을 읽어 채운다.
    guide_specs = [
        (
            "범용·균형 (기본 저장)",
            "F1, PR-AUC",
            "HistGradientBoosting",
            "hist_gradient_boosting",
            False,
            lambda m: f"F1 {m['f1']:.4f} / PR-AUC {m['pr_auc']:.4f}",
        ),
        (
            "실제 대상을 놓치면 안 되는 1차 선별",
            "Recall",
            "RandomForest + undersample",
            "random_forest",
            True,
            lambda m: f"Recall {m['recall']:.4f} (Precision {m['precision']:.4f}로 오탐 증가 주의)",
        ),
        (
            "오탐 후속비용이 큼",
            "Precision",
            "RandomForest",
            "random_forest",
            False,
            lambda m: f"Precision {m['precision']:.4f}",
        ),
        (
            "예측 근거 설명이 필요",
            "계수 해석",
            "Balanced Logistic Regression",
            "logistic_regression_balanced",
            False,
            lambda m: f"Recall {m['recall']:.4f} 확보 + 계수 해석 가능",
        ),
    ]

    guide_rows = []
    for situation, metric_name, model_label, model_key, undersample, describe in (
        guide_specs
    ):
        metrics = _find_metrics(all_metrics, model_key, undersample)
        if metrics is None:
            continue
        guide_rows.append((situation, metric_name, model_label, describe(metrics)))

    guide_block = ""
    if guide_rows:
        guide_block = (
            "\n\n### 목적별 모델 선택 가이드\n\n"
            + _md_table(
                ["활용 상황", "우선 지표", "권장 모델", "근거(수치)"], guide_rows
            )
            + "\n\n"
            "목적이 정해지면 그에 맞는 지표·모델을 선택하며, 예측은 최종 판단이 아니라 "
            "추가 검토의 보조 지표로 활용한다."
        )

    chart_block = ""
    charts = list(model_charts)
    if charts:
        chart_block = "\n\n" + _embed_images(charts)

    return (
        "## 5. 모델 비교\n\n"
        "모든 조합은 동일한 테스트 데이터(원본 클래스 비율 유지)로 평가했다.\n\n"
        + table
        + "\n\n"
        f"최종 저장 모델은 **{default_label}** 이며 `{MODEL_PATH.name}` 으로 저장했다. "
        "모델 비교 결과 Accuracy·F1·PR-AUC 에서 가장 우수해 범용 기본 모델로 선택했다. "
        "다만 활용 목적에 따라 우선해야 할 지표가 달라지므로, 목적별 권장 모델은 "
        "아래 의사결정 표로 함께 제시한다.\n\n"
        "이 모델은 부스팅 계열이라 회귀계수가 없다. 변수의 방향 해석이 필요하면 "
        "로지스틱 회귀 조합의 계수를 참고한다. `A_full + LogisticRegression` 은 "
        "race·sex 를 포함해 격차 방향까지 볼 수 있고, `B_final + LogisticRegression` 은 "
        "저장 모델과 동일한 변수 구성이라 해석을 그대로 대응시킬 수 있다. "
        "즉 예측은 HistGradientBoosting 으로 하고, 변수 방향 설명은 로지스틱 계수로 "
        "참고한다. 계수는 다른 변수를 통제했을 때의 연관 방향일 뿐 인과가 아니다."
        + guide_block
        + undersample_note
        + chart_block
    )


# -----------------------------------------------------------------------------
# 7. 산출물 목록 섹션
# -----------------------------------------------------------------------------
def build_artifacts_section(
    eda_summary: Mapping[str, Any],
    stats_summary: Mapping[str, Any],
    png_paths: Iterable[Path | str],
    html_paths: Iterable[Path | str],
) -> str:
    """이번 실행에서 생성된 산출물 경로를 목록으로 정리한다.

    Returns:
        '## 6. 생성 산출물' 마크다운 섹션 문자열이다.
    """
    def rel(path: Path | str) -> str:
        """가능하면 OUTPUT_DIR 기준 상대경로로, 아니면 파일명으로 표기한다."""
        candidate = Path(path)
        try:
            return str(candidate.relative_to(OUTPUT_DIR))
        except ValueError:
            return candidate.name

    metric_rows = [
        ("평가 지표 (JSON)", rel(METRICS_JSON_PATH)),
        ("평가 지표 (CSV)", rel(METRICS_CSV_PATH)),
        ("혼동행렬", rel(CONFUSION_MATRICES_CSV_PATH)),
        ("테스트 예측 상세", rel(TEST_PREDICTIONS_CSV_PATH)),
        ("저장 모델", rel(MODEL_PATH)),
    ]
    table_rows = [("EDA 결과표", rel(p)) for p in eda_summary.get("saved_tables", [])]
    table_rows += [("통계 결과표", rel(p)) for p in stats_summary.get("saved_tables", [])]
    chart_rows = [("정적 차트", f"{IMAGE_REL_DIR}/{Path(p).name}") for p in png_paths]
    chart_rows += [
        ("인터랙티브 차트", f"{INTERACTIVE_REL_DIR}/{Path(p).name}") for p in html_paths
    ]

    return (
        "## 6. 생성 산출물\n\n"
        + _md_table(["구분", "경로 (output 기준)"], metric_rows + table_rows + chart_rows)
        + "\n\n경로는 모두 `output/` 폴더 기준 상대경로다."
    )


# -----------------------------------------------------------------------------
# 8. 리포트 조립 및 저장
# -----------------------------------------------------------------------------
def generate_report(
    eda_summary: Mapping[str, Any],
    stats_summary: Mapping[str, Any],
    all_metrics: Sequence[Mapping[str, Any]],
    loader_comparison: Mapping[str, Any],
    png_paths: Iterable[Path | str],
    html_paths: Iterable[Path | str],
    path: Path = REPORT_PATH,
) -> Path:
    """분석 결과를 모아 마크다운 리포트를 만들고 파일로 저장한다.

    데이터를 다시 처리하거나 모델을 다시 학습하지 않는다.
    이미 계산된 결과 dict와 저장된 산출물 경로만 읽어 문자열로 조립한다.

    Args:
        eda_summary: run_eda 가 반환한 딕셔너리.
        stats_summary: run_statistics 가 반환한 딕셔너리.
        all_metrics: train_and_evaluate 가 만든 모델별 지표 딕셔너리 목록.
        loader_comparison: compare_loaders 가 반환한 딕셔너리.
        png_paths: 저장된 Seaborn PNG 경로 목록.
        html_paths: 저장된 Plotly HTML 경로 목록.
        path: 리포트 저장 경로.

    Returns:
        실제로 저장된 report.md 파일 경로이다.
    """
    png_list = [Path(p) for p in png_paths]
    html_list = [Path(p) for p in html_paths]
    eda_charts, model_charts = _split_charts(png_list)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    sections = [
        (
            "# Adult Census Income 분석 리포트\n\n"
            f"_자동 생성: {generated_at}_\n\n"
            "이 문서는 `python main.py` 실행 결과를 바탕으로 `src/report.py` 가 "
            "자동 생성한다. 직접 수정하면 다음 실행에서 덮어쓰인다."
        ),
        build_overview_section(eda_summary),
        build_data_preparation_section(eda_summary, loader_comparison),
        build_eda_section(eda_summary, eda_charts, html_list),
        build_statistics_section(stats_summary),
        build_model_section(all_metrics, model_charts),
        build_artifacts_section(eda_summary, stats_summary, png_list, html_list),
    ]
    markdown = "\n\n---\n\n".join(sections) + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")

    logger.info("리포트 저장: %s (%d자)", path, len(markdown))
    return path
