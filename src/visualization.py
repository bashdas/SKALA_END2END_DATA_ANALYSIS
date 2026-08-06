"""
==============================================================================
작성자: 판교 1반 3조
작성 목적: EDA 결과를 Seaborn 정적 차트와 Plotly 인터랙티브 차트로 생성한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 정적 및 인터랙티브 시각화 생성 모듈

[처리 흐름]
1. 비대화형 그래프 환경과 시각화 의존성을 설정한다.
2. 공통 색상, 한글 폰트, 그래프 스타일을 정의한다.
3. 파일 저장과 고소득 비율 계산 보조 함수를 제공한다.
4. Seaborn 기반 정적 차트를 생성한다.
5. Plotly 기반 인터랙티브 차트를 생성한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 비대화형 그래프 환경 및 의존성
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

# 서버나 자동 실행 환경에서도 화면 장치 없이 PNG를 저장할 수 있도록 비대화형 백엔드를 사용한다.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src.config import (
    FIG_DPI,
    IMAGE_DIR,
    INTERACTIVE_DIR,
    SEABORN_STYLE,
    TARGET_COLUMN,
)
from src.eda import compute_group_income_ratio

# -----------------------------------------------------------------------------
# 2. 공통 색상, 폰트 및 스타일
# -----------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# 고정 색상 슬롯
# 동일한 소득 클래스가 모든 차트에서 같은 의미로 인식되도록 색상 슬롯을 고정한다.
COLOR_LOW = "#2a78d6"
COLOR_HIGH = "#eb6834"
COLOR_SINGLE = "#2a78d6"
INCOME_LABELS = {0: "<=50K", 1: ">50K"}
INCOME_COLOR_MAP = {"<=50K": COLOR_LOW, ">50K": COLOR_HIGH}

# 상관행렬용 발산형 색상 (두 색 + 중립 회색 중간값)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "income_diverging", [COLOR_LOW, "#e8e6e1", COLOR_HIGH]
)


# 한글 라벨이 네모(□)로 깨지지 않도록 시스템에 설치된 한글 폰트를 찾아 쓴다.
KOREAN_FONT_CANDIDATES = [
    # macOS 기본 환경에서 굵은 제목까지 안정적으로 출력되는 폰트를 우선한다.
    "Apple SD Gothic Neo",
    "AppleGothic",
    "NanumGothic",
    "Malgun Gothic",
    "Noto Sans CJK KR",
]


def find_korean_font() -> str | None:
    """설치된 후보 중 사용할 수 있는 한글 폰트 이름을 찾는다.

    Returns:
        문자열 - 우선순위가 가장 높은 설치 폰트 이름이다.
        None - 후보 한글 폰트를 찾지 못한 경우이다.
    """
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in KOREAN_FONT_CANDIDATES:
        if name in installed:
            return name
    return None


def setup_style() -> None:
    """Seaborn / Matplotlib 공통 스타일과 한글 폰트를 적용한다."""
    sns.set_theme(style=SEABORN_STYLE)

    font_name = find_korean_font()
    if font_name:
        plt.rcParams["font.family"] = font_name
        logger.info("한글 폰트 적용: %s", font_name)
    else:
        logger.warning(
            "한글 폰트를 찾지 못했습니다. 차트의 한글이 깨질 수 있습니다."
        )
    # 일부 한글 폰트에서 유니코드 음수 기호가 누락되므로 ASCII 호환 표시를 사용한다.
    plt.rcParams["axes.unicode_minus"] = False

    plt.rcParams.update(
        {
            "figure.dpi": FIG_DPI,
            "savefig.dpi": FIG_DPI,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#c9c8c3",
            # 데이터 요소보다 그리드가 두드러지지 않도록 낮은 대비를 사용한다.
            "grid.color": "#e8e6e1",
            "grid.linewidth": 0.8,
            "font.size": 10,
        }
    )


# -----------------------------------------------------------------------------
# 3. 시각화 공통 보조 함수
# -----------------------------------------------------------------------------
def _save(fig: plt.Figure, filename: str, out_dir: Path = IMAGE_DIR) -> Path:
    """Figure의 잘림을 방지한 뒤 PNG로 저장한다.

    Returns:
        실제로 저장된 PNG 파일 경로이다.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.tight_layout()
    # pad_inches 를 조금 주지 않으면 세로로 회전된 한글 축 라벨이 잘린다.
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    logger.info("차트 저장: %s", path)
    return path


def _high_income_ratio(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """범주형 컬럼별 고소득(>50K) 비율과 표본 수를 계산한다.

    집계 자체는 eda.compute_group_income_ratio 를 재사용하고, 차트에서 쓰던
    컬럼명(count / high_income / ratio)과 정렬 규칙만 인자로 지정한다.
    차트 축 표기를 위해 반올림하지 않은 원본 비율을 그대로 사용한다.

    Args:
        df: 정제된 DataFrame.
        column: 그룹 기준 범주형 컬럼명.

    Returns:
        ratio(%) 내림차순으로 정렬된 DataFrame.
    """
    return compute_group_income_ratio(
        df,
        column,
        count_name="count",
        high_income_name="high_income",
        ratio_name="ratio",
        round_digits=None,
        sort_by_ratio=True,
    )


# -----------------------------------------------------------------------------
# 4. Seaborn 정적 차트
# -----------------------------------------------------------------------------
def plot_income_distribution(df: pd.DataFrame) -> Path:
    """income 클래스 분포 막대 차트를 그리고 저장한다."""
    counts = df[TARGET_COLUMN].map(INCOME_LABELS).value_counts().reindex(
        ["<=50K", ">50K"]
    )
    total = int(counts.sum())

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(
        counts.index,
        counts.values,
        color=[COLOR_LOW, COLOR_HIGH],
        width=0.55,
    )
    # 막대 위에 값 직접 표기 (숫자를 읽으려고 축을 훑지 않도록)
    for x, value in zip(counts.index, counts.values):
        ax.text(
            x,
            value + total * 0.012,
            f"{value:,}\n({value / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#52514e",
        )

    # 이 차트는 '전체 정제 데이터'의 분포이며 모집단 설명이 목적이다.
    # 언더샘플링은 분할 이후 학습 데이터에만 적용하므로 이 차트는 균형을 이루지 않는다.
    # 언더샘플링 적용 결과는 08_undersampling_class_balance.png 에서 확인한다.
    ax.set_title("소득 클래스 분포 (전체 데이터, 원본 비율)")
    ax.set_xlabel("연간 소득 구간")
    ax.set_ylabel("응답자 수 (명)")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.margins(x=0.2)
    return _save(fig, "01_income_distribution.png")


def plot_age_by_income(df: pd.DataFrame) -> Path:
    """income 클래스별 age 분포 boxplot 을 그리고 저장한다."""
    plot_df = df.assign(income_label=df[TARGET_COLUMN].map(INCOME_LABELS))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.boxplot(
        data=plot_df,
        x="income_label",
        y="age",
        hue="income_label",
        order=["<=50K", ">50K"],
        palette=INCOME_COLOR_MAP,
        legend=False,
        width=0.5,
        linewidth=1.2,
        fliersize=2,
        ax=ax,
    )
    ax.set_title("소득 클래스별 연령 분포")
    ax.set_xlabel("연간 소득 구간")
    ax.set_ylabel("나이 (세)")
    return _save(fig, "02_age_by_income.png")


def plot_high_income_ratio(
    df: pd.DataFrame, column: str, title: str, filename: str, xlabel: str
) -> Path:
    """범주형 변수별 고소득 비율 가로 막대 차트를 그리고 저장한다.

    Args:
        df: 정제된 DataFrame.
        column: 그룹 기준 컬럼.
        title: 차트 제목.
        filename: 저장 파일명.
        xlabel: 그룹 축 이름.
    """
    ratio_df = _high_income_ratio(df, column)

    fig, ax = plt.subplots(figsize=(8, max(4.5, 0.38 * len(ratio_df) + 1.5)))
    ax.barh(
        ratio_df[column].astype(str),
        ratio_df["ratio"],
        color=COLOR_SINGLE,
        height=0.65,
    )
    # 순위형 차트는 높은 비율이 위에서 먼저 읽히도록 축 방향을 뒤집는다.
    ax.invert_yaxis()

    for y, (ratio, count) in enumerate(zip(ratio_df["ratio"], ratio_df["count"])):
        ax.text(
            ratio + 1,
            y,
            f"{ratio:.1f}%  (n={count:,})",
            va="center",
            fontsize=9,
            color="#52514e",
        )

    overall = df[TARGET_COLUMN].mean() * 100
    ax.axvline(overall, color="#8a8880", linestyle="--", linewidth=1)
    ax.text(
        overall,
        -0.9,
        f"전체 평균 {overall:.1f}%",
        color="#52514e",
        fontsize=9,
        ha="center",
    )

    ax.set_title(title)
    ax.set_xlabel("고소득(>50K) 비율 (%)")
    ax.set_ylabel(xlabel)
    ax.set_xlim(0, min(100, ratio_df["ratio"].max() * 1.35 + 5))
    return _save(fig, filename)


def plot_correlation_heatmap(df: pd.DataFrame) -> Path:
    """수치형 변수 상관행렬 heatmap 을 그리고 저장한다.

    대각선(항상 1.00)과 위쪽 삼각형은 가린다. 그대로 두면 1.00 이 색 범위를
    독차지해서 정작 봐야 할 변수 간 상관관계가 전부 흐릿하게 보이기 때문이다.
    색 범위도 -1~1 이 아니라 실제 값 범위에 맞춘다.
    """
    corr = df.select_dtypes(include="number").corr()

    # 중복 정보와 항상 1인 대각선을 숨겨 변수 간 관계에 색상 범위를 집중한다.
    mask = np.triu(np.ones_like(corr, dtype=bool))
    off_diagonal_max = float(corr.where(~mask).abs().max().max())
    limit = min(1.0, round(off_diagonal_max + 0.05, 2))

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=DIVERGING_CMAP,
        vmin=-limit,
        vmax=limit,
        center=0,
        linewidths=1.5,
        linecolor="white",
        square=True,
        cbar_kws={"label": "상관계수 (Pearson)"},
        annot_kws={"fontsize": 9},
        ax=ax,
    )
    ax.set_title(f"수치형 변수 상관행렬 (색 범위 ±{limit:.2f})")
    ax.set_xlabel("변수")
    ax.set_ylabel("변수")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    return _save(fig, "05_correlation_heatmap.png")



def plot_work_hours_group_ratio(df: pd.DataFrame) -> Path:
    """주당 근로시간 구간별 고소득 비율과 표본 수를 저장한다."""
    return plot_high_income_ratio(
        df,
        "work_hours_group",
        "주당 근로시간 구간별 고소득(>50K) 비율",
        "06_high_income_ratio_by_work_hours_group.png",
        "주당 근로시간 구간",
    )


def plot_capital_activity_by_income(df: pd.DataFrame) -> Path:
    """소득 집단별 자본이득·손실 발생 비율을 묶은 막대 차트로 저장한다."""
    rows = []
    for income_value, income_label in [(0, "<=50K"), (1, ">50K")]:
        group = df[df[TARGET_COLUMN] == income_value]
        rows.extend(
            [
                {
                    "income_label": income_label,
                    "activity": "자본이득 있음",
                    "ratio": group["has_capital_gain"].mean() * 100,
                },
                {
                    "income_label": income_label,
                    "activity": "자본손실 있음",
                    "ratio": group["has_capital_loss"].mean() * 100,
                },
            ]
        )
    plot_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    sns.barplot(
        data=plot_df,
        x="income_label",
        y="ratio",
        hue="activity",
        palette=[COLOR_SINGLE, COLOR_HIGH],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_title("소득 집단별 자본이득·손실 발생 비율")
    ax.set_xlabel("연간 소득 구간")
    ax.set_ylabel("0보다 큰 값의 비율 (%)")
    ax.legend(title="자본소득 활동")
    return _save(fig, "07_capital_activity_by_income.png")

def plot_undersampling_balance(
    y_train_before: pd.Series,
    y_train_after: pd.Series,
    y_test: pd.Series,
) -> Path:
    """언더샘플링 전후의 학습 데이터 클래스 균형과 테스트 데이터 보존을 함께 보여준다.

    01_income_distribution.png 는 '전체 데이터'의 원본 분포를 그리므로 불균형 상태가
    그대로 나타난다. 언더샘플링은 분할 이후 학습 데이터에만 적용되므로, 그 효과는
    이 차트에서 확인해야 한다.

    세 번째 묶음(테스트 데이터)이 원본 비율을 유지하는지가 중요하다.
    테스트 데이터까지 균형을 맞추면 평가 기준 자체가 현실과 달라진다.

    Args:
        y_train_before: 언더샘플링 이전 학습 타깃.
        y_train_after: 언더샘플링 이후 학습 타깃.
        y_test: 테스트 타깃 (언더샘플링을 적용하지 않는다).

    Returns:
        저장된 PNG 파일 경로이다.
    """
    groups = {
        "학습 데이터\n(언더샘플링 전)": y_train_before,
        "학습 데이터\n(언더샘플링 후)": y_train_after,
        "테스트 데이터\n(원본 비율 유지)": y_test,
    }

    labels = list(groups.keys())
    low_counts = [int((y == 0).sum()) for y in groups.values()]
    high_counts = [int((y == 1).sum()) for y in groups.values()]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_low = ax.bar(x - width / 2, low_counts, width, label="<=50K", color=COLOR_LOW)
    bars_high = ax.bar(
        x + width / 2, high_counts, width, label=">50K", color=COLOR_HIGH
    )

    # 균형 여부는 절대 개수보다 비율로 판단해야 하므로 두 값을 함께 표기한다.
    top = max(low_counts + high_counts)
    for bars, counts in ((bars_low, low_counts), (bars_high, high_counts)):
        for bar, value, y in zip(bars, counts, groups.values()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + top * 0.015,
                f"{value:,}\n({value / len(y) * 100:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#52514e",
            )

    ax.set_title("언더샘플링 전후 클래스 균형 (학습 데이터에만 적용)")
    ax.set_ylabel("표본 수 (명)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, top * 1.2)
    ax.legend(title="연간 소득 구간")
    return _save(fig, "08_undersampling_class_balance.png")


def create_seaborn_charts(df: pd.DataFrame) -> list[Path]:
    """Seaborn 정적 차트 7종을 모두 생성한다.

    Args:
        df: 정제된 DataFrame.

    Returns:
        저장된 PNG 경로 목록.
    """
    setup_style()
    paths = [
        plot_income_distribution(df),
        plot_age_by_income(df),
        plot_high_income_ratio(
            df,
            "education",
            "학력별 고소득(>50K) 비율",
            "03_high_income_ratio_by_education.png",
            "학력",
        ),
        plot_high_income_ratio(
            df,
            "occupation",
            "직업군별 고소득(>50K) 비율",
            "04_high_income_ratio_by_occupation.png",
            "직업군",
        ),
        plot_correlation_heatmap(df),
        plot_work_hours_group_ratio(df),
        plot_capital_activity_by_income(df),
    ]
    for path in paths:
        print(f"  저장 완료: {path.relative_to(path.parents[2])}")
    return paths


# -----------------------------------------------------------------------------
# 5. Plotly 인터랙티브 차트
# -----------------------------------------------------------------------------
def _write_html(fig, filename: str, out_dir: Path = INTERACTIVE_DIR) -> Path:
    """Plotly Figure를 외부 네트워크 없이 열 수 있는 HTML로 저장한다.

    Returns:
        실제로 저장된 HTML 파일 경로이다.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.write_html(path, include_plotlyjs=True)
    logger.info("인터랙티브 차트 저장: %s", path)
    return path


def plot_interactive_education_income(df: pd.DataFrame) -> Path:
    """학력별 소득 구간 비율을 100% 누적 막대로 그리고 HTML 로 저장한다."""
    plot_df = (
        df.dropna(subset=["education"])
        .assign(income_label=lambda d: d[TARGET_COLUMN].map(INCOME_LABELS))
        .groupby(["education", "education_num", "income_label"], observed=True)
        .size()
        .reset_index(name="count")
        .sort_values("education_num")
    )
    plot_df["ratio"] = plot_df.groupby("education", observed=True)["count"].transform(
        lambda s: s / s.sum() * 100
    )

    fig = px.bar(
        plot_df,
        x="education",
        y="ratio",
        color="income_label",
        color_discrete_map=INCOME_COLOR_MAP,
        category_orders={"income_label": ["<=50K", ">50K"]},
        custom_data=["count"],
        title="학력별 소득 구간 비율 (마우스를 올리면 인원 수가 표시됩니다)",
        labels={
            "education": "학력",
            "ratio": "비율 (%)",
            "income_label": "소득 구간",
        },
    )
    fig.update_traces(
        hovertemplate="<b>%{x}</b><br>비율: %{y:.1f}%<br>인원: %{customdata[0]:,}명<extra>%{fullData.name}</extra>"
    )
    fig.update_layout(
        barmode="stack",
        hovermode="x unified",
        yaxis_title="비율 (%)",
        xaxis_title="학력 (education_num 오름차순)",
        legend_title_text="소득 구간",
        plot_bgcolor="#fcfcfb",
    )
    return _write_html(fig, "education_income_ratio.html")


def plot_interactive_age_group_income(df: pd.DataFrame) -> Path:
    """연령대별 고소득 비율 선 그래프를 그리고 HTML 로 저장한다."""
    if "age_group" not in df.columns:
        raise KeyError("age_group 파생변수가 없습니다. add_analysis_features()를 먼저 실행하세요.")

    grouped = (
        df.groupby("age_group", observed=True)[TARGET_COLUMN]
        .agg(count="size", high_income="sum")
        .reset_index()
    )
    grouped["ratio"] = grouped["high_income"] / grouped["count"] * 100

    fig = px.line(
        grouped,
        x="age_group",
        y="ratio",
        markers=True,
        custom_data=["count", "high_income"],
        title="연령대별 고소득(>50K) 비율",
        labels={"age_group": "연령대", "ratio": "고소득 비율 (%)"},
    )
    fig.update_traces(
        line_color=COLOR_SINGLE,
        line_width=2,
        marker_size=9,
        hovertemplate=(
            "<b>%{x}세</b><br>고소득 비율: %{y:.1f}%<br>"
            "고소득 인원: %{customdata[1]:,}명 / 전체 %{customdata[0]:,}명<extra></extra>"
        ),
    )
    fig.update_layout(
        hovermode="x unified",
        yaxis_title="고소득 비율 (%)",
        xaxis_title="연령대 (세)",
        plot_bgcolor="#fcfcfb",
    )
    return _write_html(fig, "age_group_income_ratio.html")


def create_plotly_charts(df: pd.DataFrame) -> list[Path]:
    """Plotly 인터랙티브 차트를 생성한다.

    Args:
        df: 정제된 DataFrame.

    Returns:
        저장된 HTML 경로 목록.
    """
    paths = [
        plot_interactive_education_income(df),
        plot_interactive_age_group_income(df),
    ]
    for path in paths:
        print(f"  저장 완료: {path.relative_to(path.parents[2])}")
    return paths
