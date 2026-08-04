"""Seaborn 정적 시각화(PNG) + Plotly 인터랙티브 시각화(HTML).

색 사용 규칙 (차트마다 흔들리지 않도록 고정):
  - 소득 클래스는 항상 같은 색을 쓴다.  <=50K = 파랑, >50K = 주황
  - 순위/크기만 보여주는 단일 계열 차트는 한 가지 색(파랑)만 쓴다.
  - 상관행렬처럼 +/- 방향이 있는 값은 발산형(파랑 - 회색 - 주황) 색상을 쓴다.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 저장 (서버/스크립트 실행용)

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

logger = logging.getLogger(__name__)

# 고정 색상 슬롯
COLOR_LOW = "#2a78d6"   # <=50K
COLOR_HIGH = "#eb6834"  # >50K
COLOR_SINGLE = "#2a78d6"
INCOME_LABELS = {0: "<=50K", 1: ">50K"}
INCOME_COLOR_MAP = {"<=50K": COLOR_LOW, ">50K": COLOR_HIGH}

# 상관행렬용 발산형 색상 (두 색 + 중립 회색 중간값)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "income_diverging", [COLOR_LOW, "#e8e6e1", COLOR_HIGH]
)


# 한글 라벨이 네모(□)로 깨지지 않도록 시스템에 설치된 한글 폰트를 찾아 쓴다.
KOREAN_FONT_CANDIDATES = [
    "Apple SD Gothic Neo",  # macOS. bold 굵기가 있어 제목이 깨지지 않는다
    "AppleGothic",
    "NanumGothic",
    "Malgun Gothic",
    "Noto Sans CJK KR",
]


def find_korean_font() -> str | None:
    """설치된 한글 폰트 이름을 하나 찾아 반환한다. 없으면 None."""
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
    plt.rcParams["axes.unicode_minus"] = False  # 음수 부호가 깨지는 문제 방지

    plt.rcParams.update(
        {
            "figure.dpi": FIG_DPI,
            "savefig.dpi": FIG_DPI,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#c9c8c3",
            "grid.color": "#e8e6e1",  # 그리드는 배경으로 물러나게
            "grid.linewidth": 0.8,
            "font.size": 10,
        }
    )


def _save(fig: plt.Figure, filename: str, out_dir: Path = IMAGE_DIR) -> Path:
    """Figure 를 tight_layout 적용 후 PNG 로 저장하고 경로를 반환한다."""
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

    Args:
        df: 정제된 DataFrame.
        column: 그룹 기준 범주형 컬럼명.

    Returns:
        ratio(%) 내림차순으로 정렬된 DataFrame.
    """
    grouped = (
        df.dropna(subset=[column])
        .groupby(column, observed=True)[TARGET_COLUMN]
        .agg(count="size", high_income="sum")
    )
    grouped["ratio"] = grouped["high_income"] / grouped["count"] * 100
    return grouped.sort_values("ratio", ascending=False).reset_index()


# --------------------------------------------------------------------------
# Seaborn 정적 차트
# --------------------------------------------------------------------------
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

    ax.set_title("소득 클래스 분포 (Adult Census Income)")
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
    ax.invert_yaxis()  # 비율이 높은 항목이 위로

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

    mask = np.triu(np.ones_like(corr, dtype=bool))  # 대각선 포함 위쪽 삼각형 숨김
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


def create_seaborn_charts(df: pd.DataFrame) -> list[Path]:
    """Seaborn 정적 차트 5종을 모두 생성한다.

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
    ]
    for path in paths:
        print(f"  저장 완료: {path.relative_to(path.parents[2])}")
    return paths


# --------------------------------------------------------------------------
# Plotly 인터랙티브 차트
# --------------------------------------------------------------------------
def _write_html(fig, filename: str, out_dir: Path = INTERACTIVE_DIR) -> Path:
    """Plotly Figure 를 자체 완결 HTML 로 저장한다 (오프라인에서도 열림)."""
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
    bins = [16, 24, 34, 44, 54, 64, 100]
    labels = ["17-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    plot_df = df.assign(age_group=pd.cut(df["age"], bins=bins, labels=labels))

    grouped = (
        plot_df.groupby("age_group", observed=True)[TARGET_COLUMN]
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
