"""Seaborn·Plotly 기반 시각화 산출물을 생성한다."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns


def create_static_dashboard(
    frame: pd.DataFrame,
    correlation: pd.DataFrame,
    output_path: Path,
    *,
    sample_size: int,
    random_state: int,
) -> Path:
    """분포·그룹 비교·상관관계를 2×2 Seaborn Figure로 저장합니다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plot_frame = frame.sample(
        n=min(sample_size, len(frame)),
        random_state=random_state,
    ).copy()

    plot_frame["is_high_income"] = (plot_frame["income"] == ">50K").astype(int)

    education_rate = (
        frame.assign(is_high_income=(frame["income"] == ">50K").astype(int))
        .dropna(subset=["education"])
        .groupby("education", as_index=False)
        .agg(
            high_income_rate=("is_high_income", "mean"),
            count=("is_high_income", "size"),
        )
        .query("count >= 100")
        .sort_values("high_income_rate", ascending=False)
        .head(10)
    )
    education_rate["high_income_rate"] *= 100

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    sns.histplot(
        data=plot_frame,
        x="age",
        hue="income",
        bins=35,
        kde=True,
        element="step",
        common_norm=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Age Distribution by Income Group")
    axes[0, 0].set_xlabel("Age")

    sns.boxplot(
        data=plot_frame,
        x="income",
        y="hours-per-week",
        showfliers=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Weekly Working Hours by Income Group")
    axes[0, 1].set_xlabel("Income")
    axes[0, 1].set_ylabel("Hours per Week")

    sns.barplot(
        data=education_rate,
        x="high_income_rate",
        y="education",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("High-Income Rate by Education")
    axes[1, 0].set_xlabel("High-Income Rate (%)")
    axes[1, 0].set_ylabel("Education")

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        vmin=-1,
        vmax=1,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Numeric Feature Correlation")

    fig.suptitle(
        "Adult Census Income — EDA Dashboard",
        fontsize=18,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def create_interactive_chart(
    frame: pd.DataFrame,
    output_path: Path,
) -> tuple[Path, pd.DataFrame]:
    """직업별 고소득 비율을 Plotly HTML로 저장합니다."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = (
        frame.assign(is_high_income=(frame["income"] == ">50K").astype(int))
        .dropna(subset=["occupation"])
        .groupby("occupation", as_index=False)
        .agg(
            high_income_rate=("is_high_income", "mean"),
            respondents=("is_high_income", "size"),
        )
        .query("respondents >= 100")
        .sort_values("high_income_rate", ascending=False)
    )
    summary["high_income_rate"] *= 100

    figure = px.bar(
        summary,
        x="occupation",
        y="high_income_rate",
        hover_data={
            "respondents": ":,",
            "high_income_rate": ":.2f",
        },
        labels={
            "occupation": "Occupation",
            "high_income_rate": "High-Income Rate (%)",
            "respondents": "Respondents",
        },
        title="High-Income Rate by Occupation",
    )
    figure.update_layout(
        template="plotly_white",
        xaxis_tickangle=-35,
    )
    figure.write_html(
        output_path,
        include_plotlyjs=True,
        auto_open=False,
    )
    return output_path, summary
