"""
[Day 2] 종합실습 - 2단계: 시각화 (Adult Census Income)
- Seaborn 정적 차트 1개: 소득 구간별 주당 근로시간 분포 (그룹 비교)
- Plotly 인터랙티브 차트 1개: 연령 분포를 소득 구간별로 비교 (분포)
- 모든 차트에 제목·축 레이블 포함 (채점 기준)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 화면 없이 파일로만 저장
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import plotly.express as px
import seaborn as sns

# ── 경로 설정 ────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed" / "adult_cleaned.parquet"
FIG = ROOT / "output" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ── 한글 폰트 설정 (macOS: AppleGothic, Windows: Malgun Gothic) ──
available = {f.name for f in font_manager.fontManager.ttflist}
for font in ["AppleGothic", "Malgun Gothic", "NanumGothic"]:
    if font in available:
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False

results = {}

# ── 데이터 로딩 ─────────────────────────────────────────────
df = pd.read_parquet(PROCESSED)
print(f"정제 데이터 로딩: {df.shape}")

# ── 1. Seaborn 정적 차트: 소득 구간별 주당 근로시간 (그룹 비교) ──
plt.figure(figsize=(8, 5))
ax = sns.boxplot(data=df, x="income", y="hours-per-week",
                 order=["<=50K", ">50K"], palette=["#93c5fd", "#2563eb"])
ax.set_title("소득 구간별 주당 근로시간 분포 (Adult Census)", fontsize=13)
ax.set_xlabel("소득 구간")
ax.set_ylabel("주당 근로시간 (시간)")
plt.tight_layout()
seaborn_path = FIG / "seaborn_hours_by_income.png"
plt.savefig(seaborn_path, dpi=150)
plt.close()
print(f"Seaborn 정적 차트 저장: {seaborn_path}")

# ── 2. Plotly 인터랙티브 차트: 소득 구간별 연령 분포 (분포) ──
fig = px.histogram(
    df, x="age", color="income", barmode="overlay", nbins=40, opacity=0.6,
    title="소득 구간별 연령 분포 (Adult Census)",
    labels={"age": "연령 (세)", "count": "인원 수", "income": "소득 구간"},
    category_orders={"income": ["<=50K", ">50K"]},
)
fig.update_layout(yaxis_title="인원 수")
plotly_path = FIG / "plotly_age_by_income.html"
fig.write_html(plotly_path, include_plotlyjs="cdn")
print(f"Plotly 인터랙티브 차트 저장: {plotly_path}")

# ── 결과 요약 저장 (report.md 자동 생성용) ──────────────────
hours_mean = df.groupby("income")["hours-per-week"].mean()
results["seaborn"] = {
    "file": str(seaborn_path.relative_to(ROOT)), "type": "그룹 비교",
    "desc": "소득 구간별 주당 근로시간 박스플롯",
    "insight": f"평균 근로시간: >50K {hours_mean['>50K']:.1f}시간 vs <=50K {hours_mean['<=50K']:.1f}시간",
}
results["plotly"] = {
    "file": str(plotly_path.relative_to(ROOT)), "type": "분포",
    "desc": "소득 구간별 연령 히스토그램 (오버레이)",
}
with open(ROOT / "output" / "results_02_visualization.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("시각화 요약 저장 완료")
