"""
[Day 2] 종합실습 - 3단계: 통계 분석 (Adult Census Income)
- 기술통계: 평균·표준편차·분위수
- 변수 간 상관계수 계산
- t-test: 소득 구간(>50K vs <=50K)별 주당 근로시간 평균 차이 검정
"""
import json
from pathlib import Path

import pandas as pd
from scipy import stats

# ── 경로 설정 ────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data" / "processed" / "adult_cleaned.parquet")

results = {}
NUM_COLS = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]

# ── 1. 기술통계 (평균·표준편차·분위수) ──────────────────────
print("=" * 60)
print("1. 기술통계")
print("=" * 60)
desc = df[NUM_COLS].describe()
print(desc.round(2))
results["describe"] = {c: {"mean": round(float(df[c].mean()), 2),
                           "std": round(float(df[c].std()), 2),
                           "q25": float(df[c].quantile(0.25)),
                           "q50": float(df[c].quantile(0.50)),
                           "q75": float(df[c].quantile(0.75))} for c in NUM_COLS}

# ── 2. 상관계수 ─────────────────────────────────────────────
# 수치형 변수들과 타깃(income_over_50k) 간 피어슨 상관계수를 계산한다.
print()
print("=" * 60)
print("2. 상관계수 (수치형 변수 + 타깃)")
print("=" * 60)
corr = df[NUM_COLS + ["income_over_50k"]].corr()
print(corr.round(3))
target_corr = corr["income_over_50k"].drop("income_over_50k").sort_values(ascending=False)
print("\n[타깃과의 상관계수 순위]")
print(target_corr.round(3))
results["correlation_with_target"] = {k: round(float(v), 3) for k, v in target_corr.items()}

# ── 3. t-test: 소득 구간별 주당 근로시간 차이 ───────────────
# 귀무가설(H0): 두 소득 집단의 주당 근로시간 평균은 같다.
# 대립가설(H1): 두 집단의 평균은 다르다.
# equal_var=False → 두 집단의 분산이 다르다고 가정하는 Welch's t-test 사용.
high = df.loc[df["income_over_50k"] == 1, "hours-per-week"]
low = df.loc[df["income_over_50k"] == 0, "hours-per-week"]
t_stat, p_value = stats.ttest_ind(high, low, equal_var=False)

print()
print("=" * 60)
print("3. t-test: 소득 구간별 주당 근로시간")
print("=" * 60)
print(f">50K  집단: n={len(high):,}, 평균 {high.mean():.2f}시간, 표준편차 {high.std():.2f}")
print(f"<=50K 집단: n={len(low):,}, 평균 {low.mean():.2f}시간, 표준편차 {low.std():.2f}")
print(f"t-statistic = {t_stat:.3f}")
print(f"p-value     = {p_value:.3e}")

# p-value 해석: 유의수준 0.05와 비교하여 귀무가설 기각 여부를 판단한다.
if p_value < 0.05:
    interpretation = (
        f"p-value({p_value:.3e})가 유의수준 0.05보다 작으므로 귀무가설을 기각한다. "
        f"즉, 고소득(>50K) 집단의 주당 근로시간(평균 {high.mean():.1f}시간)은 "
        f"저소득 집단(평균 {low.mean():.1f}시간)과 통계적으로 유의미하게 다르다."
    )
else:
    interpretation = (
        f"p-value({p_value:.3e})가 유의수준 0.05보다 크므로 귀무가설을 기각할 수 없다. "
        f"두 집단의 주당 근로시간 차이는 통계적으로 유의하지 않다."
    )
print(f"\n[해석] {interpretation}")

results["ttest"] = {
    "variable": "hours-per-week",
    "group_high": {"n": len(high), "mean": round(float(high.mean()), 2)},
    "group_low": {"n": len(low), "mean": round(float(low.mean()), 2)},
    "t_stat": round(float(t_stat), 3),
    "p_value": float(p_value),
    "interpretation": interpretation,
}

with open(ROOT / "output" / "results_03_statistics.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\n통계 분석 요약 저장 완료")
