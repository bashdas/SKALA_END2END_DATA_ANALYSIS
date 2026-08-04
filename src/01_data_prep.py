"""
[Day 2] 종합실습 - 1단계: 데이터 준비 (Adult Census Income)
- adult.data를 Pandas와 Polars 양쪽으로 로딩하여 속도/결과 비교
- 결측치(' ?')·중복 처리 및 기본 EDA
- 이후 단계에서 재사용할 정제 데이터와 EDA 요약(JSON) 저장
"""
import json
import time
from pathlib import Path

import pandas as pd
import polars as pl

# ── 경로·컬럼 정의 ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "adult.data"
PROCESSED = ROOT / "data" / "processed" / "adult_cleaned.parquet"
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)

# 원본 파일에는 헤더가 없으므로 공식 문서의 컬럼명을 직접 지정한다.
COLS = ["age", "workclass", "fnlwgt", "education", "education-num",
        "marital-status", "occupation", "relationship", "race", "sex",
        "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

results = {}

# ── 0. 데이터 준비 ──────────────────────────────────────────
# 강의 자료의 코드 그대로 UCI URL에서 로딩하되,
# 반복 실행 시 매번 내려받지 않도록 최초 1회만 data/raw/에 캐시한다.
if not RAW.exists():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"원본 데이터 다운로드: {URL}")
    pd.read_csv(URL, header=None, names=COLS, na_values=" ?",
                skipinitialspace=True).to_csv(RAW, index=False, header=False)
    print(f"로컬 캐시 저장 완료: {RAW}")

# ── 1. Pandas vs Polars 로딩 속도 비교 ──────────────────────
# 결측치는 ' ?'로 표기되어 있어 na_values로 지정한다.
t0 = time.perf_counter()
df_pd = pd.read_csv(RAW, header=None, names=COLS, na_values=" ?", skipinitialspace=True)
pandas_sec = time.perf_counter() - t0

# Polars는 skipinitialspace 옵션이 없으므로 로딩 후 문자열 공백을 제거하고
# '?'를 결측치로 변환하는 후처리를 시간 측정에 포함한다.
t0 = time.perf_counter()
df_pl = pl.read_csv(RAW, has_header=False, new_columns=COLS)
df_pl = df_pl.with_columns([
    pl.col(c).str.strip_chars().replace("?", None)
    for c in df_pl.columns if df_pl[c].dtype == pl.Utf8
])
polars_sec = time.perf_counter() - t0

print("=" * 60)
print("1. Pandas vs Polars 로딩 비교")
print("=" * 60)
print(f"Pandas 로딩 시간 : {pandas_sec:.3f}초, shape={df_pd.shape}")
print(f"Polars 로딩 시간 : {polars_sec:.3f}초, shape={df_pl.shape}")
print(f"속도 비율        : Polars가 약 {pandas_sec / polars_sec:.1f}배 빠름")
assert df_pd.shape == df_pl.shape, "두 라이브러리의 로딩 결과 shape이 다릅니다!"
print("→ 두 라이브러리의 shape 동일 여부: 일치")

results["loading"] = {"pandas_sec": round(pandas_sec, 3), "polars_sec": round(polars_sec, 3),
                      "speedup": round(pandas_sec / polars_sec, 1), "shape": list(df_pd.shape)}

# ── 2. 기본 EDA (원본) ──────────────────────────────────────
print()
print("=" * 60)
print("2. 기본 EDA (원본 데이터)")
print("=" * 60)
print("\n[컬럼별 dtype]")
print(df_pd.dtypes)
print("\n[결측치 개수]")
na_counts = df_pd.isna().sum()
print(na_counts[na_counts > 0])
dup_count = int(df_pd.duplicated().sum())
print(f"\n[중복 행 개수] {dup_count:,}")
print("\n[수치형 기술통계]")
print(df_pd.describe())
print("\n[타깃 분포 (income)]")
print(df_pd["income"].value_counts())

results["eda_raw"] = {
    "rows": len(df_pd), "cols": df_pd.shape[1],
    "na_counts": {k: int(v) for k, v in na_counts[na_counts > 0].items()},
    "duplicates": dup_count,
    "target_dist": df_pd["income"].value_counts().to_dict(),
}

# ── 3. 결측치·중복 처리 ─────────────────────────────────────
# 처리 기준:
#  - 중복 행 제거
#  - 결측치가 있는 행 제거 (전체의 약 7% → 삭제해도 학습에 충분한 양 유지)
#  - education은 education-num과 중복 정보이므로 제거
#  - fnlwgt(설문 가중치)는 개인 특성이 아니므로 예측 변수에서 제외
before = len(df_pd)
df = df_pd.drop_duplicates().dropna()
df = df.drop(columns=["education", "fnlwgt"])

# 타깃 변수: income이 '>50K'이면 1, 아니면 0인 이진 변수를 만든다.
df["income_over_50k"] = (df["income"] == ">50K").astype(int)
after = len(df)

print()
print("=" * 60)
print("3. 결측치·중복 처리 결과")
print("=" * 60)
print(f"처리 전 행 수 : {before:,}")
print(f"처리 후 행 수 : {after:,}  (제거 {before - after:,}행, {100*(before-after)/before:.1f}%)")
print(f"타깃 비율 (>50K): {df['income_over_50k'].mean():.1%}")

results["cleaning"] = {"before": before, "after": after,
                       "removed_pct": round(100 * (before - after) / before, 1),
                       "positive_rate": round(float(df["income_over_50k"].mean()), 3)}

# ── 4. 정제 데이터 저장 ─────────────────────────────────────
PROCESSED.parent.mkdir(exist_ok=True)
df.to_parquet(PROCESSED, index=False)
print(f"\n정제 데이터 저장 완료: {PROCESSED}")

with open(OUTPUT / "results_01_data_prep.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"EDA 요약 저장 완료: {OUTPUT / 'results_01_data_prep.json'}")
