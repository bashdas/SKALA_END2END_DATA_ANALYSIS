"""
[Day 2] 종합실습 - 5단계: report.md 자동 생성 (Adult Census Income)
- 01~04 단계가 저장한 JSON 결과를 모아 하나의 마크다운 보고서를 자동 생성한다.
- 실행: python src/05_report.py  →  output/report.md
"""
import json
from datetime import datetime
from pathlib import Path

# ── 경로 설정 및 결과 로딩 ──────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

def load(name):
    """단계별 결과 JSON을 읽어 딕셔너리로 반환한다."""
    with open(OUTPUT / name, encoding="utf-8") as f:
        return json.load(f)

r1 = load("results_01_data_prep.json")
r2 = load("results_02_visualization.json")
r3 = load("results_03_statistics.json")
r4 = load("results_04_ml_pipeline.json")

# ── report.md 조립 ──────────────────────────────────────────
tt = r3["ttest"]
cm = r4["confusion_matrix"]
target_corr = "\n".join(f"| {k} | {v:+.3f} |" for k, v in r3["correlation_with_target"].items())

report = f"""# [Day 2] 종합실습 보고서 — Adult Census Income 분석

- **팀**: 판교 1반 3조
- **생성 일시**: {datetime.now().strftime("%Y-%m-%d %H:%M")} (이 문서는 `src/05_report.py`로 자동 생성됨)
- **데이터**: UCI Adult Census Income ({r1["eda_raw"]["rows"]:,}행 × {r1["eda_raw"]["cols"]}컬럼)
- **목표**: 소득이 50K를 초과하는지 예측하는 이진 분류 (Logistic Regression)

## 1. 데이터 준비

### Pandas vs Polars 로딩 비교
| 항목 | Pandas | Polars |
|---|---|---|
| 로딩 시간 | {r1["loading"]["pandas_sec"]}초 | {r1["loading"]["polars_sec"]}초 |

→ Polars가 약 **{r1["loading"]["speedup"]}배** 빠름. 로딩 결과 shape은 양쪽 모두 {tuple(r1["loading"]["shape"])}로 동일.

### 결측치·중복 처리
- 결측치: {", ".join(f"{k} {v:,}건" for k, v in r1["eda_raw"]["na_counts"].items())}
- 중복 행: {r1["eda_raw"]["duplicates"]:,}건
- 처리: 중복 제거 + 결측 행 삭제 → {r1["cleaning"]["before"]:,}행 → **{r1["cleaning"]["after"]:,}행** (제거율 {r1["cleaning"]["removed_pct"]}%)
- 타깃 비율: >50K가 전체의 {r1["cleaning"]["positive_rate"]:.1%}

## 2. 시각화
| 종류 | 도구 | 내용 | 파일 |
|---|---|---|---|
| {r2["seaborn"]["type"]} | Seaborn (정적) | {r2["seaborn"]["desc"]} | `{r2["seaborn"]["file"]}` |
| {r2["plotly"]["type"]} | Plotly (인터랙티브) | {r2["plotly"]["desc"]} | `{r2["plotly"]["file"]}` |

- 인사이트: {r2["seaborn"]["insight"]}

## 3. 통계 분석

### 타깃(>50K 여부)과의 상관계수
| 변수 | 상관계수 |
|---|---|
{target_corr}

### t-test: 소득 구간별 주당 근로시간 (Welch's t-test)
- >50K 집단: n={tt["group_high"]["n"]:,}, 평균 {tt["group_high"]["mean"]}시간
- <=50K 집단: n={tt["group_low"]["n"]:,}, 평균 {tt["group_low"]["mean"]}시간
- t-statistic = {tt["t_stat"]}, **p-value = {tt["p_value"]:.3e}**
- 해석: {tt["interpretation"]}

## 4. ML Pipeline (Logistic Regression)
- 구성: ColumnTransformer(StandardScaler + OneHotEncoder) → LogisticRegression, 전체를 `Pipeline` 객체로 묶음
- 데이터 분할: 학습 {r4["n_train"]:,} / 평가 {r4["n_test"]:,} (stratify 적용)
- 모델 파일: `{r4["model_file"]}` (joblib, 전처리 포함 Pipeline 전체 저장)

| 지표 | 값 |
|---|---|
| 정확도 (Accuracy) | {r4["accuracy"]} |
| F1-score | {r4["f1"]} |
| ROC-AUC | {r4["roc_auc"]} |

혼동 행렬 (행: 실제, 열: 예측):

|  | 예측 <=50K | 예측 >50K |
|---|---|---|
| **실제 <=50K** | {cm[0][0]:,} | {cm[0][1]:,} |
| **실제 >50K** | {cm[1][0]:,} | {cm[1][1]:,} |

## 5. 결론 및 개선 방향
- 근로시간·교육수준·자본이득이 고소득과 가장 강하게 연관되며, t-test로 근로시간 차이의 통계적 유의성을 확인함.
- Logistic Regression 단일 모델로 정확도 {r4["accuracy"]:.0%} 수준 달성. 클래스 불균형(약 3:1)을 고려하면 F1 개선 여지가 있음.
- 개선 아이디어: class_weight 조정, 트리 계열 모델(RandomForest/GBM) 비교, capital-gain 로그 변환, 교차검증 기반 하이퍼파라미터 탐색.
"""

out = OUTPUT / "report.md"
out.write_text(report, encoding="utf-8")
print(f"report.md 자동 생성 완료: {out}")
