# Adult Census Income — End-to-End 데이터 분석 프로젝트

UCI Adult Census Income 데이터로 **데이터 로딩 → 정제 → 파생변수 → EDA → 통계분석 → 시각화 → 머신러닝 Pipeline 학습·평가·저장 → 리포트 자동 생성**까지 한 번에 실행하는 프로젝트입니다.

`python main.py` 한 번으로 모든 산출물이 재생성되며, 분석 결과 요약 문서(`output/report.md`)도 자동으로 작성됩니다.

## 실행 방법

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
python -m pytest tests/ -q
```

원본 데이터가 없으면 `data/raw/adult.data`로 자동 다운로드합니다.

## 최종 설계

### Feature Set

| Feature Set | 구성 | 용도 |
|---|---|---|
| `A_full` | `education` 제외, `race`·`sex`·`fnlwgt` 포함, 원본 `marital_status` 유지 | 집단 간 소득 격차 설명용 기준선 |
| `B_final` | A에서 `race`·`sex`·`fnlwgt` 제외, `marital_status` 대신 `marital_group` | 실무 활용용 최종 구성 (저장 모델) |

두 Feature Set의 혼인상태 표현이 다른 것은 의도된 설계입니다. 격차를 설명할 때는 원본 7개 범주를 그대로 보여주고, 활용 모델에서는 3개 범주로 축약해 해석을 단순화하고 One-Hot 차원을 줄입니다. 축약에 따른 성능 손실이 거의 없음을 실험으로 확인했습니다.

### 최종 저장 모델

**`B_final` + HistGradientBoosting** (`output/models/adult_income_pipeline.joblib`)

모델 비교 결과 Accuracy·F1·PR-AUC에서 가장 우수해 범용 기본 모델로 저장합니다. 다만 활용 목적에 따라 우선해야 할 지표가 달라지므로, 목적별 권장 모델은 `output/report.md`의 **목적별 모델 선택 가이드** 표로 함께 제시합니다.

부스팅 계열이라 회귀계수가 없으므로, 변수의 방향 해석이 필요할 때는 로지스틱 회귀 조합의 계수를 참고합니다. `A_full + LogisticRegression`은 `race`·`sex`를 포함해 격차 방향까지, `B_final + LogisticRegression`은 저장 모델과 동일한 변수 구성의 방향을 보여줍니다. 즉 예측은 HistGradientBoosting으로 하고 설명은 로지스틱 계수로 참고하는 구성입니다.

### 파생변수

`src/features.py`에서 여섯 개를 생성하며, 모델 투입 여부는 실험 결과로 결정했습니다.

| 파생변수 | 정의 | 상태 |
|---|---|---|
| `marital_group` | `marital_status`를 결혼/이혼·사별/미혼 3범주로 축약 | **모델 채택** (차원 축소·해석) |
| `age_group` | 연령 구간 | EDA 전용 (원본 `age`와 중복 투입 방지) |
| `work_hours_group` | 주당 근로시간 구간 | EDA 전용 (동일 사유) |
| `net_capital` | `capital_gain - capital_loss` | 검증했으나 **모델 미채택** |
| `has_capital_gain` | 자본이득 발생 여부 | 검증했으나 **모델 미채택** (EDA·상관 근거용) |
| `has_capital_loss` | 자본손실 발생 여부 | 검증했으나 **모델 미채택** (EDA·상관 근거용) |

`net_capital`은 원본 자본 변수를 대체하는 안과 병행하는 안을 모두 비교했지만 성능 이득이 없어 최종 구성에서 제외했습니다. 컬럼 자체는 EDA·상관 분석의 근거로 남겨 둡니다.

## 분석 구성

### EDA

- 컬럼별 자료형·결측치·결측률·고유값 수 요약
- 타깃 클래스 분포, 근로시간 구간별·혼인상태 그룹별 고소득 비율
- 소득 집단별 자본이득·자본손실 발생 비율
- **성별·인종별 고소득 비율** (소득 격차 검증)
- Seaborn 정적 차트 8종, Plotly 인터랙티브 차트 2종

### 통계분석

- 기술통계, Pearson 상관계수
- Welch t-test (소득 집단별 근로시간) + Cohen's d
- 카이제곱 독립성 검정 + Cramér's V — `education`, `marital_group`, **`sex`, `race`**

`race`·`sex`는 "공정성 때문에 제외"가 아니라, 격차가 실제로 존재하는지 먼저 검정하고 그 결과를 근거로 삼습니다. 검정은 연관의 유무와 크기만 알려주며 원인을 설명하지 않습니다.

### 모델 비교

역할이 겹치지 않는 6개 조합만 비교합니다.

| 조합 | 확인 목적 |
|---|---|
| `A_full + LogisticRegression` | 민감 변수 포함 시의 격차 설명 기준선 |
| `B_final + LogisticRegression` | 불균형 보정 전 기준 |
| `B_final + Balanced LogisticRegression` | 계수 해석이 필요한 경우의 대안 |
| `B_final + RandomForest` | Precision 중심 후보 |
| `B_final + RandomForest (언더샘플링)` | Recall·F2 최고, 미탐 최소 시나리오 |
| `B_final + HistGradientBoosting` | 종합 성능 최우수 — **최종 저장 모델** |

언더샘플링은 `train_test_split` 이후 학습 데이터에만 적용하며, 테스트셋은 항상 원본 클래스 비율을 유지해 모든 행을 같은 기준으로 비교합니다.

## 프로젝트 구조

```text
.
├── main.py
├── requirements.txt
├── src/
│   ├── config.py          # 경로·상수·Feature Set·로깅
│   ├── data_loader.py     # 다운로드, Pandas/Polars 로딩 비교(5회 중앙값)
│   ├── preprocessing.py   # 정제, 언더샘플링
│   ├── features.py        # 파생변수 생성
│   ├── eda.py             # 탐색적 분석
│   ├── statistics.py      # 기술통계·상관·t-test·카이제곱
│   ├── visualization.py   # Seaborn PNG / Plotly HTML
│   ├── modeling.py        # Pipeline 학습·평가·저장·재검증
│   └── report.py          # report.md 자동 생성
├── tests/
└── output/
    ├── images/
    ├── interactive/
    ├── metrics/
    ├── models/
    ├── report.md
    └── run.log
```

## 주요 산출물

```text
data/processed/adult_clean.parquet 또는 adult_clean.csv
output/report.md
output/images/*.png
output/interactive/*.html
output/metrics/data_quality_summary.csv
output/metrics/descriptive_statistics.csv
output/metrics/correlation_matrix.csv
output/metrics/work_hours_group_summary.csv
output/metrics/capital_activity_summary.csv
output/metrics/marital_group_summary.csv
output/metrics/sex_income_summary.csv
output/metrics/race_income_summary.csv
output/metrics/model_metrics.json
output/metrics/model_metrics.csv
output/metrics/confusion_matrices.csv
output/metrics/test_predictions.csv
output/models/adult_income_pipeline.joblib
output/run.log
```

## 해석 주의사항

- 상관관계와 통계적 유의성은 인과관계를 뜻하지 않습니다.
- 큰 표본에서는 작은 차이도 유의하게 나타날 수 있으므로 Cohen's d와 Cramér's V를 함께 봅니다.
- 로지스틱 회귀 계수는 다른 변수를 통제했을 때의 연관 방향일 뿐이며 인과가 아닙니다.
- `race`·`sex`는 격차 검증을 위해 `A_full`에 포함했으며, 실제 활용 모델(`B_final`)에서는 제외했습니다. 실무 적용에는 별도의 공정성 검토가 필요합니다.
- 언더샘플링 모델은 사전확률이 바뀌어 `predict_proba` 보정이 깨지므로 확률값을 그대로 의사결정에 쓸 수 없습니다.
