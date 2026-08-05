# Adult Census Income — End-to-End 데이터 분석 프로젝트 V2

UCI Adult Census Income 데이터로 **데이터 로딩 → 정제 → 파생변수 → EDA → 통계분석 → 시각화 → 머신러닝 Pipeline 학습·평가·저장**까지 실행하는 프로젝트입니다.

V2는 초기 버전의 구조를 유지하면서 팀원 코드에서 유용했던 기능만 현재 모듈 구조에 이식했습니다. `report.md` 자동 생성과 최종 활용 시나리오 확정은 아직 포함하지 않습니다.

## 실행 방법

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
python -m pytest tests/ -q
```

원본 데이터가 없으면 `data/raw/adult.data`로 자동 다운로드합니다.

## V2에서 추가된 내용

### 파생변수

`src/features.py`에서 다음 네 변수를 생성합니다.

- `age_group`: 연령 구간 — EDA용
- `work_hours_group`: 주당 근로시간 구간 — EDA용
- `has_capital_gain`: 자본이득 발생 여부 — EDA 및 비교 모델용
- `has_capital_loss`: 자본손실 발생 여부 — EDA 및 비교 모델용

연속형 원본 변수와 구간형 변수를 모델에 동시에 넣지 않기 위해 `age_group`, `work_hours_group`은 EDA에만 사용합니다.

### EDA

- 컬럼별 자료형·결측치·결측률·고유값 수를 `data_quality_summary.csv`로 저장
- 근로시간 구간별 표본 수와 고소득 비율 분석
- 소득 집단별 자본이득·자본손실 발생 비율 분석
- 정적 차트 2종 추가

### 통계분석

- 기존 기술통계, Pearson 상관계수, Welch t-test, Cohen's d 유지
- `education × income` 카이제곱 독립성 검정 추가
- 표본 수가 큰 점을 고려해 Cramér's V 효과 크기 함께 계산
- 기술통계와 상관행렬을 CSV로 저장

### 모델 평가 산출물

- 모든 모델의 혼동행렬을 `confusion_matrices.csv`로 저장
- 대표 모델의 테스트 예측값·확률·정오답을 `test_predictions.csv`로 저장
- 파생변수 효과 확인용 `C_engineered` Feature Set 추가

## 모델 비교 계획

모델 수를 과도하게 늘리지 않고 목적이 분명한 5개 조합만 비교합니다.

| 조합 | 확인 목적 |
|---|---|
| `A_full + LogisticRegression` | 민감 변수·조사 가중치를 포함한 기준 |
| `B_no_sensitive + LogisticRegression` | 민감 변수와 `fnlwgt` 제외 영향 |
| `B_no_sensitive + Balanced LogisticRegression` | Precision–Recall 변화 |
| `B_no_sensitive + RandomForest` | 비선형 모델 비교 |
| `C_engineered + LogisticRegression` | 자본활동 파생변수의 추가 효과 |

대표 저장 모델은 기존과 동일하게 `B_no_sensitive + LogisticRegression`입니다. 최종 모델과 핵심 지표는 활용 목적을 정한 뒤 선택합니다.

## 프로젝트 구조

```text
.
├── main.py
├── requirements.txt
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── eda.py
│   ├── statistics.py
│   ├── visualization.py
│   └── modeling.py
├── tests/
└── output/
    ├── images/
    ├── interactive/
    ├── metrics/
    └── models/
```

## 주요 산출물

```text
data/processed/adult_clean.parquet 또는 adult_clean.csv
output/images/*.png
output/interactive/*.html
output/metrics/data_quality_summary.csv
output/metrics/descriptive_statistics.csv
output/metrics/correlation_matrix.csv
output/metrics/work_hours_group_summary.csv
output/metrics/capital_activity_summary.csv
output/metrics/model_metrics.json
output/metrics/model_metrics.csv
output/metrics/confusion_matrices.csv
output/metrics/test_predictions.csv
output/models/adult_income_pipeline.joblib
```

## 해석 주의사항

- 상관관계와 통계적 유의성은 인과관계를 뜻하지 않습니다.
- 큰 표본에서는 작은 차이도 유의하게 나타날 수 있으므로 Cohen's d와 Cramér's V를 함께 봅니다.
- `race`, `sex`는 비교 실험을 위한 민감 변수이며 실제 활용에는 별도 공정성 검토가 필요합니다.
- 파생변수는 해석 및 비교용이며 성능 개선이 확인되지 않으면 최종 모델에서 제외할 수 있습니다.
