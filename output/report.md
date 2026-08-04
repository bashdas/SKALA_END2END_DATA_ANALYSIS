# [Day 2] 종합실습 보고서 — Adult Census Income 분석

- **팀**: 판교 1반 3조
- **생성 일시**: 2026-08-04 18:49 (이 문서는 `src/05_report.py`로 자동 생성됨)
- **데이터**: UCI Adult Census Income (32,561행 × 15컬럼)
- **목표**: 소득이 50K를 초과하는지 예측하는 이진 분류 (Logistic Regression)

## 1. 데이터 준비

### Pandas vs Polars 로딩 비교
| 항목 | Pandas | Polars |
|---|---|---|
| 로딩 시간 | 0.034초 | 0.029초 |

→ Polars가 약 **1.2배** 빠름. 로딩 결과 shape은 양쪽 모두 (32561, 15)로 동일.

### 결측치·중복 처리
- 결측치: 
- 중복 행: 24건
- 처리: 중복 제거 + 결측 행 삭제 → 32,561행 → **32,537행** (제거율 0.1%)
- 타깃 비율: >50K가 전체의 24.1%

## 2. 시각화
| 종류 | 도구 | 내용 | 파일 |
|---|---|---|---|
| 그룹 비교 | Seaborn (정적) | 소득 구간별 주당 근로시간 박스플롯 | `output/figures/seaborn_hours_by_income.png` |
| 분포 | Plotly (인터랙티브) | 소득 구간별 연령 히스토그램 (오버레이) | `output/figures/plotly_age_by_income.html` |

- 인사이트: 평균 근로시간: >50K 45.5시간 vs <=50K 38.8시간

## 3. 통계 분석

### 타깃(>50K 여부)과의 상관계수
| 변수 | 상관계수 |
|---|---|
| education-num | +0.335 |
| age | +0.234 |
| hours-per-week | +0.230 |
| capital-gain | +0.223 |
| capital-loss | +0.151 |

### t-test: 소득 구간별 주당 근로시간 (Welch's t-test)
- >50K 집단: n=7,839, 평균 45.47시간
- <=50K 집단: n=24,698, 평균 38.84시간
- t-statistic = 45.095, **p-value = 0.000e+00**
- 해석: p-value(0.000e+00)가 유의수준 0.05보다 작으므로 귀무가설을 기각한다. 즉, 고소득(>50K) 집단의 주당 근로시간(평균 45.5시간)은 저소득 집단(평균 38.8시간)과 통계적으로 유의미하게 다르다.

## 4. ML Pipeline (Logistic Regression)
- 구성: ColumnTransformer(StandardScaler + OneHotEncoder) → LogisticRegression, 전체를 `Pipeline` 객체로 묶음
- 데이터 분할: 학습 26,029 / 평가 6,508 (stratify 적용)
- 모델 파일: `output/logreg_income_pipeline.joblib` (joblib, 전처리 포함 Pipeline 전체 저장)

| 지표 | 값 |
|---|---|
| 정확도 (Accuracy) | 0.8559 |
| F1-score | 0.6759 |
| ROC-AUC | 0.9111 |

혼동 행렬 (행: 실제, 열: 예측):

|  | 예측 <=50K | 예측 >50K |
|---|---|---|
| **실제 <=50K** | 4,592 | 348 |
| **실제 >50K** | 590 | 978 |

## 5. 결론 및 개선 방향
- 근로시간·교육수준·자본이득이 고소득과 가장 강하게 연관되며, t-test로 근로시간 차이의 통계적 유의성을 확인함.
- Logistic Regression 단일 모델로 정확도 86% 수준 달성. 클래스 불균형(약 3:1)을 고려하면 F1 개선 여지가 있음.
- 개선 아이디어: class_weight 조정, 트리 계열 모델(RandomForest/GBM) 비교, capital-gain 로그 변환, 교차검증 기반 하이퍼파라미터 탐색.
