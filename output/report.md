# Adult Census Income 분석 리포트

_자동 생성: 2026-08-06 14:43:56_

이 문서는 `python main.py` 실행 결과를 바탕으로 `src/report.py` 가 자동 생성한다. 직접 수정하면 다음 실행에서 덮어쓰인다.

---

## 1. 개요

UCI Adult Census Income 데이터로 연 소득이 50K를 넘는지 예측하는 이진 분류 문제를 분석했다.

- 정제 후 데이터 규모: **32,537행 × 21열**
- 고소득(>50K) 비율: **24.09%**
- 학습/테스트 분할: test_size=0.2, random_state=42 (stratify 적용)

### 타깃 클래스 분포

| 소득 구간 | 표본 수 | 비율 |
| --- | --- | --- |
| 0 (<=50K) | 24,698 | 75.91% |
| 1 (>50K) | 7,839 | 24.09% |

타깃이 약 75.9 : 24.1 로 불균형하므로, Accuracy만으로 성능을 판단하지 않고 Precision·Recall·F1·PR-AUC를 함께 확인한다.

---

## 2. 데이터 준비

### Pandas / Polars 로딩 비교

| 라이브러리 | 로딩 시간 (반복 측정 중앙값) | shape |
| --- | --- | --- |
| Pandas | 0.0169초 | (32561, 15) |
| Polars | 0.0052초 | (32561, 15) |

- 행·열 수 일치 (`shape_match=True`)
- 속도 배수(Pandas 시간 ÷ Polars 시간): 3.22 — Polars가 Pandas보다 **3.22배 빠름**
- 약 4MB 규모에서는 두 라이브러리의 체감 차이가 크지 않다.

### 정제 결과

원본 표기를 정리하고 결측 토큰과 중복을 처리했다.

1. 컬럼명을 snake_case로 통일
2. 문자열 양쪽 공백 제거
3. `?` 토큰을 결측치(NaN)로 변환
4. 중복 행 제거
5. `income`을 0/1 이진값으로 인코딩

정제 후 데이터는 **32,537행 × 21열**이다.

### 결측치 현황

| 컬럼 | 결측 수 | 결측률 |
| --- | --- | --- |
| workclass | 1,836 | 5.64% |
| occupation | 1,843 | 5.66% |
| native_country | 582 | 1.79% |

결측은 행을 삭제하지 않고 Pipeline 안의 `SimpleImputer`로 처리한다. 대치 기준을 학습 데이터에서만 학습하므로 테스트 정보가 새어 들어가지 않는다.

---

## 3. EDA 요약

### 근로시간 구간별 고소득 비율

| 근로시간 구간 | 표본 수 | 고소득 인원 | 고소득 비율 |
| --- | --- | --- | --- |
| 34시간 이하 | 5,578 | 387 | 6.94% |
| 35-40시간 | 17,383 | 3,597 | 20.69% |
| 41-49시간 | 3,117 | 1,075 | 34.49% |
| 50-59시간 | 3,874 | 1,728 | 44.61% |
| 60시간 이상 | 2,585 | 1,052 | 40.70% |

### 소득 집단별 자본활동 발생률

| 소득 구간 | 표본 수 | 자본이득 발생률 | 자본손실 발생률 |
| --- | --- | --- | --- |
| <=50K | 24,698 | 4.19% | 3.02% |
| >50K | 7,839 | 21.39% | 9.86% |

자본이득·자본손실 금액은 0이 대부분이고 일부 값만 매우 큰 치우친 분포이므로, 금액 평균 대신 0 초과 여부의 비율로 비교했다.

### 혼인상태 그룹별 고소득 비율

| 혼인상태 그룹 | 표본 수 | 고소득 인원 | 고소득 비율 |
| --- | --- | --- | --- |
| married | 15,411 | 6,734 | 43.70% |
| never_married | 10,667 | 491 | 4.60% |
| previously_married | 6,459 | 614 | 9.51% |

원본 marital_status 7개 범주를 결혼·이혼사별·미혼 3개로 축약한 결과다. 축약 후에도 그룹 간 고소득 비율 차이가 뚜렷하면, 모델에서 원본 대신 marital_group 을 써도 정보 손실이 크지 않다고 볼 근거가 된다.

### 성별·인종별 고소득 비율

민감 변수를 모델에서 어떻게 다룰지 정하기 전에, 소득 격차가 성별·인종과 실제로 연관되는지를 데이터로 먼저 확인한다.

| 성별 | 표본 수 | 고소득 인원 | 고소득 비율 |
| --- | --- | --- | --- |
| Female | 10,762 | 1,179 | 10.96% |
| Male | 21,775 | 6,660 | 30.59% |

| 인종 | 표본 수 | 고소득 인원 | 고소득 비율 |
| --- | --- | --- | --- |
| Amer-Indian-Eskimo | 311 | 36 | 11.58% |
| Asian-Pac-Islander | 1,038 | 276 | 26.59% |
| Black | 3,122 | 387 | 12.40% |
| Other | 271 | 25 | 9.23% |
| White | 27,795 | 7,115 | 25.60% |

집단 간 비율 차이는 연관을 보여줄 뿐 원인을 설명하지 않는다. 표본 수가 적은 집단은 비율이 크게 흔들릴 수 있으므로 표본 수와 함께 읽는다.

### 정적 차트 (Seaborn)

**소득 클래스 분포 (전체 데이터, 원본 비율)**

![소득 클래스 분포 (전체 데이터, 원본 비율)](images/01_income_distribution.png)

**소득 클래스별 연령 분포**

![소득 클래스별 연령 분포](images/02_age_by_income.png)

**학력별 고소득(>50K) 비율**

![학력별 고소득(>50K) 비율](images/03_high_income_ratio_by_education.png)

**직업군별 고소득(>50K) 비율**

![직업군별 고소득(>50K) 비율](images/04_high_income_ratio_by_occupation.png)

**수치형 변수 상관 히트맵**

![수치형 변수 상관 히트맵](images/05_correlation_heatmap.png)

**근로시간 구간별 고소득 비율**

![근로시간 구간별 고소득 비율](images/06_high_income_ratio_by_work_hours_group.png)

**소득 집단별 자본활동 발생률**

![소득 집단별 자본활동 발생률](images/07_capital_activity_by_income.png)

### 인터랙티브 차트 (Plotly)

- [education_income_ratio](interactive/education_income_ratio.html) — 브라우저에서 열면 인터랙티브 확인 가능
- [age_group_income_ratio](interactive/age_group_income_ratio.html) — 브라우저에서 열면 인터랙티브 확인 가능

---

## 4. 통계 분석

### 기술통계 (수치형 변수)

| 변수 | 평균 | 표준편차 | 최솟값 | 중앙값 | 최댓값 |
| --- | --- | --- | --- | --- | --- |
| age | 38.59 | 13.64 | 17.00 | 37.00 | 90.00 |
| fnlwgt | 189,780.85 | 105,556.47 | 12,285.00 | 178,356.00 | 1,484,705.00 |
| education_num | 10.08 | 2.57 | 1.00 | 10.00 | 16.00 |
| capital_gain | 1,078.44 | 7,387.96 | 0.00 | 0.00 | 99,999.00 |
| capital_loss | 87.37 | 403.10 | 0.00 | 0.00 | 4,356.00 |
| hours_per_week | 40.44 | 12.35 | 1.00 | 40.00 | 99.00 |
| income | 0.24 | 0.43 | 0.00 | 0.00 | 1.00 |
| has_capital_gain | 0.08 | 0.28 | 0.00 | 0.00 | 1.00 |
| has_capital_loss | 0.05 | 0.21 | 0.00 | 0.00 | 1.00 |
| net_capital | 991.08 | 7,411.67 | -4,356.00 | 0.00 | 99,999.00 |

### income과의 상관계수 (절댓값 큰 순)

| 변수 | 상관계수 |
| --- | --- |
| education_num | +0.3353 |
| has_capital_gain | +0.2661 |
| age | +0.2340 |
| hours_per_week | +0.2297 |
| capital_gain | +0.2233 |
| net_capital | +0.2144 |
| capital_loss | +0.1505 |
| has_capital_loss | +0.1387 |
| fnlwgt | -0.0095 |

상관계수는 선형 연관성만 나타내며 인과관계를 뜻하지 않는다.

### Welch t-test: 소득 집단별 hours_per_week

| 항목 | 값 |
| --- | --- |
| <=50K 평균 | 38.8429 (n=24,698) |
| >50K 평균 | 45.4734 (n=7,839) |
| 평균 차이 (>50K − <=50K) | 6.6305 |
| t 통계량 | 45.095 |
| p-value | < 1e-300 |
| Cohen's d | 0.5518 (중간) |

**해석**: 유의수준 0.05에서 두 소득 집단의 hours_per_week 평균 차이는 통계적으로 유의하다. 평균 차이는 6.6305시간이고 Cohen's d는 0.5518로 효과 크기는 중간 수준이다. 표본이 크면 작은 차이도 유의해질 수 있으므로 p-value와 효과 크기를 함께 본다.

### 카이제곱 검정: education × income

| 항목 | 값 |
| --- | --- |
| 카이제곱 통계량 | 4428.4047 |
| 자유도 | 15 |
| p-value | < 1e-300 |
| Cramér's V | 0.3689 (중간) |
| 최소 기대빈도 | 12.0463 |
| 표본 수 | 32,537 |

**해석**: 유의수준 0.05에서 education과 income은 유의한 연관이 있다. Cramér's V는 0.3689로 연관 강도는 중간 수준이다. 큰 표본에서는 p-value가 매우 작아지므로 연관의 크기는 Cramér's V로 판단한다.

### 카이제곱 검정: marital_group × income

| 항목 | 값 |
| --- | --- |
| 카이제곱 통계량 | 6205.3864 |
| 자유도 | 2 |
| p-value | < 1e-300 |
| Cramér's V | 0.4367 (중간) |
| 최소 기대빈도 | 1556.1392 |
| 표본 수 | 32,537 |

**해석**: 유의수준 0.05에서 marital_group과 income은 유의한 연관이 있다. Cramér's V는 0.4367로 연관 강도는 중간 수준이며, 이는 3개 범주로 축약한 뒤에도 소득과의 연관이 남아 있음을 뜻한다. 모델에서 원본 marital_status 대신 marital_group 을 쓰는 선택의 근거로 사용한다.

### 소득 격차 검증: sex / race × income

소득 격차가 성별·인종과 실제로 연관되는지 검정한다. 공정성을 이유로 변수를 먼저 제외하는 대신, 격차의 존재 여부를 같은 검정 방식으로 확인한 뒤 그 결과를 근거로 삼는다.

**성별 — sex × income**

| 항목 | 값 |
| --- | --- |
| 카이제곱 통계량 | 1516.5397 |
| 자유도 | 1 |
| p-value | < 1e-300 |
| Cramér's V | 0.2159 (약함) |
| 최소 기대빈도 | 2592.8425 |
| 표본 수 | 32,537 |

**해석**: 유의수준 0.05에서 sex과 income은 유의한 연관이 있다. Cramér's V는 0.2159로 연관 강도는 약함 수준이다.

**인종 — race × income**

| 항목 | 값 |
| --- | --- |
| 카이제곱 통계량 | 330.9434 |
| 자유도 | 4 |
| p-value | 2.28e-70 |
| Cramér's V | 0.1009 (약함) |
| 최소 기대빈도 | 65.2909 |
| 표본 수 | 32,537 |

**해석**: 유의수준 0.05에서 race과 income은 유의한 연관이 있다. Cramér's V는 0.1009로 연관 강도는 약함 수준이다.

이 검정은 연관의 유무와 크기만 알려준다. 격차가 왜 생겼는지, 다른 변수(학력·직업·근로시간 등)를 통제해도 남는지는 이 결과만으로 판단할 수 없다.

> 통계 결과는 변수 사이의 연관성만 보여주며, 한 변수가 다른 변수의 원인이라는 뜻은 아니다.

---

## 5. 모델 비교

모든 조합은 동일한 테스트 데이터(원본 클래스 비율 유지)로 평가했다.

| 조합 | Accuracy | Precision | Recall | F1 | PR-AUC | 학습 표본 | 언더샘플링 | 비고 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_full + logistic_regression | 0.8565 | 0.7405 | 0.6224 | 0.6764 | 0.7799 | 26,029 | - |  |
| B_final + logistic_regression | 0.8542 | 0.7372 | 0.6135 | 0.6697 | 0.7795 | 26,029 | - |  |
| B_final + logistic_regression_balanced | 0.8085 | 0.5680 | 0.8578 | 0.6834 | 0.7771 | 26,029 | - |  |
| B_final + random_forest | 0.8720 | 0.7896 | 0.6390 | 0.7064 | 0.8212 | 26,029 | - |  |
| B_final + random_forest + undersample | 0.8092 | 0.5658 | 0.8935 | 0.6929 | 0.8107 | 12,542 | O |  |
| **B_final + hist_gradient_boosting** | 0.8788 | 0.7980 | 0.6652 | 0.7256 | 0.8403 | 26,029 | - | 저장됨 |

최종 저장 모델은 **B_final + hist_gradient_boosting** 이며 `adult_income_pipeline.joblib` 으로 저장했다. 모델 비교 결과 Accuracy·F1·PR-AUC 에서 가장 우수해 범용 기본 모델로 선택했다. 다만 활용 목적에 따라 우선해야 할 지표가 달라지므로, 목적별 권장 모델은 아래 의사결정 표로 함께 제시한다.

이 모델은 부스팅 계열이라 회귀계수가 없다. 변수의 방향 해석이 필요하면 로지스틱 회귀 조합의 계수를 참고한다. `A_full + LogisticRegression` 은 race·sex 를 포함해 격차 방향까지 볼 수 있고, `B_final + LogisticRegression` 은 저장 모델과 동일한 변수 구성이라 해석을 그대로 대응시킬 수 있다. 즉 예측은 HistGradientBoosting 으로 하고, 변수 방향 설명은 로지스틱 계수로 참고한다. 계수는 다른 변수를 통제했을 때의 연관 방향일 뿐 인과가 아니다.

### 목적별 모델 선택 가이드

| 활용 상황 | 우선 지표 | 권장 모델 | 근거(수치) |
| --- | --- | --- | --- |
| 범용·균형 (기본 저장) | F1, PR-AUC | HistGradientBoosting | F1 0.7256 / PR-AUC 0.8403 |
| 실제 대상을 놓치면 안 되는 1차 선별 | Recall | RandomForest + undersample | Recall 0.8935 (Precision 0.5658로 오탐 증가 주의) |
| 오탐 후속비용이 큼 | Precision | RandomForest | Precision 0.7896 |
| 예측 근거 설명이 필요 | 계수 해석 | Balanced Logistic Regression | Recall 0.8578 확보 + 계수 해석 가능 |

목적이 정해지면 그에 맞는 지표·모델을 선택하며, 예측은 최종 판단이 아니라 추가 검토의 보조 지표로 활용한다.

### 클래스 불균형 대응 비교

언더샘플링은 `train_test_split` 이후 **학습 데이터에만** 적용했고, 테스트 데이터는 원본 클래스 비율을 그대로 유지한다. 따라서 위 표의 모든 행은 동일한 기준으로 비교할 수 있다.

- 언더샘플링은 다수 클래스를 무작위로 덜어내므로 데이터가 버려진다. 학습 표본이 26,029행에서 12,542행으로 줄어든다.
- `class_weight='balanced'`는 데이터를 버리지 않고 비슷한 효과를 내므로, 두 방식을 함께 비교해야 한다.
- 언더샘플링 모델은 사전확률이 바뀌어 `predict_proba` 보정이 깨진 상태이므로, 확률값을 그대로 의사결정에 사용하면 안 된다.

**언더샘플링 전후 클래스 균형**

![언더샘플링 전후 클래스 균형](images/08_undersampling_class_balance.png)

---

## 6. 생성 산출물

| 구분 | 경로 (output 기준) |
| --- | --- |
| 평가 지표 (JSON) | metrics/model_metrics.json |
| 평가 지표 (CSV) | metrics/model_metrics.csv |
| 혼동행렬 | metrics/confusion_matrices.csv |
| 테스트 예측 상세 | metrics/test_predictions.csv |
| 저장 모델 | models/adult_income_pipeline.joblib |
| EDA 결과표 | metrics/data_quality_summary.csv |
| EDA 결과표 | metrics/work_hours_group_summary.csv |
| EDA 결과표 | metrics/capital_activity_summary.csv |
| EDA 결과표 | metrics/marital_group_summary.csv |
| EDA 결과표 | metrics/sex_income_summary.csv |
| EDA 결과표 | metrics/race_income_summary.csv |
| 통계 결과표 | metrics/descriptive_statistics.csv |
| 통계 결과표 | metrics/correlation_matrix.csv |
| 정적 차트 | images/01_income_distribution.png |
| 정적 차트 | images/02_age_by_income.png |
| 정적 차트 | images/03_high_income_ratio_by_education.png |
| 정적 차트 | images/04_high_income_ratio_by_occupation.png |
| 정적 차트 | images/05_correlation_heatmap.png |
| 정적 차트 | images/06_high_income_ratio_by_work_hours_group.png |
| 정적 차트 | images/07_capital_activity_by_income.png |
| 정적 차트 | images/08_undersampling_class_balance.png |
| 인터랙티브 차트 | interactive/education_income_ratio.html |
| 인터랙티브 차트 | interactive/age_group_income_ratio.html |

경로는 모두 `output/` 폴더 기준 상대경로다.
