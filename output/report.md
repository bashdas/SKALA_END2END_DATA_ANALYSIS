# Adult Census Income 분석 리포트

_자동 생성: 2026-08-05 20:13:35_

이 문서는 `python main.py` 실행 결과를 바탕으로 `src/report.py` 가 자동 생성한다. 직접 수정하면 다음 실행에서 덮어쓰인다.

---

## 1. 개요

UCI Adult Census Income 데이터로 연 소득이 50K를 넘는지 예측하는 이진 분류 문제를 분석했다.

- 정제 후 데이터 규모: **32,537행 × 19열**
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

| 라이브러리 | 로딩 시간 | shape |
| --- | --- | --- |
| Pandas | 0.0499초 | (32561, 15) |
| Polars | 0.0716초 | (32561, 15) |

- 행·열 수 일치 (`shape_match=True`)
- 속도 배수(Pandas 시간 ÷ Polars 시간): 0.7 — 이번 실행에서는 Polars가 오히려 느림 (배수 0.7)
- 약 4MB 규모에서는 두 라이브러리의 체감 차이가 크지 않다.

### 정제 결과

원본 표기를 정리하고 결측 토큰과 중복을 처리했다.

1. 컬럼명을 snake_case로 통일
2. 문자열 양쪽 공백 제거
3. `?` 토큰을 결측치(NaN)로 변환
4. 중복 행 제거
5. `income`을 0/1 이진값으로 인코딩

정제 후 데이터는 **32,537행 × 19열**이다.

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

### income과의 상관계수 (절댓값 큰 순)

| 변수 | 상관계수 |
| --- | --- |
| education_num | +0.3353 |
| has_capital_gain | +0.2661 |
| age | +0.2340 |
| hours_per_week | +0.2297 |
| capital_gain | +0.2233 |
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

> 통계 결과는 변수 사이의 연관성만 보여주며, 한 변수가 다른 변수의 원인이라는 뜻은 아니다.

---

## 5. 모델 비교

모든 조합은 동일한 테스트 데이터(원본 클래스 비율 유지)로 평가했다.

| 조합 | Accuracy | Precision | Recall | F1 | PR-AUC | 학습 표본 | 언더샘플링 | 비고 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_full + logistic_regression | 0.8565 | 0.7405 | 0.6224 | 0.6764 | 0.7799 | 26,029 | - |  |
| **B_no_sensitive + logistic_regression** | 0.8546 | 0.7374 | 0.6161 | 0.6713 | 0.7799 | 26,029 | - | 저장됨 |
| B_no_sensitive + logistic_regression_balanced | 0.8087 | 0.5683 | 0.8571 | 0.6834 | 0.7775 | 26,029 | - |  |
| B_no_sensitive + logistic_regression + undersample | 0.8027 | 0.5582 | 0.8680 | 0.6795 | 0.7729 | 12,542 | O |  |
| B_no_sensitive + random_forest | 0.8723 | 0.7918 | 0.6378 | 0.7065 | 0.8235 | 26,029 | - |  |
| B_no_sensitive + random_forest + undersample | 0.8082 | 0.5645 | 0.8929 | 0.6917 | 0.8113 | 12,542 | O |  |
| C_engineered + logistic_regression | 0.8580 | 0.7454 | 0.6237 | 0.6792 | 0.7886 | 26,029 | - |  |

대표 저장 모델은 **B_no_sensitive + logistic_regression** 이며 `adult_income_pipeline.joblib` 으로 저장했다. 성능 기준 자동 선택은 특정 지표를 미리 고정하는 셈이므로, 최종 모델 선정은 활용 사례와 핵심 지표를 정한 뒤 결정한다.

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
