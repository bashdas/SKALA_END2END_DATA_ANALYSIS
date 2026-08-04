# Adult Census Income 분석 보고서

생성 시각: 2026-08-04 18:52:39 KST

## 1. 분석 목적과 데이터

UCI Adult Census Income 데이터로 연 소득이 `>50K`인지 예측한다. 원본은 32,561행, 15열이며, 타깃은 `income`이다.

## 2. Pandas와 Polars 로딩 비교

같은 로컬 원본 파일을 두 라이브러리로 직접 읽고 행·열, 결측치, 중복을 비교했다.

|    | 항목                    | 결과          |
|---:|:----------------------|:------------|
|  0 | Pandas shape          | (32561, 15) |
|  1 | Polars shape          | (32561, 15) |
|  2 | Pandas missing cells  | 4262        |
|  3 | Polars missing cells  | 4262        |
|  4 | Pandas duplicate rows | 24          |
|  5 | Polars duplicate rows | 24          |
|  6 | Shapes match          | True        |
|  7 | Missing counts match  | True        |

## 3. 데이터 품질과 전처리

- 중복 행 24개를 제거하여 EDA/학습 데이터의 과대표현을 방지했다.
- EDA용 데이터는 수치형을 중앙값, 범주형을 최빈값으로 대치했다.
- ML은 데이터 누수를 방지하기 위해 train/test 분할 후 `Pipeline` 내부에서 수치형 중앙값·범주형 최빈값 대치를 수행했다.
- 원본 코드에서 `skipinitialspace=True`를 사용하면 ` ?`가 `?`로 읽히므로 두 표현 모두 결측치로 지정했다.

|                |   처리 전 결측치 |   처리 후 결측치 |
|:---------------|-----------:|-----------:|
| age            |          0 |          0 |
| workclass      |       1836 |          0 |
| fnlwgt         |          0 |          0 |
| education      |          0 |          0 |
| education-num  |          0 |          0 |
| marital-status |          0 |          0 |
| occupation     |       1843 |          0 |
| relationship   |          0 |          0 |
| race           |          0 |          0 |
| sex            |          0 |          0 |
| capital-gain   |          0 |          0 |
| capital-loss   |          0 |          0 |
| hours-per-week |          0 |          0 |
| native-country |        582 |          0 |
| income         |          0 |          0 |

정제 후 데이터 크기: 32,537행 × 15열

### 타깃 분포

|    | income   |   count |   ratio |
|---:|:---------|--------:|--------:|
|  0 | <=50K    |   24698 |   0.759 |
|  1 | >50K     |    7839 |   0.241 |

## 4. 시각화

### Seaborn 정적 차트: 소득 그룹별 나이 분포

![Age distribution](outputs/seaborn_age_distribution.png)

### Plotly 인터랙티브 차트: 소득 그룹별 주당 근무시간

[인터랙티브 HTML 열기](outputs/plotly_hours_by_income.html)

## 5. 기술통계와 상관관계

### 수치형 변수 기술통계

|                |   count |       mean |        std |   min |    25% |    50% |    75% |            max |
|:---------------|--------:|-----------:|-----------:|------:|-------:|-------:|-------:|---------------:|
| age            |   32537 |     38.586 |     13.638 |    17 |     28 |     37 |     48 |    90          |
| fnlwgt         |   32537 | 189781     | 105556     | 12285 | 117827 | 178356 | 236993 |     1.4847e+06 |
| education-num  |   32537 |     10.082 |      2.572 |     1 |      9 |     10 |     12 |    16          |
| capital-gain   |   32537 |   1078.44  |   7387.96  |     0 |      0 |      0 |      0 | 99999          |
| capital-loss   |   32537 |     87.368 |    403.102 |     0 |      0 |      0 |      0 |  4356          |
| hours-per-week |   32537 |     40.44  |     12.347 |     1 |     40 |     40 |     45 |    99          |

### 소득 이진 변수와 수치형 변수의 Pearson 상관계수

`income_binary`는 `<=50K=0`, `>50K=1`로 정의했다. 상관은 선형 연관성이지 인과관계를 뜻하지 않는다.

|                |   Pearson r |
|:---------------|------------:|
| education-num  |       0.335 |
| age            |       0.234 |
| hours-per-week |       0.23  |
| capital-gain   |       0.223 |
| capital-loss   |       0.151 |
| fnlwgt         |      -0.01  |

전체 상관행렬은 `outputs/correlation_matrix.csv`에 저장했다.

## 6. 독립표본 t-test

- 검정 변수: `hours-per-week`
- 귀무가설 H0: `<=50K`와 `>50K` 집단의 평균 주당 근무시간이 같다.
- 대립가설 H1: 두 집단의 평균 주당 근무시간이 다르다.
- 방법: Welch 독립표본 t-test (`scipy.stats.ttest_ind`, `equal_var=False`)
- `<=50K`: n=24,698, 평균=38.843
- `>50K`: n=7,839, 평균=45.473
- t-statistic=-45.0950, p-value=< 1e-300 (수치 정밀도 한계)

해석: 계산된 p-value가 부동소수점 표현 한계보다 작아 0.0으로 표시되었다. 이는 p-value가 사실상 매우 작고 0.05보다 작다는 뜻이므로 귀무가설을 기각한다. 즉, 두 소득 집단의 평균 주당 근무시간에는 통계적으로 유의한 차이가 있다. 표본 수가 커서 작은 차이도 유의해질 수 있으므로 평균 차이의 실질적 크기도 함께 확인해야 한다.

## 7. Machine Learning Pipeline

`ColumnTransformer`로 수치형과 범주형 전처리를 나누고, 전체 전처리와 `LogisticRegression`을 하나의 `sklearn.pipeline.Pipeline`으로 묶었다. 타깃 불균형을 고려해 `class_weight='balanced'`를 사용했다.

| 지표 | 값 |
|---|---:|
| Accuracy | 0.8090 |
| Precision (`>50K`) | 0.5684 |
| Recall (`>50K`) | 0.8610 |
| F1 (`>50K`) | 0.6848 |
| ROC-AUC | 0.9099 |

테스트셋 6,508개, 양성 비율 24.09%. Confusion matrix는 `[[TN, FP], [FN, TP]] = [[3915, 1025], [218, 1350]]`이다.

저장 모델: `models/adult_income_pipeline.joblib`

## 8. 결론 및 권고

- Accuracy만 보면 다수 클래스 성능에 가려질 수 있어 F1, Recall, ROC-AUC를 함께 해석한다.
- `fnlwgt`, 자본소득처럼 치우친 수치형 변수는 후속 실험에서 로그 변환 또는 강건한 스케일링을 비교할 수 있다.
- Census 특성에는 `sex`, `race` 같은 민감 정보가 포함되므로 실제 의사결정에 배포하기 전 집단별 오류율과 공정성 검토가 필요하다.
- 본 결과는 관측 데이터의 예측·연관 분석이며 인과관계로 해석하지 않는다.

## 9. 5분 발표 구성

1. **0:00–0:40 문제/데이터** — 32K여 개 Census 행으로 `>50K` 여부를 예측한다고 소개한다.
2. **0:40–1:30 데이터 품질** — Pandas/Polars 결과 일치, 결측치와 중복 처리, 누수 방지 원칙을 설명한다.
3. **1:30–2:20 시각화** — 나이 분포 PNG와 근무시간 Plotly 상자그림에서 그룹 차이를 보여준다.
4. **2:20–3:15 통계** — 기술통계, 상관계수, Welch t-test의 p-value와 해석을 제시한다.
5. **3:15–4:30 ML** — 전처리+모델 Pipeline, 데이터 분할, Accuracy/F1/ROC-AUC를 설명한다.
6. **4:30–5:00 결론** — 모델 한계, 불균형, 민감 특성의 공정성 점검을 언급한다.

## 10. 재현 방법

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_analysis.py
```
