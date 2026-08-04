# Adult Census Income — End-to-End 데이터 분석 프로젝트 (1차 구현)

UCI Adult Census Income 데이터로 **데이터 로딩 → 정제 → EDA → 통계분석 → 시각화 →
머신러닝 Pipeline 학습·평가·저장**까지 전체 흐름을 한 번에 실행하는 프로젝트입니다.

이번 1차 구현의 목표는 "완성된 분석 보고서"가 아니라 **파이프라인이 처음부터 끝까지
오류 없이 도는 것**입니다. `report.md` 자동 생성, 핵심 지표 확정, 임계값 튜닝은
2차 단계 과제입니다.

## 실행 방법

```bash
# 1) 가상환경 활성화
source .venv/bin/activate

# 2) 패키지 설치 (최초 1회)
pip install -r requirements.txt

# 3) 전체 파이프라인 실행
python main.py

# 4) 테스트 실행 (선택)
python -m pytest tests/ -q
```

데이터는 `data/raw/adult.data`가 없을 때만 UCI 저장소에서 내려받고,
이후 실행부터는 로컬 파일을 사용합니다. 전체 실행에 약 5초 걸립니다.

## 실행 흐름 (main.py)

| 단계 | 내용 | 담당 모듈 |
|---|---|---|
| 1 | 출력 폴더 생성 | `src/config.py` |
| 2 | 데이터 다운로드 / 로컬 로드 | `src/data_loader.py` |
| 3 | Pandas · Polars 로딩 비교 | `src/data_loader.py` |
| 4 | 데이터 정제 | `src/preprocessing.py` |
| 5 | 정제 데이터 parquet 저장 | `src/preprocessing.py` |
| 6 | EDA 출력 | `src/eda.py` |
| 7 | 기술통계 · 상관분석 · t-test | `src/statistics.py` |
| 8 | Seaborn PNG 5종 저장 | `src/visualization.py` |
| 9 | Plotly HTML 2종 저장 | `src/visualization.py` |
| 10~12 | 데이터 분할 · Pipeline 학습 · 평가 | `src/modeling.py` |
| 13 | 평가 지표 JSON/CSV 저장 | `src/modeling.py` |
| 14 | joblib 모델 저장 | `src/modeling.py` |
| 15 | 모델 재로딩 및 예측 확인 | `src/modeling.py` |

## 산출물

```
data/processed/adult_clean.parquet          정제 데이터
output/images/*.png                         Seaborn 정적 차트 5종
output/interactive/*.html                   Plotly 인터랙티브 차트 2종
output/metrics/model_metrics.json|csv       모델 6종 평가 지표
output/models/adult_income_pipeline.joblib  전처리 + 모델 전체 Pipeline
output/run.log                              실행 로그
```

## 설계 메모

**결측치는 Pipeline 안에서 처리합니다.** `?`를 NaN으로 바꾸는 것까지만
정제 단계에서 하고, 실제 대치는 `SimpleImputer`(수치형 median / 범주형 most_frequent)로
Pipeline 안에서 수행합니다. 그래야 학습 데이터의 통계값이 테스트 데이터로 새지 않고,
저장한 모델이 원본 형태의 입력을 그대로 받을 수 있습니다.

**Feature Set은 두 가지를 비교합니다** (`src/config.py`).

- `A_full` — `fnlwgt`, `race`, `sex` 포함
- `B_no_sensitive` — 민감 변수(`race`, `sex`)와 조사 가중치(`fnlwgt`) 제외 → **기본 모델**

`education`(문자열)과 `education_num`(숫자)은 같은 정보의 다른 표현이라
**양쪽 모두에서 `education`을 빼고 `education_num`만** 사용합니다.

**모델은 3종을 학습합니다**: `LogisticRegression`,
`LogisticRegression(class_weight="balanced")`, `RandomForestClassifier`.
SMOTE 등 인위적 불균형 처리는 쓰지 않았습니다 — 먼저 클래스 비율과 기본 성능을
확인하는 것이 순서이기 때문입니다.

**joblib으로 저장하는 것은 `B_no_sensitive + logistic_regression` 조합입니다.**
성능이 가장 좋은 모델을 자동으로 고르지 않은 이유는, 그러려면 "무엇이 가장 좋은가"의
기준 지표를 지금 고정해야 하는데 그 결정은 2차 단계로 미뤄두었기 때문입니다.
모든 조합의 지표는 `model_metrics.json`에 남아 있습니다.

## 주의

- 상관계수와 t-test 결과는 **연관성**이지 인과관계가 아닙니다.
- 표본이 3만 건이 넘어 아주 작은 차이도 p-value가 유의하게 나옵니다.
  평균 차이와 효과 크기(Cohen's d)를 함께 봐야 합니다.
- `race`, `sex`는 민감 변수입니다. `A_full` 모델은 비교 목적일 뿐이며,
  실제 활용 시에는 공정성 검토가 별도로 필요합니다.
- Plotly HTML은 오프라인에서도 열리도록 plotly.js를 파일에 포함해
  개당 약 4.8MB입니다. 용량을 줄이려면 `src/visualization.py`의
  `include_plotlyjs=True`를 `"cdn"`으로 바꾸세요 (인터넷 연결 필요).

## 2차 단계 예정

활용 사례 확정 → 핵심 지표 선정 → 임계값 조정 → 리팩토링 → `report.md` 자동 생성
