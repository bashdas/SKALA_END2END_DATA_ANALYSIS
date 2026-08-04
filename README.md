# Adult Census Income End-to-End Analysis

채점 기준에 맞춰 데이터 준비, EDA, 시각화, 통계 분석, ML Pipeline, 모델 저장,
Markdown 보고서 자동 생성을 한 번에 수행하는 프로젝트입니다.

## 실행

이 환경의 기본 `python3`가 너무 최신일 수 있으므로, 설치 호환성이 좋은 Python 3.11을 권장합니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_analysis.py
```

두 번째 실행부터는 다운로드한 `data/raw/adult.data`를 재사용합니다. 다시 받으려면:

```bash
python run_analysis.py --force-download
```

## 자동 생성 산출물

- `report.md`: 수치와 표가 자동 삽입된 제출용 보고서 및 5분 발표 순서
- `models/adult_income_pipeline.joblib`: 전처리와 분류기가 함께 저장된 모델
- `outputs/seaborn_age_distribution.png`: Seaborn 정적 차트
- `outputs/plotly_hours_by_income.html`: Plotly 인터랙티브 차트
- `outputs/descriptive_statistics.csv`: 평균·표준편차·분위수
- `outputs/correlation_matrix.csv`: Pearson 상관행렬
- `outputs/model_metrics.json`: Accuracy, Precision, Recall, F1, ROC-AUC 등
- `outputs/test_predictions.csv`: 테스트셋 예측과 양성 확률

## 전처리 선택 이유

- 원본의 `?`를 결측치로 변환합니다. `skipinitialspace=True` 뒤에는 ` ?`가 `?`로 바뀌므로 두 표현을 모두 고려합니다.
- 완전히 같은 행은 과대표현을 막기 위해 제거합니다.
- 수치형 결측치는 이상치에 비교적 강한 중앙값, 범주형은 최빈값으로 대치합니다.
- ML 대치는 반드시 학습/평가 분할 뒤 Pipeline 내부에서 수행하여 데이터 누수를 막습니다.
- 범주형은 One-Hot Encoding하고, 처음 보는 범주는 오류 없이 무시하도록 설정합니다.
- 소득 클래스 불균형을 고려해 로지스틱 회귀에 `class_weight="balanced"`를 적용합니다.

## 저장 모델 사용 예

```python
import joblib
import pandas as pd

model = joblib.load("models/adult_income_pipeline.joblib")
new_people = pd.DataFrame([{  # income을 제외한 14개 입력 열이 필요합니다.
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}])

predicted_class = model.predict(new_people)[0]  # 0: <=50K, 1: >50K
positive_probability = model.predict_proba(new_people)[0, 1]
print(predicted_class, positive_probability)
```
