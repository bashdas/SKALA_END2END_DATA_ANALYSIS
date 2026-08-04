# [Day 2] 종합실습 — Adult Census Income 분석 (판교 1반 3조)

## 데이터셋
Adult Census Income (UCI Machine Learning Repository, 32,561행 × 15컬럼)

- 출처: https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
- `data/raw/adult.data` 경로에 저장 (git 제외 대상)
- 목표: **income이 50K 초과인지 여부를 예측하는 이진 분류** (Logistic Regression)

## 재현 방법
```bash
pip install -r requirements.txt
python src/01_data_prep.py      # Pandas vs Polars 로딩 비교, 결측치/중복 처리, EDA
python src/02_visualization.py  # Seaborn 정적 + Plotly 인터랙티브 차트
python src/03_statistics.py     # 기술통계, 상관계수, t-test
python src/04_ml_pipeline.py    # Logistic Regression Pipeline 학습/평가, joblib 저장
python src/05_report.py         # report.md 자동 생성
```

## 폴더 구조
```
판교_1반_3조_day2종합실습/
├─ data/raw/            # 원본 데이터 (git 제외)
├─ data/processed/      # 정제 데이터
├─ src/                 # 분석 단계별 스크립트
├─ output/              # report.md, 모델, 지표
│  └─ figures/          # 차트
├─ requirements.txt
└─ README.md
```
