"""
[Day 2] 종합실습 - 4단계: ML Pipeline (Adult Census Income)
- 목표: income이 50K를 초과하는지 예측하는 이진 분류
- 모델: Logistic Regression
- sklearn.pipeline.Pipeline으로 전처리(스케일링+원핫인코딩) + 모델을 하나로 구성
- 평가 지표(정확도·F1 등) 출력, joblib으로 모델 저장
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ── 경로 설정 ────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data" / "processed" / "adult_cleaned.parquet")

# ── 1. 예측 변수(X) / 타깃(y) 분리 ──────────────────────────
# 타깃: income_over_50k (1 = >50K, 0 = <=50K)
# 예측 변수: 타깃과 그 원본 문자열(income)을 제외한 나머지 전부
y = df["income_over_50k"]
X = df.drop(columns=["income", "income_over_50k"])

NUM_COLS = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAT_COLS = [c for c in X.columns if c not in NUM_COLS]
print(f"수치형 변수 {len(NUM_COLS)}개: {NUM_COLS}")
print(f"범주형 변수 {len(CAT_COLS)}개: {CAT_COLS}")

# ── 2. 학습/평가 데이터 분할 ────────────────────────────────
# stratify=y → 두 세트의 클래스 비율(>50K 약 25%)을 동일하게 유지한다.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"학습 {len(X_train):,}행 / 평가 {len(X_test):,}행")

# ── 3. Pipeline 구성 (전처리 + 모델) ────────────────────────
# - 수치형: StandardScaler (로지스틱 회귀는 스케일에 민감)
# - 범주형: OneHotEncoder (handle_unknown="ignore" → 평가 시 새 범주가 나와도 에러 없음)
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), NUM_COLS),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
])
pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])

# ── 4. 학습 및 평가 ─────────────────────────────────────────
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print()
print("=" * 60)
print("평가 결과 (Logistic Regression)")
print("=" * 60)
print(f"정확도(Accuracy) : {acc:.4f}")
print(f"F1-score         : {f1:.4f}")
print(f"ROC-AUC          : {auc:.4f}")
print("\n[혼동 행렬]  (행: 실제, 열: 예측)")
print(confusion_matrix(y_test, y_pred))
print("\n[분류 리포트]")
print(classification_report(y_test, y_pred, target_names=["<=50K", ">50K"]))

# ── 5. 모델 저장 (joblib) ───────────────────────────────────
# 전처리가 포함된 Pipeline 전체를 저장하므로,
# 불러온 뒤 원본 형태의 데이터를 바로 predict에 넣을 수 있다.
model_path = ROOT / "output" / "logreg_income_pipeline.joblib"
joblib.dump(pipeline, model_path)
print(f"모델 저장 완료: {model_path}")

# ── 6. 결과 요약 저장 (report.md 자동 생성용) ───────────────
results = {
    "model": "LogisticRegression (max_iter=1000)",
    "target": "income_over_50k (>50K 여부)",
    "n_train": len(X_train), "n_test": len(X_test),
    "num_features": NUM_COLS, "cat_features": CAT_COLS,
    "accuracy": round(float(acc), 4),
    "f1": round(float(f1), 4),
    "roc_auc": round(float(auc), 4),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    "model_file": str(model_path.relative_to(ROOT)),
}
with open(ROOT / "output" / "results_04_ml_pipeline.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("ML 결과 요약 저장 완료")
