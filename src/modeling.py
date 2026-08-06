"""
==============================================================================
작성자: 판교 1반 3조
작성 목적: 전처리와 분류 모델을 Pipeline으로 결합하고 학습·평가·저장·재검증한다.
작성일: 2026-08-05
과제명(또는 파일명·역할): 머신러닝 Pipeline 학습 및 평가 모듈

[처리 흐름]
1. 모델링에 필요한 의존성과 설정을 불러온다.
2. 전처리기와 분류 모델 생성 함수를 제공한다.
3. 학습·테스트 데이터를 분리하고 모델 조합을 학습한다.
4. 분류 성능과 혼동행렬을 계산한다.
5. 모델별 평가 지표를 JSON과 CSV로 저장한다.
6. 최종 Pipeline을 저장하고 재로딩 결과를 검증한다.
7. 선형 모델의 계수를 참고용으로 추출한다.
8. 혼동행렬과 테스트 예측 상세 결과를 별도 저장한다.

[변경 내역]
- 2026-08-05: 주석 및 독스트링을 프로젝트 표준 형식으로 정리함.
- 2026-08-06: 타켓 컬럼 불균명 파악 후 랜덤 언더샘플링 적용 기능을 추가함.
- 2026-08-06: HistGradientBoosting 모델과 dense 입력 전처리 분기를 추가함.
- 2026-08-06: 제출본 정리. 저장 Pipeline 관련 표현을 '최종'으로 통일함.
==============================================================================
"""

# -----------------------------------------------------------------------------
# 1. 모델링 의존성 및 설정
# -----------------------------------------------------------------------------
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CONFUSION_MATRICES_CSV_PATH,
    FEATURE_SETS,
    METRICS_CSV_PATH,
    METRICS_JSON_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_PREDICTIONS_CSV_PATH,
    ROUND_DIGITS,
    TARGET_COLUMN,
    TEST_SIZE,
    UNDERSAMPLE_RATIO,
)
from src.preprocessing import undersample_majority

logger = logging.getLogger(__name__)

# HistGradientBoostingClassifier 는 sparse 입력을 받지 못한다.
# One-Hot 결과는 기본적으로 sparse 이므로, 이 모델에만 dense 출력 전처리기를 붙인다.
DENSE_INPUT_MODELS: frozenset[str] = frozenset({"hist_gradient_boosting"})


# -----------------------------------------------------------------------------
# 2. 전처리기 및 분류 모델 생성
# -----------------------------------------------------------------------------
def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    dense_output: bool = False,
) -> ColumnTransformer:
    """수치형 / 범주형 전처리를 묶은 ColumnTransformer 를 만든다.

    수치형: 중앙값 대치 -> 표준화
    범주형: 최빈값 대치 -> One-Hot 인코딩 (처음 보는 범주는 무시)

    Args:
        numeric_features: 수치형 컬럼 목록.
        categorical_features: 범주형 컬럼 목록.
        dense_output: True 면 결과를 항상 밀집 배열로 반환한다.
            sparse 입력을 지원하지 않는 모델(HistGradientBoosting)에만 사용한다.

    Returns:
        설정된 ColumnTransformer.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        # sparse_threshold=0.0 이면 결과를 항상 밀집 배열로 반환한다.
        # 기본값(0.3)은 One-Hot 비중이 높을 때 sparse 를 그대로 유지한다.
        sparse_threshold=0.0 if dense_output else 0.3,
    )


def build_model(name: str) -> Any:
    """이름으로 분류 모델 객체를 만든다.

    Args:
        name: 'logistic_regression' | 'logistic_regression_balanced'
              | 'random_forest' | 'hist_gradient_boosting'

    Returns:
        sklearn 분류기 객체.

    Raises:
        ValueError: 지원하지 않는 이름인 경우.
    """
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if name == "logistic_regression_balanced":
        return LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    # 부스팅 계열 비교용. 기본 하이퍼파라미터를 그대로 써서 튜닝 없이 계열 차이만 본다.
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    raise ValueError(f"지원하지 않는 모델 이름입니다: {name}")


def build_pipeline(
    numeric_features: list[str], categorical_features: list[str], model_name: str
) -> Pipeline:
    """전처리기와 모델을 하나로 묶은 Pipeline 을 만든다.

    sparse 입력을 지원하지 않는 모델에는 dense 출력 전처리기를 연결한다.
    """
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features,
                    categorical_features,
                    dense_output=model_name in DENSE_INPUT_MODELS,
                ),
            ),
            ("model", build_model(model_name)),
        ]
    )


# -----------------------------------------------------------------------------
# 3. 데이터 분할 및 모델 학습
# -----------------------------------------------------------------------------
def split_data(
    df: pd.DataFrame, feature_set_name: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Feature Set 을 골라 학습/테스트 데이터로 분리한다.

    클래스 불균형을 고려해 stratify=y 로 분할한다.

    Args:
        df: 정제된 DataFrame.
        feature_set_name: config.FEATURE_SETS 의 키.

    Returns:
        (X_train, X_test, y_train, y_test)
    """
    features = FEATURE_SETS[feature_set_name]
    columns = features["numeric"] + features["categorical"]

    X = df[columns]
    y = df[TARGET_COLUMN]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )


# -----------------------------------------------------------------------------
# 4. 모델 성능 평가
# -----------------------------------------------------------------------------
def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    label: str,
    verbose: bool = True,
) -> dict[str, Any]:
    """학습된 Pipeline 의 성능 지표를 계산한다.

    Args:
        pipeline: 학습이 끝난 Pipeline.
        X_test: 테스트 피처.
        y_test: 테스트 정답.
        label: 결과 표시용 이름.
        verbose: 상세 출력 여부.

    Returns:
        분류 지표, 혼동행렬, 테스트 표본 수를 담은 딕셔너리이다.
    """
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # labels 를 명시하지 않으면 등장한 클래스만으로 행렬이 만들어져,
    # 한 클래스만 나타나는 입력에서 1x1 행렬이 되어 ravel 언패킹이 실패한다.
    # 이진 분류 라벨을 고정해 항상 2x2 를 보장한다.
    # (양쪽 클래스가 모두 있는 정상 실행에서는 결과가 동일하다.)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics: dict[str, Any] = {
        "label": label,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), ROUND_DIGITS),
        "precision": round(
            float(precision_score(y_test, y_pred, zero_division=0)), ROUND_DIGITS
        ),
        "recall": round(
            float(recall_score(y_test, y_pred, zero_division=0)), ROUND_DIGITS
        ),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), ROUND_DIGITS),
        # F2 는 필수 목표가 아니라 참고용 지표로만 계산한다.
        "f2_reference_only": round(
            float(fbeta_score(y_test, y_pred, beta=2, zero_division=0)), ROUND_DIGITS
        ),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), ROUND_DIGITS),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), ROUND_DIGITS),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "n_test": int(len(y_test)),
    }

    if verbose:
        print(f"\n  [{label}]")
        print(
            f"    Accuracy {metrics['accuracy']:.4f} | "
            f"Precision {metrics['precision']:.4f} | "
            f"Recall {metrics['recall']:.4f} | "
            f"F1 {metrics['f1']:.4f}"
        )
        print(
            f"    ROC-AUC {metrics['roc_auc']:.4f} | "
            f"PR-AUC {metrics['pr_auc']:.4f} | "
            f"F2(참고용) {metrics['f2_reference_only']:.4f}"
        )
        print("    Confusion Matrix (행=실제, 열=예측):")
        print(f"      실제 <=50K : TN={tn:>5}  FP={fp:>5}")
        print(f"      실제  >50K : FN={fn:>5}  TP={tp:>5}")
        print("    classification_report:")
        report = classification_report(
            y_test, y_pred, target_names=["<=50K (0)", ">50K (1)"], digits=4
        )
        print("      " + report.replace("\n", "\n      "))

    return metrics


def train_and_evaluate(
    df: pd.DataFrame,
    feature_set_name: str,
    model_name: str,
    undersample: bool = False,
    undersample_ratio: float = UNDERSAMPLE_RATIO,
    verbose: bool = True,
) -> tuple[Pipeline, dict[str, Any], tuple[pd.DataFrame, pd.Series]]:
    """지정한 Feature Set / 모델 조합을 학습하고 평가한다.

    언더샘플링은 분할 이후 학습 데이터에만 적용한다.
    테스트 데이터는 항상 원본 클래스 비율(고소득 24.09%)을 유지하므로,
    언더샘플링 여부와 무관하게 모든 조합의 지표를 같은 기준으로 비교할 수 있다.

    Args:
        df: 정제된 DataFrame.
        feature_set_name: config.FEATURE_SETS 의 키.
        model_name: build_model 이 지원하는 모델 이름.
        undersample: 학습 데이터에 다수 클래스 언더샘플링을 적용할지 여부.
        undersample_ratio: 남길 (다수 클래스 / 소수 클래스) 비율. 1.0이면 1:1.
        verbose: 상세 출력 여부.

    Returns:
        (학습된 Pipeline, 지표 딕셔너리, (X_test, y_test))
    """
    features = FEATURE_SETS[feature_set_name]
    X_train, X_test, y_train, y_test = split_data(df, feature_set_name)

    label = f"{feature_set_name} + {model_name}"
    if undersample:
        label = f"{label} + undersample"
        if verbose:
            print(f"\n  [{label}] 학습 데이터 언더샘플링")
        # 테스트 데이터에는 적용하지 않으므로 평가 기준 분포는 그대로 유지된다.
        X_train, y_train = undersample_majority(
            X_train, y_train, ratio=undersample_ratio, verbose=verbose
        )

    pipeline = build_pipeline(features["numeric"], features["categorical"], model_name)
    pipeline.fit(X_train, y_train)

    metrics = evaluate_model(pipeline, X_test, y_test, label, verbose=verbose)
    metrics["feature_set"] = feature_set_name
    metrics["model"] = model_name
    metrics["undersample"] = bool(undersample)
    metrics["undersample_ratio"] = float(undersample_ratio) if undersample else None
    metrics["n_features_used"] = len(features["numeric"]) + len(features["categorical"])
    metrics["n_train"] = int(len(X_train))

    logger.info("학습/평가 완료: %s (F1=%.4f)", label, metrics["f1"])
    return pipeline, metrics, (X_test, y_test)


# -----------------------------------------------------------------------------
# 5. 평가 지표 저장
# -----------------------------------------------------------------------------
def save_metrics(
    all_metrics: list[dict[str, Any]],
    json_path: Path = METRICS_JSON_PATH,
    csv_path: Path = METRICS_CSV_PATH,
    extra: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """평가 지표를 JSON 과 CSV 두 형식으로 저장한다.

    Args:
        all_metrics: 모델별 지표 딕셔너리 목록.
        json_path: JSON 저장 경로.
        csv_path: CSV 저장 경로.
        extra: 함께 남길 부가 정보 (데이터 정보, 통계 결과 등).

    Returns:
        (json_path, csv_path)
    """
    json_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"models": all_metrics}
    if extra:
        payload.update(extra)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    # JSON의 중첩 혼동행렬을 평탄화하여 모델 간 지표를 스프레드시트에서도 비교할 수 있게 한다.
    flat_rows = []
    for m in all_metrics:
        row = {k: v for k, v in m.items() if k != "confusion_matrix"}
        row.update(
            {f"cm_{k}": v for k, v in m.get("confusion_matrix", {}).items()}
        )
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)

    logger.info("평가 지표 저장: %s, %s", json_path, csv_path)
    return json_path, csv_path


# -----------------------------------------------------------------------------
# 6. Pipeline 저장 및 재검증
# -----------------------------------------------------------------------------
def save_pipeline(pipeline: Pipeline, path: Path = MODEL_PATH) -> Path:
    """전처리기 + 모델이 포함된 Pipeline 전체를 joblib 으로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    size_mb = path.stat().st_size / 1024**2
    logger.info("모델 저장: %s (%.2f MB)", path, size_mb)
    print(f"  저장 경로 : {path}  ({size_mb:.2f} MB)")
    return path


def verify_saved_pipeline(
    path: Path, X_test: pd.DataFrame, y_test: pd.Series, n_samples: int = 5
) -> bool:
    """저장한 모델을 다시 불러와 predict 가 정상 동작하는지 확인한다.

    Args:
        path: joblib 파일 경로.
        X_test: 테스트 피처.
        y_test: 테스트 정답.
        n_samples: 확인에 사용할 샘플 수.

    Returns:
        True - 저장 Pipeline을 불러와 전체 테스트 예측까지 성공한 경우이다.
        False - 파일 로딩 또는 예측 과정에서 예외가 발생한 경우이다.
    """
    try:
        loaded: Pipeline = joblib.load(path)
        sample_X = X_test.head(n_samples)
        sample_y = y_test.head(n_samples)

        predictions = loaded.predict(sample_X)
        probabilities = loaded.predict_proba(sample_X)[:, 1]

        print(f"  모델 재로딩 성공 : {path.name}")
        print(f"  샘플 {n_samples}건 예측 결과:")
        print("    idx | 실제 | 예측 | P(>50K)")
        for i, (idx, actual, pred, proba) in enumerate(
            zip(sample_X.index, sample_y, predictions, probabilities)
        ):
            mark = "O" if actual == pred else "X"
            print(f"    {idx:>6} |  {actual}   |  {pred}   | {proba:.4f}  {mark}")

        # 샘플 출력만 성공하고 전체 입력에서 실패하는 상황을 막기 위해 전체 테스트셋도 검증한다.
        full_pred = loaded.predict(X_test)
        assert len(full_pred) == len(X_test)
        print(f"  전체 테스트셋({len(X_test):,}건) 예측도 정상 동작")
        logger.info("모델 재로딩 및 예측 검증 성공")
        return True
    except Exception as exc:
        logger.exception("모델 재로딩/예측 실패: %s", exc)
        print(f"  [실패] 모델 재로딩 또는 예측 중 오류: {exc}")
        return False


# -----------------------------------------------------------------------------
# 7. 선형 모델 계수 확인
# -----------------------------------------------------------------------------
def get_top_coefficients(pipeline: Pipeline, top_n: int = 10) -> pd.DataFrame | None:
    """LogisticRegression 계수 상위 항목을 뽑아 참고용으로 보여준다.

    SHAP 같은 고급 도구는 이번 단계에서 쓰지 않고, 계수 부호만 간단히 확인한다.

    Args:
        pipeline: 학습된 Pipeline.
        top_n: 양/음 방향 각각 상위 몇 개를 볼지.

    Returns:
        계수 DataFrame. 선형 모델이 아니면 None.
    """
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return None

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefs = pd.DataFrame(
        {"feature": feature_names, "coefficient": model.coef_[0]}
    ).sort_values("coefficient", ascending=False)

    # 피처 수가 2*top_n 보다 적으면 head 와 tail 이 겹쳐 같은 행이 두 번 들어간다.
    # 원본 인덱스는 고유하므로 중복 인덱스를 제거해 방어한다.
    # (피처가 충분한 정상 케이스에서는 겹치는 행이 없어 결과가 달라지지 않는다.)
    top = pd.concat([coefs.head(top_n), coefs.tail(top_n)])
    top = top[~top.index.duplicated(keep="first")]
    top["coefficient"] = top["coefficient"].round(ROUND_DIGITS)
    return top.reset_index(drop=True)

# -----------------------------------------------------------------------------
# 8. 상세 예측 결과 저장
# -----------------------------------------------------------------------------
def save_confusion_matrices(
    all_metrics: list[dict[str, Any]],
    path: Path = CONFUSION_MATRICES_CSV_PATH,
) -> Path:
    """모든 모델 조합의 혼동행렬을 비교 가능한 단일 CSV로 저장한다.

    Returns:
        실제로 저장된 혼동행렬 CSV 파일 경로이다.
    """
    rows: list[dict[str, Any]] = []
    for metrics in all_metrics:
        cm = metrics.get("confusion_matrix", {})
        rows.append(
            {
                "label": metrics.get("label"),
                "feature_set": metrics.get("feature_set"),
                "model": metrics.get("model"),
                "true_negative": cm.get("true_negative"),
                "false_positive": cm.get("false_positive"),
                "false_negative": cm.get("false_negative"),
                "true_positive": cm.get("true_positive"),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("혼동행렬 저장: %s", path)
    return path


def save_test_predictions(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    path: Path = TEST_PREDICTIONS_CSV_PATH,
) -> Path:
    """최종 모델의 테스트 예측값, 확률, 정오답을 행 단위 CSV로 저장한다.

    오분류 사례와 임계값 변화 영향을 후속 분석할 수 있도록 원본 인덱스를 함께 남긴다.

    Returns:
        실제로 저장된 테스트 예측 상세 CSV 파일 경로이다.
    """
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    results = pd.DataFrame(
        {
            "row_index": X_test.index,
            "actual": y_test.to_numpy(),
            "predicted": y_pred,
            "probability_high_income": y_proba,
            "is_correct": y_test.to_numpy() == y_pred,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("테스트 예측 결과 저장: %s", path)
    return path

