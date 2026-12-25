"""Модели, метрики и подбор порога тревоги."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from .config import CAT_FEATURES, CV_SPLITS, NUM_FEATURES, RANDOM_STATE


# ------------------------------------------------------------ препроцессинг
def build_preprocessor() -> ColumnTransformer:
    """Числовые признаки нормируем, категориальные кодируем one-hot."""
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])


def build_models() -> dict[str, Any]:
    """Пять моделей классического ML: от линейной до бустинга."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVM": CalibratedClassifierCV(SVC(), method="sigmoid", cv=3, ensemble=False),
    }


def make_pipeline(clf: Any) -> Pipeline:
    """Модель вместе с препроцессингом: на входе сырые признаки, на выходе класс."""
    return Pipeline([("prep", build_preprocessor()), ("clf", clf)])


# ------------------------------------------------------------------ скоринг
def weapon_scores(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Вероятность класса «оружие» (score от 0 до 1)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    # на случай модели без predict_proba: decision_function -> отрезок [0, 1]
    decision = model.decision_function(X)
    return (decision - decision.min()) / (decision.max() - decision.min() + 1e-9)


def classification_metrics(y_true: Any, y_pred: Any,
                           y_score: Any | None = None) -> dict[str, float]:
    """Стандартный набор метрик бинарной классификации."""
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        result["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return result


def evaluate_model(model: Any, X: pd.DataFrame, y: Any) -> dict[str, float]:
    """Метрики обученной модели на выборке (порог по умолчанию 0.5)."""
    y_pred = model.predict(X)
    y_score = weapon_scores(model, X)
    return classification_metrics(y, y_pred, y_score)


def cross_validate_model(pipe: Pipeline, X: pd.DataFrame, y: Any,
                         n_splits: int = CV_SPLITS,
                         random_state: int = RANDOM_STATE) -> dict[str, float]:
    """Кросс-валидация (StratifiedKFold) на train: надёжнее, чем один eval на 54 строках."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_validate(
        pipe, X, y, cv=cv, scoring=("f1", "accuracy", "roc_auc"), n_jobs=1
    )
    return {
        "cv_f1_mean": float(scores["test_f1"].mean()),
        "cv_f1_std": float(scores["test_f1"].std()),
        "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
        "cv_roc_auc_mean": float(scores["test_roc_auc"].mean()),
    }


def train_models(splits: dict) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Обучает все модели на train и считает метрики на eval + кросс-валидацию."""
    fitted: dict[str, Pipeline] = {}
    rows: dict[str, dict[str, float]] = {}

    for name, clf in build_models().items():
        pipe = make_pipeline(clf)
        pipe.fit(splits["X_train"], splits["y_train"])
        fitted[name] = pipe

        metrics = evaluate_model(pipe, splits["X_eval"], splits["y_eval"])
        metrics.update(
            cross_validate_model(make_pipeline(clone(clf)), splits["X_train"], splits["y_train"])
        )
        rows[name] = metrics

    table = pd.DataFrame(rows).T
    table = table.sort_values("f1", ascending=False)
    return fitted, table


# ------------------------------------------------------------ порог тревоги
def threshold_curve(y_true: Any, y_score: Any,
                    grid: np.ndarray | None = None) -> pd.DataFrame:
    """Качество алертов при разных порогах (сколько отправляем на проверку)."""
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.01), 2)

    rows = []
    for threshold in grid:
        y_pred = (np.asarray(y_score) >= threshold).astype(int)
        metrics = classification_metrics(y_true, y_pred)
        metrics["threshold"] = float(threshold)
        metrics["alert_share"] = float(y_pred.mean())
        rows.append(metrics)
    return pd.DataFrame(rows)[["threshold", "alert_share", "precision", "recall", "f1"]]


def pick_threshold(y_true: Any, y_score: Any, min_recall: float = 0.95) -> dict[str, float]:
    """Подбирает порог алерта по eval.

    * `best_f1` — порог с максимальным F1 (при равенстве берём более высокий,
      чтобы было меньше ложных тревог);
    * `recall_first` — самый высокий порог, при котором recall >= min_recall
      (режим «лучше перебдеть» для важных зон).
    """
    curve = threshold_curve(y_true, y_score)

    best_row = curve.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]

    recall_rows = curve[curve["recall"] >= min_recall]
    if len(recall_rows):
        recall_row = recall_rows.sort_values("threshold", ascending=False).iloc[0]
        recall_threshold = float(recall_row["threshold"])
        recall_precision = float(recall_row["precision"])
    else:
        recall_threshold = float(curve["threshold"].min())
        recall_precision = float(curve.sort_values("threshold").iloc[0]["precision"])

    return {
        "best_f1": float(best_row["threshold"]),
        "best_f1_value": float(best_row["f1"]),
        "best_f1_precision": float(best_row["precision"]),
        "best_f1_recall": float(best_row["recall"]),
        "recall_first": recall_threshold,
        "recall_first_precision": recall_precision,
        "min_recall": float(min_recall),
    }
