"""Сохранение и загрузка артефактов проекта.

Одни и те же файлы пишет и ноутбук, и скрипт train_model.py,
а читает веб-приложение (Streamlit) — поэтому «модель» и «результаты» в приложении
всегда соответствуют тому, что было обучено.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .config import ARTIFACTS_DIR, CAT_FEATURES, FEATURES, NUM_FEATURES, RANDOM_STATE, TARGET
from .modeling import weapon_scores

MODEL_FILE = "model_weapon_detection.joblib"
METRICS_FILE = "metrics.json"
COMPARISON_FILE = "model_comparison.csv"
EVAL_PREDICTIONS_FILE = "eval_predictions.csv"
HOLDOUT_PREDICTIONS_FILE = "holdout_predictions.csv"
ROC_CURVES_FILE = "roc_curves.csv"
IMPORTANCE_FILE = "feature_importance.csv"
FEATURES_FILE = "weapon_detection_features.csv"
CNN_METRICS_FILE = "cnn_metrics.json"
CNN_HISTORY_FILE = "cnn_history.csv"

REQUIRED_FILES = (
    MODEL_FILE, METRICS_FILE, COMPARISON_FILE, EVAL_PREDICTIONS_FILE,
    HOLDOUT_PREDICTIONS_FILE, ROC_CURVES_FILE, IMPORTANCE_FILE, FEATURES_FILE,
)


def artifact_path(name: str) -> Path:
    return ARTIFACTS_DIR / name


def artifacts_ready() -> bool:
    """Все ли файлы на месте (иначе приложение попросит сначала обучить модель)."""
    return all(artifact_path(name).exists() for name in REQUIRED_FILES)


def _py(value: Any) -> Any:
    """numpy-типы -> обычные python-типы (чтобы json.dumps не ругался)."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _clean_dict(d: dict) -> dict:
    return {k: _py(v) for k, v in d.items()}


def feature_importance(fitted: dict, model_name: str = "RandomForest") -> pd.DataFrame:
    """Важность признаков по случайному лесу (имена собираем из препроцессора)."""
    pipe = fitted[model_name]
    ohe = pipe.named_steps["prep"].named_transformers_["cat"]
    names = NUM_FEATURES + list(ohe.get_feature_names_out(CAT_FEATURES))
    values = pipe.named_steps["clf"].feature_importances_
    table = pd.DataFrame({"feature": names, "importance": values})
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def roc_table(y_true: Any, scores: dict[str, Any]) -> pd.DataFrame:
    """Точки ROC-кривых для всех моделей (в приложении рисуем без переобучения)."""
    rows = []
    for name, score in scores.items():
        fpr, tpr, _ = roc_curve(y_true, score)
        rows.extend({"model": name, "fpr": float(f), "tpr": float(t)}
                    for f, t in zip(fpr, tpr))
    return pd.DataFrame(rows)


def save_all(*, df: pd.DataFrame, splits: dict, fitted: dict, comparison: pd.DataFrame,
             best_name: str, threshold_info: dict, target_info: dict,
             cleaning_info: dict, dataset_info: dict) -> dict:
    """Сохраняет все артефакты и возвращает словарь метрик (он же пишется в metrics.json)."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Данные с восстановленным таргетом (витрина данных в приложении)
    df.to_csv(artifact_path(FEATURES_FILE), index=False, encoding="utf-8-sig")

    # 2. Сравнение моделей на eval (+ кросс-валидация)
    comparison.round(4).to_csv(artifact_path(COMPARISON_FILE), index_label="model")

    # 3. Предсказания на eval: по ним приложение считает метрики для любого порога
    eval_pred = pd.DataFrame({"y_true": splits["y_eval"].to_numpy()},
                             index=splits["X_eval"].index)
    for name, pipe in fitted.items():
        eval_pred[f"score__{name}"] = weapon_scores(pipe, splits["X_eval"])
    eval_pred.index.name = "row_id"
    eval_pred.to_csv(artifact_path(EVAL_PREDICTIONS_FILE))

    # 4. ROC-кривые всех моделей
    scores = {name: eval_pred[f"score__{name}"] for name in fitted}
    roc_table(eval_pred["y_true"], scores).to_csv(artifact_path(ROC_CURVES_FILE), index=False)

    # 5. Важность признаков
    importance = feature_importance(fitted)
    importance.to_csv(artifact_path(IMPORTANCE_FILE), index=False)

    # 6. Прогноз лучшей модели на holdout («скрытая» часть теста)
    threshold = float(threshold_info["default"])
    holdout = splits["X_holdout"].copy()
    holdout[TARGET] = splits["y_holdout"].to_numpy()
    holdout["weapon_score"] = weapon_scores(fitted[best_name], splits["X_holdout"])
    holdout["pred_weapon"] = (holdout["weapon_score"] >= threshold).astype(int)
    holdout.index.name = "row_id"
    holdout.to_csv(artifact_path(HOLDOUT_PREDICTIONS_FILE))

    # 7. Метрики на holdout при выбранном пороге
    from .inference import holdout_metrics_at_threshold
    holdout_metrics = holdout_metrics_at_threshold(holdout.reset_index(drop=True), threshold)

    # 8. Сама модель
    joblib.dump(fitted[best_name], artifact_path(MODEL_FILE))

    # 9. Сводные метрики
    metrics = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project": "Детекция оружия на кадрах видеонаблюдения",
        "random_state": RANDOM_STATE,
        "dataset": {**_clean_dict(dataset_info), "target_check": _clean_dict(target_info),
                    "cleaning": _clean_dict(cleaning_info)},
        "split": {"sizes": _clean_dict(splits["sizes"]),
                  "weapon_share": _clean_dict(splits["weapon_share"])},
        "features": {"all": FEATURES, "categorical": CAT_FEATURES, "numeric": NUM_FEATURES},
        "models_eval": {name: {k: _py(v) for k, v in comparison.loc[name].items()}
                        for name in comparison.index},
        "best_model": best_name,
        "threshold": _clean_dict(threshold_info),
        "holdout": _clean_dict(holdout_metrics),
        "feature_importance_top": [
            {"feature": row["feature"], "importance": _py(row["importance"])}
            for _, row in importance.head(10).iterrows()
        ],
    }
    artifact_path(METRICS_FILE).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


# ------------------------------------------------------------------ чтение
def load_metrics() -> dict:
    return json.loads(artifact_path(METRICS_FILE).read_text(encoding="utf-8"))


def load_comparison() -> pd.DataFrame:
    return pd.read_csv(artifact_path(COMPARISON_FILE), index_col=0)


def load_eval_predictions() -> pd.DataFrame:
    return pd.read_csv(artifact_path(EVAL_PREDICTIONS_FILE), index_col=0)


def load_holdout_predictions() -> pd.DataFrame:
    return pd.read_csv(artifact_path(HOLDOUT_PREDICTIONS_FILE), index_col=0)


def load_roc_curves() -> pd.DataFrame:
    return pd.read_csv(artifact_path(ROC_CURVES_FILE))


def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(artifact_path(IMPORTANCE_FILE))


def load_features_df() -> pd.DataFrame:
    return pd.read_csv(artifact_path(FEATURES_FILE), encoding="utf-8-sig")


def load_model() -> Any:
    return joblib.load(artifact_path(MODEL_FILE))


def load_cnn_metrics() -> dict | None:
    path = artifact_path(CNN_METRICS_FILE)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_cnn_history() -> pd.DataFrame | None:
    path = artifact_path(CNN_HISTORY_FILE)
    if not path.exists():
        return None
    return pd.read_csv(path)
