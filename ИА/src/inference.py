"""Применение обученной модели: один объект с формы и пакетная загрузка CSV."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from .config import FEATURES, FRAME_HEIGHT, FRAME_WIDTH, TARGET, time_period_by_hour
from .modeling import weapon_scores


def features_from_box(*, confidence_score: float,
                      norm_x_min: float, norm_x_max: float,
                      norm_y_min: float, norm_y_max: float,
                      camera_name: str, location_type: str,
                      hour_of_day: int, day_of_week: int,
                      lighting_condition: str, weather_condition: str,
                      resolution_quality: str,
                      frame_width: int = FRAME_WIDTH,
                      frame_height: int = FRAME_HEIGHT) -> dict[str, Any]:
    """Собирает строку признаков из «сырых» данных рамки (как их отдаёт детектор).

    Нормированные координаты рамки в [0, 1] переводятся в те же признаки,
    которые считались в SQL-вью `weapon_detection_features` в 1ППА.
    """
    width_norm = float(norm_x_max) - float(norm_x_min)
    height_norm = float(norm_y_max) - float(norm_y_min)
    if width_norm <= 0 or height_norm <= 0:
        raise ValueError("Рамка вырождена: x_max должен быть больше x_min, y_max больше y_min")

    center_x = (float(norm_x_min) + float(norm_x_max)) / 2
    center_y = (float(norm_y_min) + float(norm_y_max)) / 2
    width_px = width_norm * frame_width
    height_px = height_norm * frame_height

    return {
        "camera_name": camera_name,
        "location_type": location_type,
        "confidence_score": float(confidence_score),
        "aspect_ratio": width_px / height_px,
        "norm_x_min": float(norm_x_min),
        "norm_y_min": float(norm_y_min),
        "norm_x_max": float(norm_x_max),
        "norm_y_max": float(norm_y_max),
        "center_x": center_x,
        "center_y": center_y,
        "distance_from_center": math.hypot(center_x - 0.5, center_y - 0.5),
        "relative_object_size": width_norm * height_norm,
        "hour_of_day": int(hour_of_day),
        "day_of_week": int(day_of_week),
        "time_period": time_period_by_hour(hour_of_day),
        "lighting_condition": lighting_condition,
        "weather_condition": weather_condition,
        "resolution_quality": resolution_quality,
    }


def predict_one(model: Any, features: dict[str, Any], threshold: float) -> dict[str, Any]:
    """Предсказание для одного объекта."""
    X = pd.DataFrame([features])[FEATURES]
    score = float(weapon_scores(model, X)[0])
    return {
        "weapon_score": score,
        "pred_weapon": int(score >= threshold),
        "is_alert": bool(score >= threshold),
        "threshold": float(threshold),
    }


def predict_frame(model: Any, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Предсказание для таблицы объектов (пакетный режим)."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError("В файле не хватает колонок: " + ", ".join(missing))

    X = df[FEATURES].copy()
    out = df.copy()
    out["weapon_score"] = weapon_scores(model, X)
    out["pred_weapon"] = (out["weapon_score"] >= threshold).astype(int)
    out = out.sort_values("weapon_score", ascending=False).reset_index(drop=True)
    out.insert(0, "alert_rank", out.index + 1)
    return out


def holdout_metrics_at_threshold(pred_df: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Метрики на holdout при выбранном пороге (если истинный таргет известен)."""
    if TARGET not in pred_df.columns:
        raise ValueError("В таблице нет истинного таргета — метрики посчитать нельзя")

    from .modeling import classification_metrics

    y_true = pred_df[TARGET].astype(int)
    y_pred = (pred_df["weapon_score"] >= threshold).astype(int)
    metrics = classification_metrics(y_true, y_pred, pred_df["weapon_score"])
    metrics["alerts"] = int(y_pred.sum())
    metrics["objects"] = int(len(pred_df))
    metrics["alert_share"] = float(y_pred.mean())
    return metrics
