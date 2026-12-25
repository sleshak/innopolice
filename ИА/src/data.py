"""Загрузка и подготовка данных.

Логика повторяет то, что было сделано в 1ППА и 2ППА:
  * берём выгрузку детекций (weapon_data.csv — фактически VIEW weapon_detection_features);
  * чиним таргет: в выгрузке weapon_detected/weapon_type расходятся с разметкой,
    поэтому классы восстанавливаем из txt-разметки YOLO-формата (0 — человек, 1 — оружие);
  * проверяем, что порядок строк совпал (сверяем center_x);
  * делим данные на train / eval / holdout 60 / 20 / 20.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DATA_CSV,
    EVAL_SHARE,
    FEATURES,
    HOLDOUT_SHARE,
    LABELS_DIR,
    RANDOM_STATE,
    TARGET,
)


def load_raw(csv_path: Path = DATA_CSV) -> pd.DataFrame:
    """Читает выгрузку детекций."""
    return pd.read_csv(csv_path, encoding="utf-8-sig")


def restore_target_from_labels(df: pd.DataFrame,
                               labels_dir: Path = LABELS_DIR) -> tuple[pd.DataFrame, dict]:
    """Восстанавливает таргет `weapon_detected` из txt-разметки.

    В файлах разметки каждая строка: `класс x_center y_center width height`
    (нормированные координаты, как в YOLO). Класс 0 — человек, класс 1 — оружие.
    Строк в таблице и объектов в разметке одинаковое количество, порядок совпадает,
    поэтому классы просто «перекладываются» по порядку. Дополнительно сверяем center_x.
    """
    label_files = sorted(Path(labels_dir).glob("*.txt"))
    classes: list[int] = []
    centers_x: list[float] = []

    for fp in label_files:
        for line in fp.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                classes.append(int(parts[0]))
                centers_x.append(float(parts[1]))

    if len(classes) != len(df):
        raise ValueError(
            f"Объектов в разметке ({len(classes)}) не столько же, сколько строк в таблице ({len(df)})"
        )

    diff = np.abs(df["center_x"].to_numpy() - np.array(centers_x))

    out = df.copy()
    out["class_id"] = classes
    out[TARGET] = (out["class_id"] == 1).astype(int)
    out["weapon_type"] = out["class_id"].map({0: "person", 1: "weapon"})

    report = {
        "label_files": len(label_files),
        "objects_in_labels": len(classes),
        "rows_in_table": int(len(df)),
        "max_center_diff": float(diff.max()) if len(diff) else 0.0,
        "mismatched_rows": int((diff > 0.02).sum()),
    }
    return out, report


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Простые проверки корректности значений (без выкидывания «выбросов»).

    Выбросы по площади в 1ППА резались перцентилями только для графиков,
    для обучения модель используем все валидные детекции.
    """
    rows_before = len(df)
    out = df.copy()

    out = out[(out["confidence_score"] >= 0) & (out["confidence_score"] <= 1)]
    out = out[out["aspect_ratio"] > 0]
    out = out[out["object_area_px"] >= 0]
    out = out.dropna(subset=["object_area_px", "confidence_score", "aspect_ratio", TARGET])
    out = out.drop_duplicates(subset=["detection_id"])

    report = {
        "rows_before": rows_before,
        "rows_after": int(len(out)),
        "rows_removed": int(rows_before - len(out)),
        "missing_values": int(df.isna().sum().sum()),
    }
    return out.reset_index(drop=True), report


def prepare_data(csv_path: Path = DATA_CSV,
                 labels_dir: Path = LABELS_DIR) -> tuple[pd.DataFrame, dict]:
    """Полный цикл подготовки данных: загрузка -> таргет -> чистка."""
    df = load_raw(csv_path)
    df, target_report = restore_target_from_labels(df, labels_dir)
    df, clean_report = clean_data(df)

    info = {
        "target": target_report,
        "cleaning": clean_report,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "weapon": int(df[TARGET].sum()),
        "person": int((df[TARGET] == 0).sum()),
        "weapon_share": float(df[TARGET].mean()),
        "frames": int(df["frame_id"].nunique()),
        "cameras": int(df["camera_name"].nunique()),
    }
    return df, info


def split_data(df: pd.DataFrame,
               target: str = TARGET,
               random_state: int = RANDOM_STATE) -> dict:
    """Делит данные на train (60%), eval (20%) и holdout (20%) со стратификацией."""
    X = df[FEATURES].copy()
    y = df[target].copy()

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=EVAL_SHARE, stratify=y, random_state=random_state
    )
    X_eval, X_holdout, y_eval, y_holdout = train_test_split(
        X_rest, y_rest, test_size=HOLDOUT_SHARE, stratify=y_rest, random_state=random_state
    )

    return {
        "X_train": X_train, "y_train": y_train,
        "X_eval": X_eval, "y_eval": y_eval,
        "X_holdout": X_holdout, "y_holdout": y_holdout,
        "sizes": {
            "train": int(len(X_train)),
            "eval": int(len(X_eval)),
            "holdout": int(len(X_holdout)),
        },
        "weapon_share": {
            "train": float(y_train.mean()),
            "eval": float(y_eval.mean()),
            "holdout": float(y_holdout.mean()),
        },
    }


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Небольшая сводка по данным для витрины/ноутбука."""
    by_camera = (
        df.groupby(["camera_name", "location_type"])[TARGET]
        .agg(objects="count", weapon="sum")
        .reset_index()
    )
    by_camera["weapon_share"] = (by_camera["weapon"] / by_camera["objects"]).round(3)
    return by_camera
