"""Общие настройки проекта: пути, константы, списки признаков.

Файл один для всех частей проекта: ноутбука, скрипта обучения и веб-приложения.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- пути
PROJECT_DIR = Path(__file__).resolve().parent.parent      # папка ИА
DATA_DIR = PROJECT_DIR / "data"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

DATA_CSV = DATA_DIR / "weapon_data.csv"
LABELS_DIR = DATA_DIR / "labels"

# картинки кадров (~200 МБ) в проект ИА не копировались, ищем их рядом с репозиторием
IMAGES_CANDIDATES = [
    DATA_DIR / "images",
    PROJECT_DIR.parent / "1ППА" / "Dataset" / "images",
    PROJECT_DIR.parent / "Dataset" / "images",
]

# ------------------------------------------------------- параметры модели
RANDOM_STATE = 42
EVAL_SHARE = 0.4          # 40% уходит на eval + holdout
HOLDOUT_SHARE = 0.5       # из этих 40% половина -> holdout (итого 60/20/20)
TARGET = "weapon_detected"
CV_SPLITS = 5

FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080

# ------------------------------------------------------------ признаки
CAT_FEATURES = [
    "camera_name",
    "location_type",
    "time_period",
    "lighting_condition",
    "weather_condition",
    "resolution_quality",
]

NUM_FEATURES = [
    "confidence_score",
    "aspect_ratio",
    "norm_x_min",
    "norm_y_min",
    "norm_x_max",
    "norm_y_max",
    "center_x",
    "center_y",
    "distance_from_center",
    "relative_object_size",
    "hour_of_day",
    "day_of_week",
]

FEATURES = CAT_FEATURES + NUM_FEATURES

# колонки, которые нельзя брать в признаки:
#   id-шники, таргет, утечки (weapon_type/class_id прямо называют ответ),
#   абсолютные размеры в пикселях (вместо них relative_object_size)
DROP_COLUMNS = [
    "detection_id",
    "frame_id",
    "camera_id",
    "class_id",
    "weapon_type",
    "timestamp",
    "weapon_detected",
    "object_width_px",
    "object_height_px",
    "object_area_px",
]

# ------------------------------------------------- допустимые значения
CAMERA_LOCATION = {
    "Camera_01_Entrance": "indoor",
    "Camera_02_Lobby": "indoor",
    "Camera_03_Parking": "outdoor",
    "Camera_04_Street": "outdoor",
}
CAMERA_NAMES = list(CAMERA_LOCATION.keys())
LOCATION_TYPES = ["indoor", "outdoor"]
TIME_PERIODS = ["day", "night"]
LIGHTING_CONDITIONS = ["good", "poor", "night"]
WEATHER_CONDITIONS = ["clear", "rain", "fog"]
RESOLUTION_QUALITIES = ["high", "medium", "low"]

# PostgreSQL EXTRACT(DOW): 0 — воскресенье, 1 — понедельник, ...
DAY_NAMES = {
    0: "воскресенье",
    1: "понедельник",
    2: "вторник",
    3: "среда",
    4: "четверг",
    5: "пятница",
    6: "суббота",
}

# человекочитаемые подписи классов
CLASS_NAMES = {0: "человек / не оружие", 1: "оружие"}


def time_period_by_hour(hour: int) -> str:
    """В данных day = часы 6..18 включительно, иначе night."""
    return "day" if 6 <= int(hour) <= 18 else "night"


def find_images_dir() -> Path | None:
    """Ищет папку с кадрами. Возвращает None, если картинок нет."""
    for path in IMAGES_CANDIDATES:
        if path.exists() and any(path.glob("*.*")):
            return path
    return None
