"""Страница «Прогноз»: одна рамка вручную или пакет из CSV."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import ui_common as ui
from src.config import (CAMERA_LOCATION, CAMERA_NAMES, DAY_NAMES, LIGHTING_CONDITIONS,
                        RESOLUTION_QUALITIES, WEATHER_CONDITIONS)
from src.inference import features_from_box, predict_frame, predict_one

st.set_page_config(page_title="Прогноз · Детекция оружия", layout="wide")
ui.require_artifacts()
ui.sidebar_info()

model = ui.trained_model()
m = ui.metrics()
best = m["best_model"]
default_threshold = float(m["threshold"]["default"])
df = ui.features_df()

st.title("Прогноз для нового срабатывания")
st.markdown(
    f"Модель **{best}** работает с признаками одной рамки. Введите параметры срабатывания — "
    "приложение посчитает вероятность оружия и решит, отправлять ли его в очередь алертов."
)

with st.sidebar:
    st.header("Порог алерта")
    threshold = st.slider("Score ≥ порога → алерт", 0.05, 0.95, default_threshold, 0.01)
    st.caption(
        f"По умолчанию {default_threshold:.2f} — порог с максимальным F1 на eval "
        f"(F1 = {m['threshold']['best_f1_value']:.3f}, precision = {m['threshold']['best_f1_precision']:.3f}, "
        f"recall = {m['threshold']['best_f1_recall']:.3f}). "
        f"Режим «сначала полнота» (recall ≥ {m['threshold']['min_recall']:.2f}): "
        f"порог {m['threshold']['recall_first']:.2f}."
    )

DEFAULTS = {
    "f_camera": "Camera_01_Entrance",
    "f_conf": 0.85,
    "f_xmin": 0.42, "f_xmax": 0.54, "f_ymin": 0.30, "f_ymax": 0.68,
    "f_hour": 14, "f_dow": 1,
    "f_light": "good", "f_weather": "clear", "f_quality": "high",
}


def _fill_example() -> None:
    """Кнопка «случайный объект»: подставляет реальную детекцию из датасета."""
    row = df.sample(1).iloc[0]
    st.session_state["f_camera"] = str(row["camera_name"])
    st.session_state["f_conf"] = round(float(row["confidence_score"]), 2)
    st.session_state["f_xmin"] = round(float(row["norm_x_min"]), 2)
    st.session_state["f_xmax"] = round(float(row["norm_x_max"]), 2)
    st.session_state["f_ymin"] = round(float(row["norm_y_min"]), 2)
    st.session_state["f_ymax"] = round(float(row["norm_y_max"]), 2)
    st.session_state["f_hour"] = int(row["hour_of_day"])
    st.session_state["f_dow"] = int(row["day_of_week"])
    st.session_state["f_light"] = str(row["lighting_condition"])
    st.session_state["f_weather"] = str(row["weather_condition"])
    st.session_state["f_quality"] = str(row["resolution_quality"])


tab_manual, tab_batch = st.tabs(["Одно срабатывание", "Пакетная загрузка CSV"])

with tab_manual:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value

    st.button("Подставить реальный объект из датасета", on_click=_fill_example)

    with st.form("manual_form"):
        c1, c2, c3, c4 = st.columns(4)
        camera = c1.selectbox("Камера", CAMERA_NAMES, key="f_camera")
        confidence = c2.slider("Confidence детектора", 0.0, 1.0, step=0.01, key="f_conf")
        hour = c3.slider("Час суток (0–23)", 0, 23, step=1, key="f_hour")
        dow = c4.selectbox("День недели", list(DAY_NAMES.keys()), key="f_dow",
                           format_func=lambda v: DAY_NAMES[v])

        b1, b2, b3, b4 = st.columns(4)
        x_min = b1.number_input("Рамка: x_min", 0.0, 1.0, step=0.01, format="%.2f", key="f_xmin")
        x_max = b2.number_input("Рамка: x_max", 0.0, 1.0, step=0.01, format="%.2f", key="f_xmax")
        y_min = b3.number_input("Рамка: y_min", 0.0, 1.0, step=0.01, format="%.2f", key="f_ymin")
        y_max = b4.number_input("Рамка: y_max", 0.0, 1.0, step=0.01, format="%.2f", key="f_ymax")

        e1, e2, e3 = st.columns(3)
        light = e1.selectbox("Освещение", LIGHTING_CONDITIONS, key="f_light")
        weather = e2.selectbox("Погода", WEATHER_CONDITIONS, key="f_weather")
        quality = e3.selectbox("Качество изображения", RESOLUTION_QUALITIES, key="f_quality")

        submitted = st.form_submit_button("Оценить", type="primary")

    if submitted:
        if x_max <= x_min or y_max <= y_min:
            st.error("Некорректная рамка: x_max должен быть больше x_min, а y_max — больше y_min.")
        else:
            st.session_state["last_features"] = features_from_box(
                confidence_score=confidence,
                norm_x_min=x_min, norm_x_max=x_max, norm_y_min=y_min, norm_y_max=y_max,
                camera_name=camera, location_type=CAMERA_LOCATION[camera],
                hour_of_day=hour, day_of_week=dow,
                lighting_condition=light, weather_condition=weather,
                resolution_quality=quality,
            )

    payload = st.session_state.get("last_features")
    if payload:
        res = predict_one(model, payload, threshold)
        pct = res["weapon_score"]

        left, right = st.columns([1, 1.35])
        with left:
            st.metric("Вероятность оружия", f"{pct:.1%}")
            st.progress(min(max(pct, 0.0), 1.0))
            if res["is_alert"]:
                st.error(f"**Алерт.** Score {pct:.3f} ≥ порога {threshold:.2f}: "
                         "срабатывание уходит оператору.")
            else:
                st.success(f"**Не оружие.** Score {pct:.3f} < порога {threshold:.2f}: "
                           "срабатывание можно отфильтровать.")
            st.caption(f"Модель {best}. Подвиньте порог в сайдбаре — решение пересчитается "
                       "без повторного ввода.")
        with right:
            st.markdown("**Признаки, которые получились из рамки**")
            shown = {
                "камера": payload["camera_name"],
                "локация": payload["location_type"],
                "период суток": payload["time_period"],
                "уверенность детектора": round(payload["confidence_score"], 3),
                "относительная площадь рамки": round(payload["relative_object_size"], 4),
                "aspect_ratio (вытянутость)": round(payload["aspect_ratio"], 2),
                "центр рамки (x, y)": f"({payload['center_x']:.2f}, {payload['center_y']:.2f})",
                "расстояние от центра кадра": round(payload["distance_from_center"], 3),
                "час / день недели": f"{payload['hour_of_day']} / "
                                     f"{DAY_NAMES[int(payload['day_of_week'])]}",
                "освещение / погода / качество": f"{payload['lighting_condition']} / "
                                                 f"{payload['weather_condition']} / "
                                                 f"{payload['resolution_quality']}",
            }
            st.dataframe(
                pd.DataFrame({"признак": list(shown.keys()),
                              "значение": [str(v) for v in shown.values()]}),
                hide_index=True,
                height=390,
            )

with tab_batch:
    st.markdown(
        "Загрузите CSV с детекциями: подойдёт файл того же вида, что "
        "`artifacts/weapon_detection_features.csv` (его можно скачать на странице «Данные»), "
        "или исходная выгрузка `weapon_data.csv`. В файле должны быть 18 признаков модели."
    )
    uploaded = st.file_uploader("CSV-файл с детекциями", type=["csv"])
    if uploaded is None:
        st.info("Файл не загружен. Пример для проверки: artifacts/weapon_detection_features.csv")
    else:
        try:
            batch = pd.read_csv(uploaded, encoding="utf-8-sig")
            predicted = predict_frame(model, batch, threshold)
        except (ValueError, UnicodeDecodeError, pd.errors.EmptyDataError,
                pd.errors.ParserError) as exc:
            st.error(f"Не удалось обработать файл: {exc}")
        else:
            n_alerts = int(predicted["pred_weapon"].sum())
            cols = st.columns(4)
            cols[0].metric("Объектов в файле", len(predicted))
            cols[1].metric("Алертов", n_alerts, f"{predicted['pred_weapon'].mean():.0%}")
            cols[2].metric("Порог", f"{threshold:.2f}")
            cols[3].metric("Средний score", f"{predicted['weapon_score'].mean():.3f}")

            columns = [c for c in ["alert_rank", "camera_name", "location_type", "time_period",
                                   "confidence_score", "relative_object_size", "aspect_ratio",
                                   "lighting_condition", "weapon_score", "pred_weapon"]
                       if c in predicted.columns]
            st.dataframe(predicted[columns].round(3).head(100), hide_index=True, height=380)
            st.caption("Показаны первые 100 строк очереди (сортировка по убыванию score); "
                       "в CSV выгружаются все строки.")
            st.download_button(
                "Скачать результат в CSV",
                data=predicted.to_csv(index=False).encode("utf-8-sig"),
                file_name="weapon_detection_predictions.csv",
                mime="text/csv",
            )
