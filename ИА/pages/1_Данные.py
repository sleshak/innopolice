"""Страница «Данные»: фильтры, разведочный анализ, выгрузка выборки."""

from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

import ui_common as ui
from src.config import CLASS_NAMES, TARGET

st.set_page_config(page_title="Данные · Детекция оружия", layout="wide")
ui.require_artifacts()
ui.sidebar_info()

df = ui.features_df()

st.title("Данные и разведочный анализ")
st.markdown(
    "269 детекций с 141 кадра четырёх камер (две локации, день и ночь, разное освещение и погода). "
    "На каждый объект в таблице есть рамка, уверенность детектора, контекст съёмки и класс. "
    "Класс восстановлен из разметки YOLO: **0 — человек, 1 — оружие**."
)

# ------------------------------------------------------------- фильтры
with st.sidebar:
    st.header("Фильтры")
    cameras = st.multiselect("Камера", sorted(df["camera_name"].unique()),
                             default=sorted(df["camera_name"].unique()))
    locations = st.multiselect("Тип локации", sorted(df["location_type"].unique()),
                               default=sorted(df["location_type"].unique()))
    lighting = st.multiselect("Освещение", sorted(df["lighting_condition"].unique()),
                              default=sorted(df["lighting_condition"].unique()))
    weather = st.multiselect("Погода", sorted(df["weather_condition"].unique()),
                             default=sorted(df["weather_condition"].unique()))
    classes = st.multiselect("Класс", [0, 1], default=[0, 1],
                             format_func=lambda v: CLASS_NAMES[v])
    conf = st.slider("Confidence детектора", 0.0, 1.0,
                     (float(df["confidence_score"].min()), float(df["confidence_score"].max())), 0.01)

view = df[
    df["camera_name"].isin(cameras)
    & df["location_type"].isin(locations)
    & df["lighting_condition"].isin(lighting)
    & df["weather_condition"].isin(weather)
    & df[TARGET].isin(classes)
    & df["confidence_score"].between(conf[0], conf[1])
]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Объектов в выборке", len(view))
k2.metric("Оружия", int((view[TARGET] == 1).sum()),
          f"{view[TARGET].mean():.0%} выборки" if len(view) else None)
k3.metric("Кадров", int(view["frame_id"].nunique()))
k4.metric("Средний confidence", f"{view['confidence_score'].mean():.2f}" if len(view) else "—")

if view.empty:
    st.warning("Под такие фильтры не попал ни один объект — ослабьте условия.")
    st.stop()

# ------------------------------------------------------------- графики
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))

counts = view[TARGET].value_counts().reindex([0, 1], fill_value=0)
axes[0, 0].bar([CLASS_NAMES[0], CLASS_NAMES[1]], counts.values, color=["#7f9fbf", "#c0504d"])
axes[0, 0].set_title("Сколько объектов каждого класса")
axes[0, 0].set_ylabel("объектов")
axes[0, 0].grid(axis="x", visible=False)

for label, values, color in ((CLASS_NAMES[0], view.loc[view[TARGET] == 0, "confidence_score"], "#7f9fbf"),
                             (CLASS_NAMES[1], view.loc[view[TARGET] == 1, "confidence_score"], "#c0504d")):
    if len(values):
        axes[0, 1].hist(values, bins=15, alpha=0.65, label=label, color=color)
axes[0, 1].set_title("Confidence детектора по классам")
axes[0, 1].set_xlabel("confidence_score")
axes[0, 1].legend(fontsize=9)

box_data = [(CLASS_NAMES[c], view.loc[view[TARGET] == c, "relative_object_size"]) for c in (0, 1)]
box_data = [(label, values) for label, values in box_data if len(values)]
if box_data:
    axes[1, 0].boxplot([values for _, values in box_data], tick_labels=[label for label, _ in box_data])
    axes[1, 0].set_yscale("log")
axes[1, 0].set_title("Относительная площадь рамки (log)")
axes[1, 0].grid(axis="x", visible=False)

share = view.groupby("camera_name")[TARGET].agg(["count", "mean"])
axes[1, 1].bar(share.index, share["mean"], color="#8c6d31")
axes[1, 1].set_ylim(0, 1.15)
axes[1, 1].set_title("Доля оружия по камерам")
axes[1, 1].tick_params(axis="x", rotation=15)
axes[1, 1].grid(axis="x", visible=False)
for i, (_, row) in enumerate(share.iterrows()):
    axes[1, 1].text(i, row["mean"] + 0.04, f"{row['mean']:.0%}", ha="center", fontsize=9)

ui.show_fig(fig)

# ------------------------------------------------------------- таблицы
st.subheader("Сводка по камерам")
summary = view.groupby(["camera_name", "location_type"]).agg(
    объектов=(TARGET, "count"),
    оружия=(TARGET, "sum"),
    средний_confidence=("confidence_score", "mean"),
    медианная_площадь=("relative_object_size", "median"),
).reset_index()
summary["доля_оружия"] = (summary["оружия"] / summary["объектов"]).round(3)
st.dataframe(summary.round(3), hide_index=True)

st.subheader("Таблица детекций (первые 300 строк выборки)")
show_cols = ["frame_id", "camera_name", "location_type", "time_period", "hour_of_day",
             "confidence_score", "relative_object_size", "aspect_ratio",
             "distance_from_center", "lighting_condition", "weather_condition",
             "resolution_quality", TARGET]
st.dataframe(view[show_cols].round(3).head(300), hide_index=True, height=320)
st.download_button(
    "Скачать выборку в CSV",
    data=view.to_csv(index=False).encode("utf-8-sig"),
    file_name="weapon_detection_sample.csv",
    mime="text/csv",
)
st.caption("Файл в том же формате принимает страница «Прогноз» → пакетная загрузка.")

st.subheader("Что видно в данных")
st.markdown(
    """
- Оружие — это **мелкие вытянутые** рамки: медиана относительной площади ≈ 0.005 против 0.025
  у людей, медиана `aspect_ratio` ≈ 1.99 против 0.98.
- `confidence_score` у классов почти не различается (≈ 0.71 у обоих), поэтому одного этого
  признака мало — нужны размер, форма и контекст.
- Камеры, освещение, погода, качество и время суток **сбалансированы** по классам
  (доля оружия везде ≈ 0.48), значит как самостоятельные признаки они слабые и работают
  только в связке с геометрией рамки.
- На кадре обычно два объекта (128 кадров из 141): «человек + оружие». Поэтому в CNN-ветке
  классифицировать кадр целиком сложнее, чем отдельную рамку.
"""
)
