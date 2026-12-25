"""Страница «Очередь алертов»: как оператор использует модель в смене."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import ui_common as ui
from src.config import CLASS_NAMES, TARGET
from src.inference import holdout_metrics_at_threshold
from src.modeling import threshold_curve

st.set_page_config(page_title="Очередь алертов · Детекция оружия", layout="wide")
ui.require_artifacts()
ui.sidebar_info()

m = ui.metrics()
best = m["best_model"]
ev = ui.eval_predictions()
hold = ui.holdout_predictions()

st.title("Очередь алертов")
st.markdown(
    f"Оператору не нужно смотреть все срабатывания: модель **{best}** сортирует их по вероятности "
    "оружия. Ниже — как это выглядит на holdout (54 объекта, которые не участвовали ни в обучении, "
    "ни в подборе порога)."
)

threshold = st.slider("Порог алерта: score ≥ порога → в очередь", 0.05, 0.95,
                      float(m["threshold"]["default"]), 0.01)

hm = holdout_metrics_at_threshold(hold, threshold)

k = st.columns(5)
k[0].metric("Алертов", f"{hm['alerts']} из {hm['objects']}",
            help="Сколько срабатываний попадёт оператору")
k[1].metric("Precision", f"{hm['precision']:.3f}",
            help="Доля алертов, где оружие действительно есть")
k[2].metric("Recall", f"{hm['recall']:.3f}",
            help="Доля всего оружия, которое попало в очередь")
k[3].metric("F1", f"{hm['f1']:.3f}")
k[4].metric("Не проверяем", f"{1 - hm['alert_share']:.0%}",
            help="Доля срабатываний, которые можно отфильтровать без оператора")

curve = threshold_curve(ev["y_true"], ev[f"score__{best}"])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for name, color in (("precision", "#3b7a57"), ("recall", "#c0504d"), ("f1", "#2f4b7c")):
    axes[0].plot(curve["threshold"], curve[name], label=name, color=color)
axes[0].axvline(threshold, color="black", ls="--", lw=1)
axes[0].set_xlabel("порог алерта")
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Метрики на eval в зависимости от порога")
axes[0].legend(fontsize=9)

axes[1].plot(curve["threshold"], curve["alert_share"], color="#8c6d31")
axes[1].axvline(threshold, color="black", ls="--", lw=1)
axes[1].set_xlabel("порог алерта")
axes[1].set_ylim(0, 1.05)
axes[1].set_title("Доля срабатываний, которые идут оператору")
ui.show_fig(fig)

st.subheader("Очередь на holdout")
queue = hold.sort_values("weapon_score", ascending=False).reset_index(drop=True)
queue.insert(0, "место", queue.index + 1)
top_n = st.slider("Сколько строк очереди показать", 5, len(queue), 15)

head = queue.head(top_n).copy()
table = pd.DataFrame({
    "№": head["место"],
    "Камера": head["camera_name"],
    "Локация": head["location_type"],
    "Время": head["time_period"],
    "Освещение": head["lighting_condition"],
    "Площадь рамки": head["relative_object_size"].round(4),
    "Score": head["weapon_score"].round(3),
    "Решение": np.where(head["weapon_score"] >= threshold, "алерт", "пропуск"),
})
st.dataframe(table, hide_index=True)

top_true = int(head[TARGET].sum())
st.markdown(
    f"В первых **{top_n}** строках очереди — **{top_true} объектов с оружием** "
    f"из {int(hold[TARGET].sum())} в holdout. То есть оператор увидит столько оружий, "
    f"проверив только {top_n} из {len(hold)} срабатываний "
    f"({top_n / len(hold):.0%} выборки)."
)

with st.expander("Сверка с истинной разметкой (для контроля качества очереди)"):
    truth = head[["место", "weapon_score", TARGET]].copy()
    truth["Истина"] = truth[TARGET].map(CLASS_NAMES)
    truth["Решение верное?"] = np.where(
        (truth["weapon_score"] >= threshold) == (truth[TARGET] == 1), "да", "нет"
    )
    st.dataframe(
        truth.rename(columns={"место": "№", "weapon_score": "Score"})
        .drop(columns=[TARGET])
        .assign(Score=lambda d: d["Score"].round(3)),
        hide_index=True,
    )

st.download_button(
    "Скачать очередь в CSV",
    data=queue.drop(columns=["место"]).to_csv(index=False).encode("utf-8-sig"),
    file_name="weapon_detection_alert_queue.csv",
    mime="text/csv",
)

st.divider()
st.markdown(
    f"""
**Как этим пользоваться в смене оператора**

- Порог — это ручка «сколько тревог мы готовы разгребать». Порог
  {m['threshold']['default']:.2f} даёт на eval максимум F1 ({m['threshold']['best_f1_value']:.3f});
  порог {m['threshold']['recall_first']:.2f} поднимает recall до ≥ {m['threshold']['min_recall']:.0%},
  но precision падает до {m['threshold']['recall_first_precision']:.3f}.
- Для ночных смен и зон с низким трафиком логично снижать порог (дороже пропуск),
  для многолюдных зон — повышать (дороже ложная тревога).
- Модель не заменяет детектор, а только ранжирует его срабатывания: если детектор
  не нашёл рамку, модель её не увидит. Следующий шаг — дообучение детектора и сбор
  большего числа кадров с оружием.
"""
)
