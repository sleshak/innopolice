"""Страница «Результаты моделей»: сравнение, метрики при пороге, важность признаков."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import ui_common as ui
from src.inference import holdout_metrics_at_threshold
from src.modeling import classification_metrics

st.set_page_config(page_title="Результаты моделей · Детекция оружия", layout="wide")
ui.require_artifacts()
ui.sidebar_info()

m = ui.metrics()
comp = ui.comparison()
best = m["best_model"]

st.title("Качество моделей")
st.markdown(
    "Пять моделей обучались на 161 объекте с одинаковым препроцессингом "
    "(StandardScaler для чисел, OneHotEncoder для категорий). В таблице — метрики на eval "
    "(54 объекта, порог 0.5) и средние метрики 5-фолдовой стратифицированной кросс-валидации на train."
)

st.dataframe(comp.round(3), height=210)
st.caption(f"Лучшая модель по F1 на eval — **{best}**. "
           f"Модель с лучшим CV-F1: **{comp['cv_f1_mean'].idxmax()}** "
           f"({comp['cv_f1_mean'].max():.3f} ± {comp.loc[comp['cv_f1_mean'].idxmax(), 'cv_f1_std']:.3f}).")

fig, ax = plt.subplots(figsize=(7.5, 3.2))
f1_sorted = comp["f1"].sort_values()
ax.barh(f1_sorted.index, f1_sorted.values,
        color=["#c0504d" if name == best else "#9db4c0" for name in f1_sorted.index])
ax.set_xlim(0, 1.12)
ax.set_title("F1 на eval по моделям")
ax.grid(axis="y", visible=False)
for i, (name, value) in enumerate(f1_sorted.items()):
    ax.text(value + 0.01, i, f"{value:.3f}", va="center", fontsize=9)
ui.show_fig(fig)

# ---------------------------------------------------- интерактив: порог и модель
st.divider()
st.subheader("Метрики при выбранном пороге (eval)")
ev = ui.eval_predictions()
model_names = [c.replace("score__", "") for c in ev.columns if c.startswith("score__")]

c1, c2 = st.columns([1, 1.5])
model_name = c1.selectbox("Модель", model_names, index=model_names.index(best))
threshold = c2.slider("Порог алерта: score ≥ порога → алерт", 0.05, 0.95,
                      float(m["threshold"]["default"]), 0.01)

score = ev[f"score__{model_name}"]
y_pred = (score >= threshold).astype(int)
mm = classification_metrics(ev["y_true"], y_pred, score)

k = st.columns(6)
k[0].metric("Accuracy", f"{mm['accuracy']:.3f}")
k[1].metric("Precision", f"{mm['precision']:.3f}")
k[2].metric("Recall", f"{mm['recall']:.3f}")
k[3].metric("F1", f"{mm['f1']:.3f}")
k[4].metric("ROC-AUC", f"{mm['roc_auc']:.3f}")
k[5].metric("Доля алертов", f"{y_pred.mean():.0%}")

c_left, c_right = st.columns([1, 1.4])
with c_left:
    ui.show_fig(ui.plot_confusion(ev["y_true"], y_pred,
                                  title=f"{model_name}, порог {threshold:.2f}"))
with c_right:
    roc = ui.roc_curves()
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for name, part in roc.groupby("model"):
        auc = m["models_eval"][name]["roc_auc"]
        ax.plot(part["fpr"], part["tpr"],
                lw=2.2 if name == model_name else 1.2,
                alpha=1.0 if name == model_name else 0.55,
                label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-кривые на eval")
    ax.legend(fontsize=8, loc="lower right")
    ui.show_fig(fig)

# ---------------------------------------------------- контроль на holdout
st.divider()
st.subheader("Контроль на holdout (54 объекта)")
hold = ui.holdout_predictions()
if model_name == best:
    hm = holdout_metrics_at_threshold(hold, threshold)
    st.markdown("Holdout не участвовал ни в обучении, ни в подборе порога — это честная проверка.")
    k = st.columns(5)
    k[0].metric("Accuracy", f"{hm['accuracy']:.3f}")
    k[1].metric("Precision", f"{hm['precision']:.3f}")
    k[2].metric("Recall", f"{hm['recall']:.3f}")
    k[3].metric("F1", f"{hm['f1']:.3f}")
    k[4].metric("Алертов", f"{hm['alerts']} из {hm['objects']}")
    st.caption(f"ROC-AUC на holdout: {hm['roc_auc']:.3f} (от порога не зависит).")
else:
    h = m["holdout"]
    st.info(
        f"На holdout сохранялись предсказания только лучшей модели ({best}). "
        f"При пороге {m['threshold']['default']:.2f} у неё: accuracy {h['accuracy']:.3f}, "
        f"precision {h['precision']:.3f}, recall {h['recall']:.3f}, F1 {h['f1']:.3f}, "
        f"ROC-AUC {h['roc_auc']:.3f}."
    )

# ---------------------------------------------------- важность признаков
st.divider()
c1, c2 = st.columns([1.4, 1])
with c1:
    st.subheader("Важность признаков (RandomForest)")
    imp = ui.feature_importance().head(12)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh(imp["feature"][::-1], imp["importance"][::-1], color="#3b7a57")
    ax.set_title("Топ-12 признаков по важности")
    ax.set_xlabel("важность")
    ax.grid(axis="y", visible=False)
    ui.show_fig(fig)
with c2:
    st.subheader("Что это значит")
    st.markdown(
        """
- **`relative_object_size` (0.33) и `aspect_ratio` (0.23)** — главные признаки:
  оружие мелкое и вытянутое, люди крупнее и «квадратнее».
- Положение рамки (`norm_y_min/max`, `center_y`) даёт ещё ~0.2: оружие чаще
  оказывается в средней части кадра — там, где руки.
- Контекст (камера, освещение, погода, время суток) в сумме меньше 0.05: в этом датасете
  доля оружия по контекстам одинакова, поэтому признаки слабые.
"""
    )

# ---------------------------------------------------- CNN-ветка (если обучена)
cnn = ui.cnn_metrics()
if cnn:
    st.divider()
    st.subheader("Дополнительно: CNN на пикселях рамок (PyTorch)")
    st.markdown(
        f"Вторая ветка (продолжение 2ППА): из кадров вырезаны **{cnn['n_images']} рамок** "
        f"({cnn['weapon_crops']} оружие / {cnn['person_crops']} человек) и уменьшены до "
        f"{cnn['img_size']}×{cnn['img_size']}; сеть из четырёх свёрточных блоков училась "
        f"{cnn['epochs']} эпох на CPU. Train/val разделены **по кадрам** "
        f"({cnn['n_train_frames']} / {cnn['n_val_frames']} кадров, {cnn['n_train']} / {cnn['n_val']} кропов), "
        f"чтобы кропы одного кадра не утекали в обе части; лучшая эпоха — {cnn['best_epoch']}."
    )
    k = st.columns(5)
    k[0].metric("Accuracy", f"{cnn['accuracy']:.3f}")
    k[1].metric("Precision", f"{cnn['precision']:.3f}")
    k[2].metric("Recall", f"{cnn['recall']:.3f}")
    k[3].metric("F1", f"{cnn['f1']:.3f}")
    k[4].metric("ROC-AUC", f"{cnn['roc_auc']:.3f}")

    hist = ui.cnn_history()
    if hist is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
        axes[0].plot(hist["epoch"], hist["train_loss"], marker="o", ms=4, color="#8c6d31")
        axes[0].set_title("Loss на train")
        axes[0].set_xlabel("эпоха")
        for col, color in (("val_f1", "#2f4b7c"), ("val_accuracy", "#3b7a57"),
                           ("val_recall", "#c0504d")):
            axes[1].plot(hist["epoch"], hist[col], marker="o", ms=4, label=col, color=color)
        axes[1].set_title("Метрики на val")
        axes[1].set_xlabel("эпоха")
        axes[1].set_ylim(0, 1.05)
        axes[1].legend(fontsize=9)
        ui.show_fig(fig)
    st.caption(
        f"Вывод: на {cnn['n_val']} val-кропах из {cnn['n_val_frames']} незнакомых кадров CNN даёт "
        f"F1 {cnn['f1']:.3f} (ROC-AUC {cnn['roc_auc']:.3f}) — не хуже табличной модели, но результат "
        "заметно гуляет от эпохи к эпохе, а для инференса нужны сами картинки. Поэтому в продукте "
        "табличная модель: быстрее, объяснимее (важность признаков) и работает на одних координатах "
        "рамки. CNN-ветка — задел на будущее, когда размеченных кадров станет больше."
    )
