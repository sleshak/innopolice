"""Общие элементы Streamlit-приложения: кэшированная загрузка артефактов и помощники."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from src import artifacts

plt.rcParams.update({
    "figure.autolayout": True,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


# --------------------------------------------------- кэшированное чтение артефактов
@st.cache_data(show_spinner=False)
def metrics() -> dict:
    return artifacts.load_metrics()


@st.cache_data(show_spinner=False)
def comparison() -> pd.DataFrame:
    return artifacts.load_comparison()


@st.cache_data(show_spinner=False)
def features_df() -> pd.DataFrame:
    return artifacts.load_features_df()


@st.cache_data(show_spinner=False)
def eval_predictions() -> pd.DataFrame:
    return artifacts.load_eval_predictions()


@st.cache_data(show_spinner=False)
def holdout_predictions() -> pd.DataFrame:
    return artifacts.load_holdout_predictions()


@st.cache_data(show_spinner=False)
def roc_curves() -> pd.DataFrame:
    return artifacts.load_roc_curves()


@st.cache_data(show_spinner=False)
def feature_importance() -> pd.DataFrame:
    return artifacts.load_feature_importance()


@st.cache_data(show_spinner=False)
def cnn_metrics() -> dict | None:
    return artifacts.load_cnn_metrics()


@st.cache_data(show_spinner=False)
def cnn_history() -> pd.DataFrame | None:
    return artifacts.load_cnn_history()


@st.cache_resource(show_spinner=False)
def trained_model():
    return artifacts.load_model()


# --------------------------------------------------------------- помощники
def require_artifacts() -> None:
    """Если модель ещё не обучена — просим запустить train_model.py и останавливаем страницу."""
    if not artifacts.artifacts_ready():
        st.error(
            "Не найдены артефакты модели (папка `artifacts/`).\n\n"
            "Запустите в папке проекта:\n\n```\npython train_model.py\n```"
        )
        st.stop()


def sidebar_info() -> None:
    """Короткая сводка в сайдбаре на всех страницах."""
    try:
        m = metrics()
    except FileNotFoundError:
        return
    with st.sidebar:
        st.markdown("---")
        st.caption("Тема: детекция оружия на кадрах видеонаблюдения")
        st.caption(f"Модель: **{m['best_model']}**, обучена {m['created_at'][:16]}")
        st.caption(f"Данные: {m['dataset']['rows']} объектов, {m['dataset']['frames']} кадров")


def show_fig(fig) -> None:
    """Показывает matplotlib-график и освобождает память."""
    st.pyplot(fig)
    plt.close(fig)


def plot_confusion(y_true, y_pred, title: str = "Матрица ошибок") -> plt.Figure:
    """Тепловая карта матрицы ошибок (истина — строки, прогноз — столбцы)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["человек", "оружие"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Истина")
    ax.set_title(title)
    ax.grid(False)
    vmax = int(cm.max()) if cm.max() > 0 else 1
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    color="white" if cm[i, j] > vmax / 2 else "black", fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig
