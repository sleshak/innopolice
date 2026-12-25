"""Обучение моделей и сохранение артефактов для веб-приложения.

Запуск (из папки ИА):
    python train_model.py

Скрипт делает то же самое, что ноутбук ИА.ipynb, но без графиков:
готовит данные -> делит на train/eval/holdout -> обучает 5 моделей ->
подбирает порог тревоги -> сохраняет модель и метрики в artifacts/.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# чтобы русский текст нормально печатался и в консоли Windows, и в файл при перенаправлении
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.artifacts import save_all                     # noqa: E402
from src.config import ARTIFACTS_DIR, TARGET           # noqa: E402
from src.data import prepare_data, split_data          # noqa: E402
from src.modeling import pick_threshold, train_models, weapon_scores  # noqa: E402


def main() -> dict:
    print("1. Готовим данные ...")
    df, info = prepare_data()
    print(f"   строк: {len(df)}, оружие: {int(df[TARGET].sum())} ({df[TARGET].mean():.1%}), "
          f"кадров: {df['frame_id'].nunique()}")
    print(f"   таргет восстановлен из разметки: "
          f"max |diff center_x| = {info['target']['max_center_diff']:.5f}")

    print("2. Делим на train / eval / holdout ...")
    splits = split_data(df)
    print(f"   {splits['sizes']}, доля оружия: "
          f"{ {k: round(v, 3) for k, v in splits['weapon_share'].items()} }")

    print("3. Обучаем 5 моделей (eval + 5-фолдовая кросс-валидация) ...")
    fitted, comparison = train_models(splits)
    print(comparison.round(3).to_string())

    best_name = str(comparison.index[0])
    print(f"4. Лучшая модель по F1 на eval: {best_name}")

    print("5. Подбираем порог тревоги по eval ...")
    eval_scores = weapon_scores(fitted[best_name], splits["X_eval"])
    picked = pick_threshold(splits["y_eval"], eval_scores, min_recall=0.95)
    print(f"   порог с максимальным F1: {picked['best_f1']:.2f} "
          f"(F1={picked['best_f1_value']:.3f}, precision={picked['best_f1_precision']:.3f}, "
          f"recall={picked['best_f1_recall']:.3f})")
    print(f"   порог «сначала полнота» (recall >= {picked['min_recall']:.2f}): "
          f"{picked['recall_first']:.2f} (precision={picked['recall_first_precision']:.3f})")

    # порог по умолчанию — порог с максимальным F1 на eval
    threshold_info = {"default": picked["best_f1"], **picked}

    print("6. Сохраняем артефакты ...")
    metrics = save_all(
        df=df,
        splits=splits,
        fitted=fitted,
        comparison=comparison,
        best_name=best_name,
        threshold_info=threshold_info,
        target_info=info["target"],
        cleaning_info=info["cleaning"],
        dataset_info={k: info[k] for k in
                      ("rows", "columns", "weapon", "person", "weapon_share", "frames", "cameras")},
    )

    holdout = metrics["holdout"]
    print(f"7. Контроль на holdout (порог {metrics['threshold']['default']:.2f}): "
          f"accuracy={holdout['accuracy']:.3f}, precision={holdout['precision']:.3f}, "
          f"recall={holdout['recall']:.3f}, f1={holdout['f1']:.3f}, "
          f"roc_auc={holdout['roc_auc']:.3f}, "
          f"алертов {holdout['alerts']} из {holdout['objects']}")
    print(f"\nГотово. Артефакты лежат в {ARTIFACTS_DIR}")
    return metrics


if __name__ == "__main__":
    main()
