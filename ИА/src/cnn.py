"""Дополнительный эксперимент: свёрточная сеть (CNN) на самих пикселях рамок.

Вторая ветка проекта (продолжение 2ППА). Детектор уже нашёл рамку — CNN смотрит
на вырезанный из кадра кроп и отвечает «оружие или человек». Кропы берутся из
картинок рядом с проектом (папка images), координаты — из txt-разметки YOLO.

Почему не «кадр целиком»: в 130 из 141 кадра есть оружие (92%), поэтому задача
«есть ли оружие на кадре» решается константой. Кропов же 269 штук, и классы
сбалансированы (130 оружие / 139 человек), а разбиение на train/val делаем
по кадрам, чтобы кропы одного кадра не утекали в обе части.

Веб-приложение этот эксперимент не использует (только показывает метрики,
если они посчитаны): основной сервис построен на табличных признаках рамки.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import CNN_HISTORY_FILE, CNN_METRICS_FILE, artifact_path
from .config import LABELS_DIR, RANDOM_STATE, find_images_dir

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def parse_labels(labels_dir: Path = LABELS_DIR) -> list[dict]:
    """Все объекты из txt-разметки: кадр, класс и рамка в нормированных координатах."""
    rows: list[dict] = []
    for fp in sorted(Path(labels_dir).glob("*.txt")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                rows.append({
                    "frame": fp.stem,
                    "class_id": int(parts[0]),
                    "x_center": float(parts[1]),
                    "y_center": float(parts[2]),
                    "width": float(parts[3]),
                    "height": float(parts[4]),
                })
    return rows


def _resolve_image(stem: str, images_dir: Path) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def crops_available() -> tuple[int, Path | None]:
    """Сколько объектов в разметке и найдена ли папка с картинками."""
    return len(parse_labels()), find_images_dir()


def load_crops(img_size: int = 96, labels_dir: Path = LABELS_DIR,
               images_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Вырезает рамки из кадров и уменьшает их до img_size x img_size (нормировка в [-1, 1]).

    Возвращает: картинки, классы (0 — человек, 1 — оружие), группы (имя кадра для
    разбиения train/val) и имена объектов вида «frame_0001_0».
    """
    from PIL import Image

    if images_dir is None:
        images_dir = find_images_dir()
    if images_dir is None:
        raise FileNotFoundError("Папка с кадрами не найдена — CNN-эксперимент пропускаем")

    by_frame: dict[str, list[dict]] = {}
    for row in parse_labels(labels_dir):
        by_frame.setdefault(row["frame"], []).append(row)

    arrays, targets, groups, names = [], [], [], []
    for frame, objects in by_frame.items():
        path = _resolve_image(frame, images_dir)
        if path is None:
            continue
        with Image.open(path) as img:
            img = img.convert("RGB")
            width_px, height_px = img.size
            for i, obj in enumerate(objects):
                x0 = int(round((obj["x_center"] - obj["width"] / 2) * width_px))
                x1 = int(round((obj["x_center"] + obj["width"] / 2) * width_px))
                y0 = int(round((obj["y_center"] - obj["height"] / 2) * height_px))
                y1 = int(round((obj["y_center"] + obj["height"] / 2) * height_px))
                x0, y0 = max(x0, 0), max(y0, 0)
                x1, y1 = min(x1, width_px), min(y1, height_px)
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                crop = img.crop((x0, y0, x1, y1)).resize((img_size, img_size))
                arr = np.asarray(crop, dtype=np.float32) / 255.0
                arrays.append((arr - 0.5) / 0.5)
                targets.append(int(obj["class_id"]))
                groups.append(frame)
                names.append(f"{frame}_{i}")

    if not arrays:
        raise FileNotFoundError("Не удалось вырезать ни одной рамки — проверьте папку с кадрами")

    return (np.stack(arrays), np.array(targets, dtype=np.int64),
            np.array(groups), names)


def _build_net():
    """Небольшая CNN: 4 свёрточных блока + глобальный пулинг + один нейрон на выходе."""
    import torch.nn as nn

    class CropCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 1))

        def forward(self, x):
            return self.head(self.features(x)).squeeze(1)

    return CropCNN()


def train_cnn(*, epochs: int = 12, img_size: int = 96, batch_size: int = 16,
              val_size: float = 0.25, lr: float = 1e-3, weight_decay: float = 1e-4,
              seed: int = RANDOM_STATE, verbose: bool = True) -> dict:
    """Обучает CNN «кроп рамки -> оружие» и сохраняет историю/метрики в artifacts/.

    Разбиение train/val — по кадрам (GroupShuffleSplit): кропы одного кадра целиком
    попадают только в одну часть, иначе метрики были бы завышены.
    """
    import torch
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    images, targets, groups, names = load_crops(img_size)
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    idx_train, idx_val = next(splitter.split(images, targets, groups))

    if len(set(targets[idx_train])) < 2 or len(set(targets[idx_val])) < 2:
        raise ValueError("В train или val остался один класс — увеличьте выборку")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_net().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(images[idx_train]).permute(0, 3, 1, 2),
        torch.from_numpy(targets[idx_train].astype(np.float32)),
    )
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    X_val = torch.from_numpy(images[idx_val]).permute(0, 3, 1, 2).to(device)
    y_val = targets[idx_val]

    history: list[dict] = []
    best_state = None
    best_f1 = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            if torch.rand(1).item() < 0.5:                     # аугментация: отражение по горизонтали
                xb = torch.flip(xb, dims=[3])
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(X_val)).cpu().numpy()
        pred = (probs >= 0.5).astype(int)

        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(idx_train),
            "val_accuracy": float(accuracy_score(y_val, pred)),
            "val_precision": float(precision_score(y_val, pred, zero_division=0)),
            "val_recall": float(recall_score(y_val, pred, zero_division=0)),
            "val_f1": float(f1_score(y_val, pred, zero_division=0)),
            "val_roc_auc": float(roc_auc_score(y_val, probs)) if len(set(y_val)) > 1 else float("nan"),
        }
        history.append(row)

        if row["val_f1"] > best_f1:                            # запоминаем лучшую эпоху по F1
            best_f1 = row["val_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if verbose:
            print(f"эпоха {epoch:2d}/{epochs} | loss={row['train_loss']:.3f} | "
                  f"val_acc={row['val_accuracy']:.3f} | val_f1={row['val_f1']:.3f} | "
                  f"val_auc={row['val_roc_auc']:.3f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_val)).cpu().numpy()
    pred = (probs >= 0.5).astype(int)

    metrics = {
        "task": "crop_weapon_vs_person",
        "n_images": int(len(targets)),
        "weapon_crops": int(targets.sum()),
        "person_crops": int((targets == 0).sum()),
        "n_frames": int(len(set(groups))),
        "n_train": int(len(idx_train)),
        "n_val": int(len(idx_val)),
        "n_train_frames": int(len(set(groups[idx_train]))),
        "n_val_frames": int(len(set(groups[idx_val]))),
        "img_size": img_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "device": str(device),
        "split": "GroupShuffleSplit по кадрам",
        "best_epoch": int(max(history, key=lambda r: r["val_f1"])["epoch"]),
        "accuracy": float(accuracy_score(y_val, pred)),
        "precision": float(precision_score(y_val, pred, zero_division=0)),
        "recall": float(recall_score(y_val, pred, zero_division=0)),
        "f1": float(f1_score(y_val, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, probs)) if len(set(y_val)) > 1 else float("nan"),
    }

    history_df = pd.DataFrame(history)
    history_df.round(4).to_csv(artifact_path(CNN_HISTORY_FILE), index=False)
    artifact_path(CNN_METRICS_FILE).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    model.cpu()
    torch.save(best_state, artifact_path("cnn_crops_model.pt"))

    return {
        "metrics": metrics,
        "history": history_df,
        "val_true": y_val,
        "val_probs": probs,
        "val_names": [names[i] for i in idx_val],
    }
