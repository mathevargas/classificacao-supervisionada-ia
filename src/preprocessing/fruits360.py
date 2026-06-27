from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.utils.paths import RAW_DIR


def _resolve_fruits_root(path=None) -> Path:
    root = Path(path) if path else RAW_DIR / "fruits360"
    if not root.exists():
        raise FileNotFoundError(f"Pasta Fruits-360 não encontrada: {root}")
    return root


def _image_root(root: Path, preferred: str) -> Path:
    candidates = [root / preferred, root / "fruits-360_dataset" / "fruits-360" / preferred]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Pasta '{preferred}' não encontrada dentro de {root}.")


def load_fruits_images(
    root=None,
    split_folder: str = "Training",
    selected_classes: list[str] | None = None,
    max_images_per_class: int | None = 150,
    image_size: tuple[int, int] = (64, 64),
):
    root = _resolve_fruits_root(root)
    image_root = _image_root(root, split_folder)

    class_dirs = sorted([path for path in image_root.iterdir() if path.is_dir()])
    if selected_classes:
        selected = set(selected_classes)
        class_dirs = [path for path in class_dirs if path.name in selected]
    if not class_dirs:
        raise ValueError("Nenhuma classe de imagem encontrada para Fruits-360.")

    images, labels = [], []
    for class_dir in class_dirs:
        files = sorted(
            [
                *class_dir.glob("*.jpg"),
                *class_dir.glob("*.jpeg"),
                *class_dir.glob("*.png"),
            ]
        )
        if max_images_per_class:
            files = files[:max_images_per_class]
        for file_path in files:
            image = cv2.imread(str(file_path))
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, image_size)
            images.append(image.astype("float32") / 255.0)
            labels.append(class_dir.name)

    if not images:
        raise ValueError("Nenhuma imagem válida foi carregada.")
    return np.array(images), np.array(labels)


def prepare_fruits360(
    selected_classes: list[str] | None = None,
    max_images_per_class: int | None = 150,
    image_size: tuple[int, int] = (64, 64),
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
):
    x, labels = load_fruits_images(
        selected_classes=selected_classes,
        max_images_per_class=max_images_per_class,
        image_size=image_size,
    )
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    relative_val_size = val_size / (1 - test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=y_train_val,
    )

    return {
        "x_train": x_train,
        "x_val": x_val,
        "x_test": x_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "label_encoder": label_encoder,
        "image_size": image_size,
    }
