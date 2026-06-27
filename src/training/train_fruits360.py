from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.plots import save_confusion_matrix, save_keras_history
from src.preprocessing.fruits360 import prepare_fruits360
from src.utils.metrics import append_metrics, build_metrics_row, confusion_for, fit_predict_with_timing, save_model
from src.utils.paths import CONFUSION_DIR, MODELS_DIR, ensure_project_dirs


DATASET = "Fruits-360 Dataset"
DATASET_SLUG = "fruits360"


def _flatten(data):
    return data.reshape((data.shape[0], -1))


def train_random_forests(data):
    x_train = _flatten(data["x_train"])
    x_test = _flatten(data["x_test"])
    configs = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 200, "max_depth": 10},
        {"n_estimators": 300, "max_depth": 20},
    ]
    rows, predictions = [], []
    for index, params in enumerate(configs, start=1):
        model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
        result = fit_predict_with_timing(model, x_train, data["y_train"], x_test)
        name = f"Random Forest config {index}"
        rows.append(
            build_metrics_row(
                DATASET,
                "imagem",
                name,
                str(params),
                data["y_test"],
                result.y_pred,
                result.train_time,
                result.predict_time,
            )
        )
        save_model(result.model, MODELS_DIR / DATASET_SLUG / f"random_forest_config_{index}.joblib")
        predictions.append((name, result.y_pred, rows[-1]["f1_score"]))
    return rows, predictions


def train_sklearn_mlp(data):
    x_train = _flatten(data["x_train"])
    x_test = _flatten(data["x_test"])
    model = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", max_iter=200, random_state=42, early_stopping=True)
    result = fit_predict_with_timing(model, x_train, data["y_train"], x_test)
    row = build_metrics_row(
        DATASET,
        "imagem",
        "MLP scikit-learn",
        "Imagens vetorizadas + hidden_layer_sizes=(128, 64)",
        data["y_test"],
        result.y_pred,
        result.train_time,
        result.predict_time,
    )
    save_model(result.model, MODELS_DIR / DATASET_SLUG / "mlp_sklearn.joblib")
    return [row], [("MLP scikit-learn", result.y_pred, row["f1_score"])]


def train_cnn(data, epochs: int = 12, batch_size: int = 32):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    num_classes = len(data["label_encoder"].classes_)
    model = keras.Sequential(
        [
            layers.Input(shape=data["x_train"].shape[1:]),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    start = time.perf_counter()
    history = model.fit(
        data["x_train"],
        data["y_train"],
        validation_data=(data["x_val"], data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    probabilities = model.predict(data["x_test"], verbose=0)
    predict_time = time.perf_counter() - start
    y_pred = np.argmax(probabilities, axis=1)

    model.save(MODELS_DIR / DATASET_SLUG / "cnn_fruits360.keras")
    save_keras_history(history.history, "fruits360_cnn")
    row = build_metrics_row(
        DATASET,
        "imagem",
        "CNN Keras",
        "Conv2D+MaxPooling2D x3 + GlobalAveragePooling2D + Dense + Dropout + Softmax",
        data["y_test"],
        y_pred,
        train_time,
        predict_time,
    )
    return [row], [("CNN Keras", y_pred, row["f1_score"])]


def main():
    parser = argparse.ArgumentParser(description="Treina modelos para o Fruits-360.")
    parser.add_argument("--classes", nargs="*", default=None, help="Lista opcional de classes. Ex.: Apple Braeburn Banana")
    parser.add_argument("--max-images-per-class", type=int, default=150)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    ensure_project_dirs()
    data = prepare_fruits360(
        selected_classes=args.classes,
        max_images_per_class=args.max_images_per_class,
        image_size=(args.image_size, args.image_size),
    )
    save_model(data["label_encoder"], MODELS_DIR / DATASET_SLUG / "label_encoder.joblib")

    rows, predictions = [], []
    for trainer in [train_random_forests, train_sklearn_mlp]:
        trainer_rows, trainer_predictions = trainer(data)
        rows.extend(trainer_rows)
        predictions.extend(trainer_predictions)
    cnn_rows, cnn_predictions = train_cnn(data, epochs=args.epochs)
    rows.extend(cnn_rows)
    predictions.extend(cnn_predictions)

    append_metrics(DATASET_SLUG, rows)
    best_name, best_pred, _ = max(predictions, key=lambda item: item[2])
    cm = confusion_for(data["y_test"], best_pred)
    save_confusion_matrix(
        cm,
        data["label_encoder"].classes_,
        f"Fruits-360 - melhor modelo: {best_name}",
        CONFUSION_DIR / "fruits360_melhor_modelo.png",
    )
    print("Treinamento Fruits-360 concluído.")


if __name__ == "__main__":
    main()
