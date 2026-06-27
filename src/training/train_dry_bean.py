from __future__ import annotations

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
from src.preprocessing.dry_bean import prepare_dry_bean
from src.utils.metrics import append_metrics, build_metrics_row, confusion_for, fit_predict_with_timing, save_model
from src.utils.paths import CONFUSION_DIR, MODELS_DIR, ensure_project_dirs


DATASET = "Dry Bean Dataset"
DATASET_SLUG = "dry_bean"


def train_random_forests(data):
    configs = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 200, "max_depth": 10},
        {"n_estimators": 300, "max_depth": 20},
    ]
    rows, predictions = [], []
    for index, params in enumerate(configs, start=1):
        model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
        result = fit_predict_with_timing(model, data["x_train"], data["y_train"], data["x_test"])
        name = f"Random Forest config {index}"
        rows.append(
            build_metrics_row(
                DATASET,
                "tabular",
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


def train_sklearn_mlps(data):
    configs = [
        {"hidden_layer_sizes": (64,), "activation": "relu", "max_iter": 300},
        {"hidden_layer_sizes": (128, 64), "activation": "relu", "max_iter": 300},
        {"hidden_layer_sizes": (256, 128, 64), "activation": "relu", "max_iter": 300},
    ]
    rows, predictions = [], []
    for index, params in enumerate(configs, start=1):
        model = MLPClassifier(**params, random_state=42, early_stopping=True)
        result = fit_predict_with_timing(model, data["x_train"], data["y_train"], data["x_test"])
        name = f"MLP scikit-learn {index}"
        rows.append(
            build_metrics_row(
                DATASET,
                "tabular",
                name,
                str(params),
                data["y_test"],
                result.y_pred,
                result.train_time,
                result.predict_time,
            )
        )
        save_model(result.model, MODELS_DIR / DATASET_SLUG / f"mlp_sklearn_{index}.joblib")
        predictions.append((name, result.y_pred, rows[-1]["f1_score"]))
    return rows, predictions


def train_keras_dense(data, epochs: int = 30, batch_size: int = 32):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    num_classes = len(data["label_encoder"].classes_)
    model = keras.Sequential(
        [
            layers.Input(shape=(data["x_train"].shape[1],)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    start = time.perf_counter()
    history = model.fit(
        data["x_train"],
        data["y_train"],
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    probabilities = model.predict(data["x_test"], verbose=0)
    predict_time = time.perf_counter() - start
    y_pred = np.argmax(probabilities, axis=1)

    model.save(MODELS_DIR / DATASET_SLUG / "keras_dense.keras")
    save_keras_history(history.history, "dry_bean_keras_dense")

    row = build_metrics_row(
        DATASET,
        "tabular",
        "Keras densa",
        "Dense(128)+Dropout+Dense(64)+Softmax",
        data["y_test"],
        y_pred,
        train_time,
        predict_time,
    )
    return [row], [("Keras densa", y_pred, row["f1_score"])]


def main():
    ensure_project_dirs()
    data = prepare_dry_bean()
    save_model(data["scaler"], MODELS_DIR / DATASET_SLUG / "scaler.joblib")
    save_model(data["label_encoder"], MODELS_DIR / DATASET_SLUG / "label_encoder.joblib")
    save_model(data["feature_names"], MODELS_DIR / DATASET_SLUG / "feature_names.joblib")

    rows, predictions = [], []
    for trainer in [train_random_forests, train_sklearn_mlps, train_keras_dense]:
        trainer_rows, trainer_predictions = trainer(data)
        rows.extend(trainer_rows)
        predictions.extend(trainer_predictions)

    append_metrics(DATASET_SLUG, rows)
    best_name, best_pred, _ = max(predictions, key=lambda item: item[2])
    cm = confusion_for(data["y_test"], best_pred)
    save_confusion_matrix(
        cm,
        data["label_encoder"].classes_,
        f"Dry Bean - melhor modelo: {best_name}",
        CONFUSION_DIR / "dry_bean_melhor_modelo.png",
    )
    print("Treinamento Dry Bean concluído.")


if __name__ == "__main__":
    main()
