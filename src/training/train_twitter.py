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
from src.preprocessing.twitter import prepare_twitter
from src.utils.metrics import append_metrics, build_metrics_row, confusion_for, fit_predict_with_timing, save_model
from src.utils.paths import CONFUSION_DIR, MODELS_DIR, ensure_project_dirs


DATASET = "Twitter US Airline Sentiment"
DATASET_SLUG = "twitter"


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
                "textual",
                name,
                str(params),
                data["y_test"],
                result.y_pred,
                result.train_time,
                result.predict_time,
            )
        )
        save_model(result.model, MODELS_DIR / "twitter_sentiment" / f"random_forest_config_{index}.joblib")
        predictions.append((name, result.y_pred, rows[-1]["f1_score"]))
    return rows, predictions


def train_sklearn_mlps(data):
    configs = [
        {"hidden_layer_sizes": (64,), "activation": "relu", "max_iter": 250},
        {"hidden_layer_sizes": (128, 64), "activation": "relu", "max_iter": 250},
        {"hidden_layer_sizes": (256, 128, 64), "activation": "relu", "max_iter": 250},
    ]
    rows, predictions = [], []
    for index, params in enumerate(configs, start=1):
        model = MLPClassifier(**params, random_state=42, early_stopping=True)
        result = fit_predict_with_timing(model, data["x_train"], data["y_train"], data["x_test"])
        name = f"MLP scikit-learn {index}"
        rows.append(
            build_metrics_row(
                DATASET,
                "textual",
                name,
                str(params),
                data["y_test"],
                result.y_pred,
                result.train_time,
                result.predict_time,
            )
        )
        save_model(result.model, MODELS_DIR / "twitter_sentiment" / f"mlp_sklearn_{index}.joblib")
        predictions.append((name, result.y_pred, rows[-1]["f1_score"]))
    return rows, predictions


def train_keras_dense(data, epochs: int = 15, batch_size: int = 32):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    x_train = data["x_train"].toarray()
    x_test = data["x_test"].toarray()
    num_classes = len(data["label_encoder"].classes_)

    model = keras.Sequential(
        [
            layers.Input(shape=(x_train.shape[1],)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    start = time.perf_counter()
    history = model.fit(x_train, data["y_train"], validation_split=0.15, epochs=epochs, batch_size=batch_size, verbose=1)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    probabilities = model.predict(x_test, verbose=0)
    predict_time = time.perf_counter() - start
    y_pred = np.argmax(probabilities, axis=1)

    model.save(MODELS_DIR / "twitter_sentiment" / "keras_dense.keras")
    save_keras_history(history.history, "twitter_keras_dense")
    row = build_metrics_row(
        DATASET,
        "textual",
        "Keras densa",
        "TF-IDF + Dense(128)+Dropout+Dense(64)+Softmax",
        data["y_test"],
        y_pred,
        train_time,
        predict_time,
    )
    return [row], [("Keras densa", y_pred, row["f1_score"])]


def main():
    ensure_project_dirs()
    data = prepare_twitter()
    save_model(data["vectorizer"], MODELS_DIR / "twitter_sentiment" / "tfidf_vectorizer.joblib")
    save_model(data["label_encoder"], MODELS_DIR / "twitter_sentiment" / "label_encoder.joblib")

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
        f"Twitter - melhor modelo: {best_name}",
        CONFUSION_DIR / "twitter_melhor_modelo.png",
    )
    print("Treinamento Twitter concluído.")


if __name__ == "__main__":
    main()
