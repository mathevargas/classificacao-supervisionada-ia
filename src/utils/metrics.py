from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.utils.paths import METRICS_DIR, ensure_project_dirs


@dataclass
class TimedResult:
    model: Any
    train_time: float
    predict_time: float
    y_pred: np.ndarray


def fit_predict_with_timing(model: Any, x_train: Any, y_train: Any, x_test: Any) -> TimedResult:
    start = time.perf_counter()
    model.fit(x_train, y_train)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = model.predict(x_test)
    predict_time = time.perf_counter() - start
    return TimedResult(model=model, train_time=train_time, predict_time=predict_time, y_pred=y_pred)


def build_metrics_row(
    dataset: str,
    data_type: str,
    model_name: str,
    architecture: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_time: float,
    predict_time: float,
) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    return {
        "dataset": dataset,
        "tipo_dado": data_type,
        "modelo": model_name,
        "arquitetura_ou_hiperparametros": architecture,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tempo_treinamento": train_time,
        "tempo_predicao": predict_time,
    }


def append_metrics(dataset_slug: str, rows: list[dict[str, Any]]) -> None:
    ensure_project_dirs()
    if not rows:
        return

    df = pd.DataFrame(rows)
    dataset_path = METRICS_DIR / f"{dataset_slug}_results.csv"
    df.to_csv(dataset_path, index=False)

    all_path = METRICS_DIR / "all_results.csv"
    if all_path.exists():
        old = pd.read_csv(all_path)
        old = old[old["dataset"] != rows[0]["dataset"]]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(all_path, index=False)


def save_model(model: Any, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def confusion_for(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred)

