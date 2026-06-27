from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from src.utils.paths import CONFUSION_DIR, METRICS_DIR, PLOTS_DIR, ensure_project_dirs


def save_confusion_matrix(cm, labels, title: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _barplot(df: pd.DataFrame, metric: str, output_name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df = df.copy()
    plot_df["experimento"] = plot_df["dataset"] + " - " + plot_df["modelo"]
    sns.barplot(data=plot_df, x="experimento", y=metric, hue="dataset", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Experimento")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / output_name, dpi=160)
    plt.close(fig)


def generate_comparison_plots(metrics_path: Path | None = None) -> None:
    ensure_project_dirs()
    metrics_path = metrics_path or METRICS_DIR / "all_results.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Arquivo de métricas não encontrado: {metrics_path}")

    df = pd.read_csv(metrics_path)
    if df.empty:
        raise ValueError("Arquivo de métricas vazio.")

    _barplot(df, "accuracy", "comparacao_accuracy.png", "Comparação de accuracy")
    _barplot(df, "f1_score", "comparacao_f1_score.png", "Comparação de F1-score")
    _barplot(df, "tempo_treinamento", "comparacao_tempo_treinamento.png", "Tempo de treinamento")

    melted = df.melt(
        id_vars=["dataset", "modelo"],
        value_vars=["precision", "recall", "f1_score"],
        var_name="metrica",
        value_name="valor",
    )
    melted["experimento"] = melted["dataset"] + " - " + melted["modelo"]
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="experimento", y="valor", hue="metrica", ax=ax)
    ax.set_title("Precision, recall e F1-score")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "comparacao_precision_recall_f1.png", dpi=160)
    plt.close(fig)


def save_keras_history(history: dict, output_prefix: str) -> None:
    ensure_project_dirs()
    history_path = PLOTS_DIR / f"{output_prefix}_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    for metric in ["accuracy", "loss"]:
        if metric not in history:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history[metric], label=f"treino {metric}")
        val_key = f"val_{metric}"
        if val_key in history:
            ax.plot(history[val_key], label=f"validação {metric}")
        ax.set_title(f"{output_prefix} - {metric} por época")
        ax.set_xlabel("Época")
        ax.set_ylabel(metric)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"{output_prefix}_{metric}.png", dpi=160)
        plt.close(fig)


def list_confusion_images() -> list[Path]:
    ensure_project_dirs()
    return sorted(CONFUSION_DIR.glob("*.png"))

