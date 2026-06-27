from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.utils.paths import METRICS_DIR


def main() -> None:
    input_path = METRICS_DIR / "all_results.csv"
    output_path = METRICS_DIR / "best_models_summary.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {input_path}")

    df = pd.read_csv(input_path)
    best = df.sort_values("f1_score", ascending=False).groupby("dataset", as_index=False).head(1)
    best = best[
        [
            "dataset",
            "tipo_dado",
            "modelo",
            "arquitetura_ou_hiperparametros",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "tempo_treinamento",
            "tempo_predicao",
        ]
    ]
    best.to_csv(output_path, index=False)
    print(f"Resumo dos melhores modelos salvo em: {output_path}")


if __name__ == "__main__":
    main()
