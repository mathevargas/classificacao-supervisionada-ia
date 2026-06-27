from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import RAW_DIR, ensure_project_dirs


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    print(f"Arquivo salvo em: {target}")


def _copy_tree(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    print(f"Pasta salva em: {target}")


def download_dry_bean() -> None:
    from ucimlrepo import fetch_ucirepo

    dry_bean = fetch_ucirepo(id=602)
    features = dry_bean.data.features
    targets = dry_bean.data.targets
    df = pd.concat([features, targets], axis=1)
    output = RAW_DIR / "dry_bean" / "Dry_Bean_Dataset.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Dry Bean salvo em: {output}")


def download_twitter() -> None:
    import kagglehub

    dataset_path = Path(kagglehub.dataset_download("crowdflower/twitter-airline-sentiment"))
    candidates = list(dataset_path.rglob("Tweets.csv"))
    if not candidates:
        raise FileNotFoundError(f"Tweets.csv não encontrado em {dataset_path}")
    _copy_file(candidates[0], RAW_DIR / "twitter_sentiment" / "Tweets.csv")


def download_fruits360() -> None:
    import kagglehub

    dataset_path = Path(kagglehub.dataset_download("moltean/fruits"))
    candidates = [path for path in dataset_path.rglob("Training") if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"Pasta Training não encontrada em {dataset_path}")
    _copy_tree(candidates[0], RAW_DIR / "fruits360" / "Training")


def main() -> None:
    parser = argparse.ArgumentParser(description="Baixa datasets usados no projeto.")
    parser.add_argument(
        "dataset",
        choices=["dry_bean", "twitter", "fruits360", "all"],
        help="Dataset que deve ser baixado.",
    )
    args = parser.parse_args()
    ensure_project_dirs()

    if args.dataset in ["dry_bean", "all"]:
        download_dry_bean()
    if args.dataset in ["twitter", "all"]:
        download_twitter()
    if args.dataset in ["fruits360", "all"]:
        download_fruits360()


if __name__ == "__main__":
    main()
