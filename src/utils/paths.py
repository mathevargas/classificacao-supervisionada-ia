from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
PLOTS_DIR = RESULTS_DIR / "plots"


def ensure_project_dirs() -> None:
    """Create the folders used by the training, evaluation and app scripts."""
    folders = [
        RAW_DIR / "dry_bean",
        RAW_DIR / "twitter_sentiment",
        RAW_DIR / "fruits360",
        PROCESSED_DIR,
        MODELS_DIR / "dry_bean",
        MODELS_DIR / "twitter_sentiment",
        MODELS_DIR / "fruits360",
        METRICS_DIR,
        CONFUSION_DIR,
        PLOTS_DIR,
    ]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


def find_first_existing(paths: list[Path]) -> Path:
    for path in paths:
        if path.exists():
            return path
    expected = "\n".join(str(path) for path in paths)
    raise FileNotFoundError(f"Nenhum arquivo encontrado. Caminhos esperados:\n{expected}")

