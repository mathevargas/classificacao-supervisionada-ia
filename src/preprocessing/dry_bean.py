from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils.paths import RAW_DIR, find_first_existing


DRY_BEAN_FEATURES = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]


def load_dry_bean_dataset(path=None) -> pd.DataFrame:
    if path is None:
        path = find_first_existing(
            [
                RAW_DIR / "dry_bean" / "Dry_Bean_Dataset.xlsx",
                RAW_DIR / "dry_bean" / "Dry_Bean_Dataset.csv",
                RAW_DIR / "dry_bean" / "dry_bean.csv",
            ]
        )
    path = str(path)
    if path.lower().endswith(".xlsx"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def prepare_dry_bean(test_size: float = 0.2, random_state: int = 42):
    df = load_dry_bean_dataset()
    if "Class" not in df.columns:
        raise ValueError("A coluna de rótulo 'Class' não foi encontrada na base Dry Bean.")

    missing = df.isna().sum().sum()
    if missing:
        df = df.dropna()

    x = df.drop(columns=["Class"])
    y = df["Class"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    return {
        "x_train": x_train_scaled,
        "x_test": x_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_names": list(x.columns),
        "missing_values_removed": int(missing),
    }

