from __future__ import annotations

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.utils.paths import RAW_DIR, find_first_existing


def clean_tweet(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-zA-ZÀ-ÿ0-9\s#]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_twitter_dataset(path=None) -> pd.DataFrame:
    if path is None:
        path = find_first_existing(
            [
                RAW_DIR / "twitter_sentiment" / "Tweets.csv",
                RAW_DIR / "twitter_sentiment" / "twitter_airline_sentiment.csv",
                RAW_DIR / "twitter_sentiment" / "twitter.csv",
            ]
        )
    return pd.read_csv(path)


def prepare_twitter(max_features: int = 5000, test_size: float = 0.2, random_state: int = 42):
    df = load_twitter_dataset()
    required = {"text", "airline_sentiment"}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing_columns)}")

    df = df[["text", "airline_sentiment"]].dropna().copy()
    df["text_clean"] = df["text"].map(clean_tweet)
    df = df[df["text_clean"].str.len() > 0]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["airline_sentiment"])

    x_train_text, x_test_text, y_train, y_test = train_test_split(
        df["text_clean"],
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(x_train_text)
    x_test = vectorizer.transform(x_test_text)

    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "vectorizer": vectorizer,
        "label_encoder": label_encoder,
        "x_train_text": x_train_text,
        "x_test_text": x_test_text,
    }

