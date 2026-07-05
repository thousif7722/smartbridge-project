from __future__ import annotations

import os
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / "reports" / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.model_utils import (
    DATASET_PATH,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_PATH,
    LABEL_ENCODER_PATH,
    MODEL_DIR,
    MODEL_PATH,
)


REPORTS_DIR = BASE_DIR / "reports"


def save_pickle(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(value, file)


def generate_eda_charts(df: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    sns.histplot(df["hdi_score"], kde=True, color="#0f6fff")
    plt.title("HDI Score Distribution")
    plt.xlabel("HDI Score")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "hdi_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.heatmap(df[FEATURE_COLUMNS + ["hdi_score"]].corr(), annot=True, cmap="YlGnBu")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="gni_per_capita",
        y="hdi_score",
        hue="hdi_category",
        palette="viridis",
    )
    plt.title("GNI per Capita vs HDI Score")
    plt.xlabel("GNI per Capita")
    plt.ylabel("HDI Score")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "gni_vs_hdi.png", dpi=160)
    plt.close()


def train_and_save_model() -> dict[str, float]:
    df = pd.read_csv(DATASET_PATH)

    df = df.drop_duplicates()
    df[FEATURE_COLUMNS + ["hdi_score"]] = df[FEATURE_COLUMNS + ["hdi_score"]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    df[FEATURE_COLUMNS + ["hdi_score"]] = df[FEATURE_COLUMNS + ["hdi_score"]].fillna(
        df[FEATURE_COLUMNS + ["hdi_score"]].mean(numeric_only=True)
    )

    label_encoder = LabelEncoder()
    label_encoder.fit(df["hdi_category"])

    x = df[FEATURE_COLUMNS]
    y = df["hdi_score"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
    )

    model = LinearRegression()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    mse = mean_squared_error(y_test, predictions)
    metrics = {
        "r2_score": round(float(r2_score(y_test, predictions)), 4),
        "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(mse ** 0.5), 4),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_pickle(model, MODEL_PATH)
    save_pickle(label_encoder, LABEL_ENCODER_PATH)
    save_pickle(FEATURE_COLUMNS, FEATURE_COLUMNS_PATH)

    generate_eda_charts(df)

    return metrics


if __name__ == "__main__":
    training_metrics = train_and_save_model()
    print("Model trained and saved successfully.")
    for metric, value in training_metrics.items():
        print(f"{metric}: {value}")
