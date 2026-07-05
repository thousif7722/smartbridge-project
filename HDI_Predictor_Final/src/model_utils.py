from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "data" / "hdi_dataset.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "hdi_model.pkl"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"

FEATURE_COLUMNS = [
    "life_expectancy",
    "mean_years_schooling",
    "expected_years_schooling",
    "gni_per_capita",
]

FEATURE_LABELS = {
    "life_expectancy": "Life Expectancy",
    "mean_years_schooling": "Mean Years of Schooling",
    "expected_years_schooling": "Expected Years of Schooling",
    "gni_per_capita": "GNI per Capita",
}

INPUT_RULES = {
    "life_expectancy": {
        "min": 30.0,
        "max": 100.0,
        "unit": "years",
        "help": "Typical range: 50 to 85 years.",
    },
    "mean_years_schooling": {
        "min": 0.0,
        "max": 20.0,
        "unit": "years",
        "help": "Average years completed by adults.",
    },
    "expected_years_schooling": {
        "min": 0.0,
        "max": 25.0,
        "unit": "years",
        "help": "Expected years of education for children.",
    },
    "gni_per_capita": {
        "min": 100.0,
        "max": 150000.0,
        "unit": "USD",
        "help": "Gross National Income per person.",
    },
}

SAMPLE_INPUTS = [
    {
        "name": "Very High HDI Sample",
        "country_name": "Sampleland",
        "life_expectancy": 82.4,
        "mean_years_schooling": 12.9,
        "expected_years_schooling": 17.2,
        "gni_per_capita": 52000,
    },
    {
        "name": "Medium HDI Sample",
        "country_name": "Developia",
        "life_expectancy": 69.4,
        "mean_years_schooling": 6.6,
        "expected_years_schooling": 11.8,
        "gni_per_capita": 6200,
    },
    {
        "name": "Low HDI Sample",
        "country_name": "Emergia",
        "life_expectancy": 58.6,
        "mean_years_schooling": 3.4,
        "expected_years_schooling": 8.8,
        "gni_per_capita": 1600,
    },
]


def ensure_model_artifacts() -> None:
    missing = [
        path
        for path in (MODEL_PATH, LABEL_ENCODER_PATH, FEATURE_COLUMNS_PATH)
        if not path.exists()
    ]
    if missing:
        from train_model import train_and_save_model

        train_and_save_model()
        load_artifacts.cache_clear()


def load_pickle(path: Path) -> Any:
    with path.open("rb") as file:
        return pickle.load(file)


@lru_cache(maxsize=1)
def load_artifacts() -> dict[str, Any]:
    ensure_model_artifacts()
    return {
        "model": load_pickle(MODEL_PATH),
        "label_encoder": load_pickle(LABEL_ENCODER_PATH),
        "feature_columns": load_pickle(FEATURE_COLUMNS_PATH),
    }


@lru_cache(maxsize=1)
def dataset_summary() -> dict[str, Any]:
    df = pd.read_csv(DATASET_PATH)
    return {
        "countries": int(df["country"].nunique()),
        "records": int(len(df)),
        "avg_hdi": round(float(df["hdi_score"].mean()), 3),
        "highest_country": str(df.sort_values("hdi_score", ascending=False).iloc[0]["country"]),
        "feature_ranges": {
            column: {
                "min": float(df[column].min()),
                "max": float(df[column].max()),
            }
            for column in FEATURE_COLUMNS
        },
    }


def validate_prediction_input(form: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    cleaned: dict[str, Any] = {}
    errors: list[str] = []

    country_name = str(form.get("country_name", "")).strip()
    if not country_name:
        errors.append("Country name is required.")
    elif len(country_name) > 80:
        errors.append("Country name must be less than 80 characters.")
    cleaned["country_name"] = country_name

    for column, rules in INPUT_RULES.items():
        raw_value = str(form.get(column, "")).strip().replace(",", "")
        label = FEATURE_LABELS[column]

        if not raw_value:
            errors.append(f"{label} is required.")
            continue

        try:
            value = float(raw_value)
        except ValueError:
            errors.append(f"{label} must be a valid number.")
            continue

        if value < rules["min"] or value > rules["max"]:
            errors.append(
                f"{label} must be between {rules['min']:g} and {rules['max']:g}."
            )
            continue

        cleaned[column] = value

    return cleaned, errors


def classify_hdi(score: float) -> str:
    if score >= 0.800:
        return "Very High"
    if score >= 0.700:
        return "High"
    if score >= 0.550:
        return "Medium"
    return "Low"


def recommendation_for_category(category: str) -> str:
    recommendations = {
        "Very High": (
            "Maintain strong education, healthcare, and income policies while focusing "
            "on inclusive growth and sustainability."
        ),
        "High": (
            "Improve advanced education access and income quality to move toward the "
            "very high development band."
        ),
        "Medium": (
            "Prioritize healthcare coverage, school completion, and stable income "
            "programs to accelerate human development."
        ),
        "Low": (
            "Focus urgently on basic healthcare, primary and secondary education, "
            "poverty reduction, and employment generation."
        ),
    }
    return recommendations.get(category, recommendations["Low"])


def estimate_confidence(values: dict[str, Any]) -> int:
    summary = dataset_summary()
    ranges = summary["feature_ranges"]
    penalties = 0.0

    for column in FEATURE_COLUMNS:
        value = float(values[column])
        low = ranges[column]["min"]
        high = ranges[column]["max"]
        width = max(high - low, 1.0)
        center = (low + high) / 2
        distance_ratio = abs(value - center) / (width / 2)
        penalties += max(0.0, distance_ratio - 0.65) * 7

    confidence = int(round(94 - penalties))
    return int(np.clip(confidence, 62, 96))


def predict_hdi(values: dict[str, Any]) -> dict[str, Any]:
    artifacts = load_artifacts()
    feature_columns = artifacts["feature_columns"]
    model = artifacts["model"]

    input_frame = pd.DataFrame([{column: float(values[column]) for column in feature_columns}])
    raw_score = float(model.predict(input_frame)[0])
    score = float(np.clip(raw_score, 0.0, 1.0))
    category = classify_hdi(score)

    return {
        "country_name": values["country_name"],
        "score": round(score, 3),
        "score_percent": round(score * 100, 1),
        "category": category,
        "confidence": estimate_confidence(values),
        "recommendation": recommendation_for_category(category),
        "inputs": {
            FEATURE_LABELS[column]: values[column]
            for column in feature_columns
        },
    }

