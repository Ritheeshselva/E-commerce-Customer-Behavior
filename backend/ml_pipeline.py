from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURE_COLUMNS = [
    "age",
    "gender",
    "time_spent_on_website",
    "number_of_pages_visited",
    "device_type",
    "product_category",
]
TARGET_COLUMN = "purchase"



def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load dataset from CSV and normalize column names."""
    df = pd.read_csv(csv_path)
    df.columns = [col.strip().lower() for col in df.columns]

    missing_columns = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    return df



def train_and_save_model(csv_path: Path, model_path: Path) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Train a Random Forest model and save it to disk."""
    df = load_dataset(csv_path)

    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})

    if y.isna().any():
        raise ValueError("Target column contains values other than Yes/No.")

    numeric_features = ["age", "time_spent_on_website", "number_of_pages_visited"]
    categorical_features = ["gender", "device_type", "product_category"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(x, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle: Dict[str, Any] = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
    }
    joblib.dump(bundle, model_path)

    return bundle, df



def load_or_train_model(csv_path: Path, model_path: Path) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Load existing model if available, otherwise train a new one."""
    df = load_dataset(csv_path)

    if model_path.exists():
        bundle = joblib.load(model_path)
        if bundle.get("feature_columns") == FEATURE_COLUMNS:
            return bundle, df

    bundle, df = train_and_save_model(csv_path=csv_path, model_path=model_path)
    return bundle, df



def predict_purchase(bundle: Dict[str, Any], input_data: Dict[str, Any]) -> Dict[str, Any]:
    """Return purchase prediction and confidence score."""
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    input_df = pd.DataFrame([input_data], columns=feature_columns)

    prediction_value = int(model.predict(input_df)[0])
    prediction_label = "Yes" if prediction_value == 1 else "No"

    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        confidence = float(max(probabilities))

    return {
        "prediction": prediction_label,
        "confidence": confidence,
    }
