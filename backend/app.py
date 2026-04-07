from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from ml_pipeline import load_or_train_model, predict_purchase

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "ecommerce_customer_behavior_v2.csv"
MODEL_PATH = BASE_DIR / "backend" / "model" / "customer_behavior_model.pkl"
TEMPLATE_DIR = BASE_DIR / "frontend" / "templates"
STATIC_DIR = BASE_DIR / "frontend" / "static"

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR),
    static_url_path="/static",
)

MODEL_BUNDLE, DATAFRAME = load_or_train_model(csv_path=DATASET_PATH, model_path=MODEL_PATH)


def build_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Build summary KPI cards for the dashboard."""
    kpi_df = df.copy()
    kpi_df["purchase"] = kpi_df["purchase"].astype(str).str.strip().str.lower()
    kpi_df["time_spent_on_website"] = pd.to_numeric(kpi_df["time_spent_on_website"], errors="coerce")
    kpi_df["number_of_pages_visited"] = pd.to_numeric(kpi_df["number_of_pages_visited"], errors="coerce")

    purchased_df = kpi_df[kpi_df["purchase"] == "yes"]
    top_city = (
        purchased_df["city"].astype(str).str.strip().str.title().value_counts().idxmax()
        if not purchased_df.empty
        else "N/A"
    )

    return {
        "total_customers": int(len(kpi_df)),
        "conversion_rate": round(float((kpi_df["purchase"] == "yes").mean() * 100), 2),
        "avg_time_spent": round(float(kpi_df["time_spent_on_website"].mean()), 2),
        "avg_pages_visited": round(float(kpi_df["number_of_pages_visited"].mean()), 2),
        "top_purchased_city": top_city,
    }


def build_model_metrics(bundle: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate model performance on current dataset for dashboard transparency."""
    model = bundle["model"]
    features = bundle["feature_columns"]

    x = df[features].copy()
    y_true = df["purchase"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    y_pred = model.predict(x)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0) * 100), 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0) * 100), 2),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0) * 100), 2),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def build_feature_importance(bundle: Dict[str, Any], top_n: int = 12) -> Dict[str, Any]:
    """Return sorted feature importances for Random Forest model."""
    model = bundle["model"]
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    if not hasattr(classifier, "feature_importances_"):
        return {"labels": [], "values": []}

    feature_names = preprocessor.get_feature_names_out().tolist()
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]
    importance_values = classifier.feature_importances_.tolist()

    ranked_pairs = sorted(
        zip(clean_names, importance_values),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]

    return {
        "labels": [name for name, _ in ranked_pairs],
        "values": [round(float(value * 100), 2) for _, value in ranked_pairs],
    }



def build_chart_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Create chart-friendly data for the frontend."""
    chart_df = df.copy()
    chart_df["purchase"] = chart_df["purchase"].astype(str).str.strip().str.title()
    purchased_df = chart_df[chart_df["purchase"] == "Yes"].copy()

    # Chart 1: Purchase vs Non-Purchase
    purchase_counts = chart_df["purchase"].value_counts()

    # Chart 2: Customer distribution by gender
    gender_counts = chart_df["gender"].astype(str).str.strip().str.title().value_counts()

    # Chart 3: Relationship between time spent and purchase behavior (purchase rate)
    time_df = chart_df[["time_spent_on_website", "purchase"]].copy()
    time_df["time_spent_on_website"] = pd.to_numeric(time_df["time_spent_on_website"], errors="coerce")
    time_df = time_df.dropna(subset=["time_spent_on_website"])
    time_df["purchased_flag"] = (time_df["purchase"].str.lower() == "yes").astype(int)

    bins = [0, 10, 20, 30, 40, 50, 60]
    labels = ["0-10", "11-20", "21-30", "31-40", "41-50", "51-60"]
    time_df["time_bucket"] = pd.cut(
        time_df["time_spent_on_website"], bins=bins, labels=labels, include_lowest=True
    )

    line_series = (
        time_df.groupby("time_bucket", observed=False)["purchased_flag"].mean().fillna(0) * 100
    )

    city_counts = (
        purchased_df["city"].astype(str).str.strip().str.title().value_counts().head(10)
    )

    payment_counts = (
        purchased_df["payment_method"].astype(str).str.strip().str.title().value_counts()
    )

    category_counts = (
        purchased_df["product_category"].astype(str).str.strip().str.title().value_counts()
    )

    age_df = chart_df[["age", "purchase"]].copy()
    age_df["age"] = pd.to_numeric(age_df["age"], errors="coerce")
    age_df = age_df.dropna(subset=["age"])
    age_df["purchased_flag"] = (age_df["purchase"].str.lower() == "yes").astype(int)

    age_bins = [17, 24, 34, 44, 54, 65]
    age_labels = ["18-24", "25-34", "35-44", "45-54", "55-65"]
    age_df["age_group"] = pd.cut(age_df["age"], bins=age_bins, labels=age_labels, include_lowest=True)
    age_purchase_rate = (
        age_df.groupby("age_group", observed=False)["purchased_flag"].mean().fillna(0) * 100
    )

    return {
        "bar": {
            "labels": purchase_counts.index.tolist(),
            "values": purchase_counts.values.tolist(),
        },
        "pie": {
            "labels": gender_counts.index.tolist(),
            "values": gender_counts.values.tolist(),
        },
        "line": {
            "labels": line_series.index.astype(str).tolist(),
            "values": [round(float(value), 2) for value in line_series.values.tolist()],
        },
        "city": {
            "labels": city_counts.index.tolist(),
            "values": city_counts.values.tolist(),
        },
        "payment": {
            "labels": payment_counts.index.tolist(),
            "values": payment_counts.values.tolist(),
        },
        "age": {
            "labels": age_purchase_rate.index.astype(str).tolist(),
            "values": [round(float(value), 2) for value in age_purchase_rate.values.tolist()],
        },
        "category": {
            "labels": category_counts.index.tolist(),
            "values": category_counts.values.tolist(),
        },
    }


@app.route("/", methods=["GET"])
def home() -> str:
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict() -> Any:
    data = request.get_json(silent=True) or request.form.to_dict()

    try:
        input_data = {
            "age": float(data.get("age")),
            "gender": str(data.get("gender")),
            "time_spent_on_website": float(data.get("time_spent_on_website")),
            "number_of_pages_visited": float(data.get("number_of_pages_visited")),
            "device_type": str(data.get("device_type")),
            "product_category": str(data.get("product_category")),
        }
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid input. Please fill all fields correctly."}), 400

    prediction_result = predict_purchase(MODEL_BUNDLE, input_data)
    confidence_score = round((prediction_result["confidence"] or 0) * 100, 2)

    return jsonify(
        {
            "prediction": prediction_result["prediction"],
            "confidence": confidence_score,
        }
    )


@app.route("/chart-data", methods=["GET"])
def chart_data() -> Any:
    return jsonify(build_chart_data(DATAFRAME))


@app.route("/dashboard-data", methods=["GET"])
def dashboard_data() -> Any:
    """Provide KPI cards, metrics, feature importance, and recent predictions."""
    return jsonify(
        {
            "kpis": build_kpis(DATAFRAME),
            "metrics": build_model_metrics(MODEL_BUNDLE, DATAFRAME),
            "feature_importance": build_feature_importance(MODEL_BUNDLE),
        }
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
