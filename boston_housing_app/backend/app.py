"""
Boston Housing Price Predictor — Flask REST API Backend
========================================================
Trains 4 ML models on startup and exposes REST endpoints.

Endpoints:
  POST /api/predict          — predict house price
  GET  /api/models           — model names + metrics
  GET  /api/data/stats       — dataset statistics
  GET  /api/data/scatter     — scatter data (features vs MEDV)
  GET  /api/data/actual_vs_predicted — actual vs predicted for selected model
"""

from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeRegressor

# ─────────────────────────── constants ─────────────────────────────
FEATURES = ["RM", "LSTAT", "PTRATIO"]
TARGET = "MEDV"

FEATURE_DESCRIPTIONS = {
    "RM": "Average number of rooms per dwelling",
    "LSTAT": "% of lower-status workers in the neighbourhood",
    "PTRATIO": "Student-to-teacher ratio",
}

# CSV lives one level up, in the p1 folder
CSV_PATH = Path(__file__).resolve().parent.parent.parent / "housing.csv"

# ─────────────────────────── Flask app ─────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow all origins (frontend served as file://)

# ─────────────────────────── ML pipeline ───────────────────────────

def load_data():
    return pd.read_csv(CSV_PATH)


def train_all_models():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    # Decision Tree with GridSearchCV
    dt_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        param_grid={"max_depth": [3, 4, 5, 6, 7, 8]},
        cv=5,
        scoring="r2",
    )
    dt_grid.fit(X_train, y_train)
    dt = dt_grid.best_estimator_

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)

    # Gradient Boosting
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    gb.fit(X_train, y_train)

    models = {
        "Linear Regression": lr,
        "Decision Tree": dt,
        "Random Forest": rf,
        "Gradient Boosting": gb,
    }

    metrics = {}
    predictions_store = {}
    for name, mdl in models.items():
        y_pred = mdl.predict(X_test)
        predictions_store[name] = {
            "actual": y_test.tolist(),
            "predicted": y_pred.tolist(),
        }
        metrics[name] = {
            "r2": round(r2_score(y_test, y_pred), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2),
            "mae": round(float(mean_absolute_error(y_test, y_pred)), 2),
        }

    # Feature importances for tree-based models
    importances = {}
    for name, mdl in models.items():
        if hasattr(mdl, "feature_importances_"):
            importances[name] = {
                feat: round(float(imp), 4)
                for feat, imp in zip(FEATURES, mdl.feature_importances_)
            }

    return models, metrics, predictions_store, importances, (X_test, y_test)


print("⏳  Training models…")
MODELS, METRICS, PREDICTIONS, IMPORTANCES, (X_TEST, Y_TEST) = train_all_models()
DF = load_data()
print("✅  Models ready.")


# ─────────────────────────── API routes ────────────────────────────

@app.route("/api/predict", methods=["POST"])
def predict():
    body = request.get_json(force=True)
    try:
        rm = float(body["rm"])
        lstat = float(body["lstat"])
        ptratio = float(body["ptratio"])
        model_name = body.get("model", "Random Forest")
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    if model_name not in MODELS:
        return jsonify({"error": f"Unknown model: {model_name}"}), 400

    model = MODELS[model_name]
    X_input = pd.DataFrame([{"RM": rm, "LSTAT": lstat, "PTRATIO": ptratio}])
    prediction = float(model.predict(X_input)[0])

    return jsonify({
        "model": model_name,
        "prediction": round(prediction, 2),
        "inputs": {"rm": rm, "lstat": lstat, "ptratio": ptratio},
        "metrics": METRICS[model_name],
    })


@app.route("/api/models", methods=["GET"])
def get_models():
    model_list = []
    for name, metrics in METRICS.items():
        model_list.append({
            "name": name,
            "r2": metrics["r2"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "importances": IMPORTANCES.get(name, {}),
        })
    # Sort by R² descending so frontend can highlight best model
    model_list.sort(key=lambda m: m["r2"], reverse=True)
    return jsonify({"models": model_list})


@app.route("/api/data/stats", methods=["GET"])
def data_stats():
    stats = DF[FEATURES + [TARGET]].describe().round(2)
    return jsonify({
        "features": FEATURE_DESCRIPTIONS,
        "stats": stats.to_dict(),
        "count": int(len(DF)),
    })


@app.route("/api/data/scatter", methods=["GET"])
def data_scatter():
    """Return raw data points for scatter plots (features vs MEDV)."""
    result = {}
    for feat in FEATURES:
        result[feat] = {
            "x": DF[feat].tolist(),
            "y": DF[TARGET].tolist(),
        }
    return jsonify(result)


@app.route("/api/data/actual_vs_predicted", methods=["GET"])
def actual_vs_predicted():
    model_name = request.args.get("model", "Random Forest")
    if model_name not in PREDICTIONS:
        return jsonify({"error": f"Unknown model: {model_name}"}), 400
    return jsonify({
        "model": model_name,
        "actual": PREDICTIONS[model_name]["actual"],
        "predicted": PREDICTIONS[model_name]["predicted"],
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models_loaded": list(MODELS.keys())})


# ───────────────────────────── entry ───────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
