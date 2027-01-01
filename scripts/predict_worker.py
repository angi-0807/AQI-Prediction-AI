#!/usr/bin/env python3
"""
Persistent local ML inference & SHAP explainability worker.
Loads permanently saved models ONCE at startup and serves JSON-line requests
over stdin/stdout so the Express server delivers sub-20ms genuine predictions
without ever retraining or calling external AQI APIs.

Made by Angel Rose | Class 12 AI Project
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def aqi_to_category(aqi: float) -> dict:
    val = int(np.clip(round(float(aqi)), 0, 500))
    if val <= 50:
        return {"category": "Good", "color": "#2E7D32", "range": "0–50", "advisory": "Minimal impact; clean air."}
    if val <= 100:
        return {"category": "Satisfactory", "color": "#7CB342", "range": "51–100", "advisory": "Minor breathing discomfort to sensitive people."}
    if val <= 200:
        return {"category": "Moderately Polluted", "color": "#F4C430", "range": "101–200", "advisory": "Discomfort to people with lung or heart conditions."}
    if val <= 300:
        return {"category": "Poor", "color": "#EF6C00", "range": "201–300", "advisory": "Breathing discomfort on prolonged exposure."}
    if val <= 400:
        return {"category": "Very Poor", "color": "#E53935", "range": "301–400", "advisory": "Respiratory illness risk on prolonged exposure."}
    return {"category": "Severe", "color": "#8E0000", "range": "401–500", "advisory": "Affects healthy people; serious impact on vulnerable groups."}


class LocalAQIEngine:
    def __init__(self) -> None:
        with open(MODELS_DIR / "model_registry.json") as f:
            self.registry = json.load(f)

        self.prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
        self.models = {}
        for mid, fname in [
            ("ridge", "ridge_regressor.joblib"),
            ("decision_tree", "decision_tree.joblib"),
            ("random_forest", "random_forest.joblib"),
            ("xgboost", "xgboost_model.joblib"),
        ]:
            fpath = MODELS_DIR / fname
            if fpath.exists():
                self.models[mid] = joblib.load(fpath)
        self.model_meta_map = {m["id"]: m for m in self.registry["models"]}

        # Pre-initialize SHAP TreeExplainers once for fast individual explanations
        self.xgb_explainer = shap.TreeExplainer(self.models["xgboost"]) if "xgboost" in self.models else None
        self.rf_explainer = shap.TreeExplainer(self.models["random_forest"]) if "random_forest" in self.models else None

    def validate_and_warn(self, payload: dict) -> tuple[dict, list[str], list[str]]:
        errors = []
        warnings = []
        cleaned = {}
        pollutants = self.prep["pollutants"]
        ranges = self.prep["feature_ranges"]

        non_empty = 0
        for p in pollutants:
            raw = payload.get(p)
            if raw is None or raw == "":
                cleaned[p] = np.nan
                warnings.append(f"{p} not provided; training-set median ({ranges[p]['median']}) will be imputed.")
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                errors.append(f"{p} must be a valid finite number.")
                continue
            if not math.isfinite(val):
                errors.append(f"{p} must be finite.")
                continue
            if val < 0:
                errors.append(f"{p} cannot be negative (received {val}).")
                continue
            # Hard physical upper limits
            hard_max = {"PM2.5": 1500, "PM10": 2000, "NO2": 600, "SO2": 600, "CO": 60, "O3": 600, "NH3": 600}[p]
            if val > hard_max:
                errors.append(f"{p} value {val} exceeds plausible physical bound ({hard_max}).")
                continue
            cleaned[p] = val
            non_empty += 1
            if val > ranges[p]["p99"]:
                warnings.append(
                    f"{p} = {val} exceeds the 99th percentile of the training data ({ranges[p]['p99']}). Extrapolated prediction may be less reliable."
                )
            elif val < ranges[p]["min"]:
                warnings.append(
                    f"{p} = {val} is below the minimum observed in training data ({ranges[p]['min']})."
                )

        if non_empty < 2:
            errors.append("Please provide at least 2 observed pollutant measurements for a meaningful prediction.")

        city = payload.get("city", "Delhi")
        if city not in self.prep["city_to_id"]:
            errors.append(f"Unsupported city '{city}'. Choose from: {', '.join(self.prep['cities'])}.")
        cleaned["city"] = city

        try:
            month = int(payload.get("month", 11))
            if not (1 <= month <= 12):
                errors.append("Month must be between 1 and 12.")
        except (TypeError, ValueError):
            errors.append("Month must be an integer between 1 and 12.")
            month = 11
        cleaned["month"] = month

        try:
            dow = int(payload.get("day_of_week", 2))
            if not (0 <= dow <= 6):
                dow = 2
        except (TypeError, ValueError):
            dow = 2
        cleaned["day_of_week"] = dow

        return cleaned, errors, warnings

    def predict(self, payload: dict) -> dict:
        model_id = str(payload.get("model_id", self.registry["best_model_id"]))
        if model_id not in self.models:
            return {
                "ok": False,
                "error": f"Model '{model_id}' is not supported for manual pollutant-vector input. Choose one of: {', '.join(self.models.keys())}.",
            }

        cleaned, errors, warnings = self.validate_and_warn(payload)
        if errors:
            return {"ok": False, "error": " ".join(errors), "validation_errors": errors}

        city_id = self.prep["city_to_id"][cleaned["city"]]
        month = cleaned["month"]
        feature_names = self.prep["tabular_features"]
        row = {p: cleaned[p] for p in self.prep["pollutants"]}
        row["Month_sin"] = math.sin(2 * math.pi * month / 12.0)
        row["Month_cos"] = math.cos(2 * math.pi * month / 12.0)
        row["DayOfWeek"] = cleaned["day_of_week"]
        row["City_ID"] = city_id

        X_df = pd.DataFrame([row])[feature_names]
        X_imp = self.prep["imputer"].transform(X_df)
        X_scaled = self.prep["scaler"].transform(X_imp)

        model = self.models[model_id]
        if model_id == "ridge":
            raw_pred = float(model.predict(X_scaled)[0])
        else:
            raw_pred = float(model.predict(X_imp)[0])

        if not math.isfinite(raw_pred):
            return {"ok": False, "error": "Model produced a non-finite prediction."}

        pred_aqi = float(np.clip(raw_pred, 0.0, 500.0))
        cat_info = aqi_to_category(pred_aqi)
        meta = self.model_meta_map[model_id]

        # Compute exact per-prediction feature contributions (SHAP / linear exact)
        explanation = None
        if model_id == "xgboost" and self.xgb_explainer is not None:
            sv = np.ravel(self.xgb_explainer.shap_values(X_imp))
            base = float(np.ravel(self.xgb_explainer.expected_value)[0])
            explanation = {
                "method": "Exact SHAP (TreeExplainer)",
                "base_value": round(base, 2),
                "contributions": [
                    {
                        "feature": f,
                        "value": round(float(X_imp[0, i]), 2),
                        "contribution": round(float(sv[i]), 2),
                    }
                    for i, f in enumerate(feature_names)
                ],
            }
        elif model_id == "random_forest" and self.rf_explainer is not None:
            sv = np.ravel(self.rf_explainer.shap_values(X_imp))
            base = float(np.ravel(self.rf_explainer.expected_value)[0])
            explanation = {
                "method": "Exact SHAP (TreeExplainer)",
                "base_value": round(base, 2),
                "contributions": [
                    {
                        "feature": f,
                        "value": round(float(X_imp[0, i]), 2),
                        "contribution": round(float(sv[i]), 2),
                    }
                    for i, f in enumerate(feature_names)
                ],
            }
        elif model_id == "ridge":
            coef = np.asarray(self.prep["ridge_coef"])
            bg = np.asarray(self.prep["ridge_background_mean"])
            contribs = coef * (X_scaled[0] - bg)
            base = float(self.prep["ridge_intercept"] + np.dot(coef, bg))
            explanation = {
                "method": "Exact Linear Attribution (Standardized Ridge)",
                "base_value": round(base, 2),
                "contributions": [
                    {
                        "feature": f,
                        "value": round(float(X_imp[0, i]), 2),
                        "contribution": round(float(contribs[i]), 2),
                    }
                    for i, f in enumerate(feature_names)
                ],
            }

        if explanation:
            explanation["contributions"].sort(key=lambda d: abs(d["contribution"]), reverse=True)

        return {
            "ok": True,
            "predicted_aqi": round(pred_aqi, 1),
            "raw_unclipped_aqi": round(raw_pred, 2),
            "category": cat_info["category"],
            "category_range": cat_info["range"],
            "category_color": cat_info["color"],
            "advisory": cat_info["advisory"],
            "model_id": model_id,
            "model_name": meta["name"],
            "model_family": meta["family"],
            "prediction_label": f"Prediction generated: {meta['name']}",
            "trained_at": self.registry["trained_at"],
            "dataset_date_range": self.registry["dataset"]["date_range"],
            "model_test_metrics": {
                "rmse": meta["test_metrics"]["rmse"],
                "mae": meta["test_metrics"]["mae"],
                "r2": meta["test_metrics"]["r2"],
                "category_accuracy": meta["test_metrics"]["category_accuracy"],
                "macro_f1": meta["test_metrics"]["macro_f1"],
            },
            "inputs_used": {
                p: (None if (isinstance(cleaned[p], float) and math.isnan(cleaned[p])) else round(float(cleaned[p]), 2))
                for p in self.prep["pollutants"]
            },
            "city": cleaned["city"],
            "month": month,
            "warnings": warnings,
            "explanation": explanation,
        }


def main() -> None:
    engine = LocalAQIEngine()
    # Signal readiness to Node parent
    sys.stdout.write(json.dumps({"ready": True, "models_loaded": list(engine.models.keys())}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            action = req.get("action")
            if action == "predict":
                res = engine.predict(req.get("payload", {}))
            elif action == "ping":
                res = {"ok": True, "models_loaded": list(engine.models.keys())}
            else:
                res = {"ok": False, "error": f"Unknown action: {action}"}
        except Exception as exc:
            res = {"ok": False, "error": str(exc), "trace": traceback.format_exc()}
        sys.stdout.write(json.dumps({"id": req_id, "result": res}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
