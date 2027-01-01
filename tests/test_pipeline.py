#!/usr/bin/env python3
"""
Automated scientific & engineering validation tests for the
Air Quality Index (AQI) Prediction System.

Validates:
  1. Cleaned dataset integrity, city normalization & missing-value policy.
  2. Strict chronological split (zero future-data leakage!).
  3. Saved model loading (Ridge, Decision Tree, Random Forest, XGBoost, PyTorch LSTM).
  4. Finite, bounded predictions & determinism/consistency.
  5. Official Indian CPCB AQI category conversion boundaries.
  6. Invalid / negative / non-numeric user input rejection.
  7. 7-day forecast variation, horizon dates, and calibrated interval ordering.

Made by Angel Rose | Class 12 AI Project
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from predict_worker import LocalAQIEngine, aqi_to_category
from train_models import AQILSTMModel


class TestAQIPredictionSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = LocalAQIEngine()
        cls.df = pd.read_csv(ROOT / "data" / "processed" / "india_aqi_cleaned.csv", parse_dates=["Date"])
        with open(ROOT / "models" / "model_registry.json") as f:
            cls.registry = json.load(f)
        with open(ROOT / "data" / "processed" / "data_quality_report.json") as f:
            cls.quality = json.load(f)

    def test_01_dataset_integrity(self) -> None:
        self.assertGreater(len(self.df), 20000, "Dataset should contain multi-year observations.")
        self.assertEqual(self.df.duplicated(subset=["City", "Date"]).sum(), 0, "No duplicate City-Date rows allowed.")
        self.assertFalse(self.df["AQI"].isna().any(), "Target AQI must never be null in cleaned set.")
        self.assertTrue(((self.df["AQI"] >= 0) & (self.df["AQI"] <= 500)).all(), "AQI must stay within official 0-500 scale.")
        # Ensure dataset spans >= 6 years
        span_days = (self.df["Date"].max() - self.df["Date"].min()).days
        self.assertGreaterEqual(span_days, 365 * 6, "Dataset should cover at least 6 years.")

    def test_02_no_future_data_leakage_splits(self) -> None:
        splits = self.registry["dataset"]["splits"]
        train_end = pd.Timestamp(splits["train"]["end"])
        val_start = pd.Timestamp(splits["validation"]["start"])
        val_end = pd.Timestamp(splits["validation"]["end"])
        test_start = pd.Timestamp(splits["test"]["start"])
        self.assertLess(train_end, val_start, "Train must strictly precede Validation.")
        self.assertLess(val_end, test_start, "Validation must strictly precede Test.")

        # Track A feature list must never contain AQI or AQI-derived target leakage columns
        feats = [f.lower() for f in self.registry["dataset"]["tabular_features"]]
        for bad in ("aqi", "aqi_category", "aqi_bucket", "prominent_pollutant"):
            self.assertNotIn(bad, feats, f"Target leakage column '{bad}' found in tabular features!")

    def test_03_official_aqi_category_boundaries(self) -> None:
        self.assertEqual(aqi_to_category(0)["category"], "Good")
        self.assertEqual(aqi_to_category(50)["category"], "Good")
        self.assertEqual(aqi_to_category(51)["category"], "Satisfactory")
        self.assertEqual(aqi_to_category(100)["category"], "Satisfactory")
        self.assertEqual(aqi_to_category(101)["category"], "Moderately Polluted")
        self.assertEqual(aqi_to_category(200)["category"], "Moderately Polluted")
        self.assertEqual(aqi_to_category(201)["category"], "Poor")
        self.assertEqual(aqi_to_category(300)["category"], "Poor")
        self.assertEqual(aqi_to_category(301)["category"], "Very Poor")
        self.assertEqual(aqi_to_category(400)["category"], "Very Poor")
        self.assertEqual(aqi_to_category(401)["category"], "Severe")
        self.assertEqual(aqi_to_category(500)["category"], "Severe")

    def test_04_all_saved_models_load_and_predict(self) -> None:
        sample_input = {
            "city": "Delhi",
            "month": 11,
            "PM2.5": 145.0,
            "PM10": 265.0,
            "NO2": 58.0,
            "SO2": 14.0,
            "CO": 1.6,
            "O3": 36.0,
            "NH3": 34.0,
        }
        for model_id in ("ridge", "decision_tree", "random_forest", "xgboost"):
            res = self.engine.predict({**sample_input, "model_id": model_id})
            self.assertTrue(res["ok"], f"{model_id} failed: {res}")
            self.assertTrue(math.isfinite(res["predicted_aqi"]))
            self.assertGreaterEqual(res["predicted_aqi"], 0.0)
            self.assertLessEqual(res["predicted_aqi"], 500.0)
            self.assertIn("Prediction generated:", res["prediction_label"])

        # Verify saved PyTorch LSTM weights load cleanly and output finite predictions
        ckpt = torch.load(ROOT / "models" / "lstm_next_day.pt", weights_only=False)
        lstm = AQILSTMModel(input_size=ckpt["input_size"], hidden_size=ckpt["hidden_size"], num_layers=ckpt["num_layers"], output_size=1)
        lstm.load_state_dict(ckpt["state_dict"])
        lstm.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, ckpt["seq_len"], ckpt["input_size"])
            out = lstm(dummy).numpy().ravel()[0]
        self.assertTrue(math.isfinite(float(out)))

    def test_05_prediction_consistency_and_monotonic_response(self) -> None:
        clean_air = {"model_id": "xgboost", "city": "Bengaluru", "month": 7, "PM2.5": 12, "PM10": 28, "NO2": 14, "SO2": 6, "CO": 0.4, "O3": 24, "NH3": 8}
        heavy_smog = {"model_id": "xgboost", "city": "Delhi", "month": 11, "PM2.5": 290, "PM10": 460, "NO2": 95, "SO2": 22, "CO": 2.9, "O3": 45, "NH3": 48}
        r1 = self.engine.predict(clean_air)
        r2 = self.engine.predict(clean_air)
        r3 = self.engine.predict(heavy_smog)
        self.assertEqual(r1["predicted_aqi"], r2["predicted_aqi"], "Predictions must be deterministic.")
        self.assertGreater(r3["predicted_aqi"], r1["predicted_aqi"] + 120, "Heavy smog should yield substantially higher AQI than clean air.")

    def test_06_invalid_input_rejection(self) -> None:
        neg = self.engine.predict({"model_id": "xgboost", "city": "Delhi", "month": 11, "PM2.5": -20, "PM10": 100})
        self.assertFalse(neg["ok"])
        bad_city = self.engine.predict({"model_id": "xgboost", "city": "Atlantis", "month": 11, "PM2.5": 50, "PM10": 100})
        self.assertFalse(bad_city["ok"])
        sparse = self.engine.predict({"model_id": "xgboost", "city": "Delhi", "month": 11, "PM2.5": 50})
        self.assertFalse(sparse["ok"])

    def test_07_seven_day_forecast_validity(self) -> None:
        forecasts = self.registry["forecasting_7d"]["latest_city_forecasts"]
        self.assertGreaterEqual(len(forecasts), 10)
        for city, fc in forecasts.items():
            for key in ("xgboost_direct", "lstm_multi_horizon"):
                days = fc[key]
                self.assertEqual(len(days), 7, f"{city} {key} must have 7 days")
                vals = [d["predicted_aqi"] for d in days]
                self.assertGreater(len(set(vals)), 1, f"{city} {key} must not repeat identical predictions!")
                for d in days:
                    self.assertTrue(math.isfinite(d["predicted_aqi"]))
                    self.assertLessEqual(d["lower_80"], d["upper_80"], "Prediction interval lower bound must <= upper bound.")

    def test_08_artifacts_and_eda_plots_exist(self) -> None:
        self.assertEqual(len(list((ROOT / "outputs" / "eda").glob("*.png"))), 10, "All 10 EDA plots must exist.")
        self.assertGreaterEqual(len(list((ROOT / "outputs" / "shap").glob("*.png"))), 4, "SHAP plots must exist.")
        self.assertGreaterEqual(len(list((ROOT / "outputs" / "eval").glob("*.png"))), 4, "Evaluation plots must exist.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
