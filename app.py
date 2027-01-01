#!/usr/bin/env python3
"""
Standalone Flask + Gunicorn production server for Render deployment.
Serves the pre-built React Bauhaus dashboard (dist/), static EDA/SHAP/evaluation
plots (outputs/), and live /api/* inference endpoints directly from the saved
locally trained ML models.

Start command on Render:
  gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120

Made by Angel Rose | Class 12 AI Project
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from predict_worker import LocalAQIEngine

DIST_DIR = ROOT / "dist"
OUTPUTS_DIR = ROOT / "outputs"
REGISTRY_PATH = ROOT / "models" / "model_registry.json"
QUALITY_PATH = ROOT / "data" / "processed" / "data_quality_report.json"
SUMMARY_PATH = ROOT / "data" / "processed" / "dashboard_summary.json"

app = Flask(__name__, static_folder=str(DIST_DIR), static_url_path="")

_engine: LocalAQIEngine | None = None
_engine_error: str | None = None


def get_engine() -> LocalAQIEngine | None:
    global _engine, _engine_error
    if _engine is None and _engine_error is None:
        try:
            _engine = LocalAQIEngine()
        except Exception as exc:
            _engine_error = str(exc)
    return _engine


def load_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/health")
def health():
    eng = get_engine()
    return jsonify({
        "ok": True,
        "mode": "local-ml-inference-flask",
        "external_prediction_api": False,
        "models_available": REGISTRY_PATH.exists(),
        "worker": {
            "ready": eng is not None,
            "models_loaded": list(eng.models.keys()) if eng else [],
            "error": _engine_error,
        },
    })


@app.get("/api/bootstrap")
def bootstrap():
    registry = load_json(REGISTRY_PATH)
    quality = load_json(QUALITY_PATH)
    summary = load_json(SUMMARY_PATH)
    if not registry or not quality or not summary:
        return jsonify({
            "ok": False,
            "error": "Saved model artifacts or dataset summaries are missing. Run training scripts first.",
        }), 503
    eng = get_engine()
    return jsonify({
        "ok": True,
        "registry": registry,
        "quality": quality,
        "summary": summary,
        "worker": {
            "ready": eng is not None,
            "models_loaded": list(eng.models.keys()) if eng else [],
            "error": _engine_error,
        },
    })


@app.get("/api/models")
def models():
    registry = load_json(REGISTRY_PATH)
    if not registry:
        return jsonify({"ok": False, "error": "Model registry not found."}), 503
    return jsonify({"ok": True, "registry": registry})


@app.get("/api/data-quality")
def data_quality():
    quality = load_json(QUALITY_PATH)
    if not quality:
        return jsonify({"ok": False, "error": "Data quality report not found."}), 503
    return jsonify({"ok": True, "quality": quality})


@app.get("/api/forecast/<city>")
def city_forecast(city: str):
    registry = load_json(REGISTRY_PATH)
    if not registry:
        return jsonify({"ok": False, "error": "Model registry not found."}), 503
    fc_root = registry.get("forecasting_7d", {})
    fc = fc_root.get("latest_city_forecasts", {}).get(city)
    if not fc:
        return jsonify({"ok": False, "error": f"No forecast found for city '{city}'."}), 404
    return jsonify({
        "ok": True,
        "city": city,
        "primary_forecaster": fc_root.get("primary_forecaster"),
        "methodology": fc_root.get("methodology"),
        "forecast": fc,
    })


@app.post("/api/predict")
def predict():
    eng = get_engine()
    if eng is None:
        return jsonify({"ok": False, "error": _engine_error or "Models not loaded."}), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid JSON body."}), 400
    res = eng.predict(payload)
    status = 200 if res.get("ok") else 400
    return jsonify(res), status


@app.get("/outputs/<path:filename>")
def serve_outputs(filename: str):
    return send_from_directory(str(OUTPUTS_DIR), filename)


@app.get("/")
@app.get("/<path:path>")
def serve_spa(path: str = ""):
    if path and (DIST_DIR / path).exists() and (DIST_DIR / path).is_file():
        return send_from_directory(str(DIST_DIR), path)
    if (DIST_DIR / "index.html").exists():
        return send_from_directory(str(DIST_DIR), "index.html")
    return jsonify({"ok": False, "error": "Frontend build (dist/) missing. Run npm run build first."}), 503


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3000))
    app.run(host="0.0.0.0", port=port)
