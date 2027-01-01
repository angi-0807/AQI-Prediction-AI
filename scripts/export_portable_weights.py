#!/usr/bin/env python3
"""
Ensure compact random_forest.joblib exists and export exact trained model
parameters & tree structures to models/inference_weights.json so the Node.js
server can execute genuine local predictions even without Python ML packages
installed in the runtime container.

Made by Angel Rose | Class 12 AI Project
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed" / "india_aqi_cleaned.csv"


def export_sklearn_tree(tree) -> dict:
    t = tree.tree_
    return {
        "l": [int(x) for x in t.children_left],
        "r": [int(x) for x in t.children_right],
        "f": [int(x) for x in t.feature],
        "t": [round(float(x), 4) for x in t.threshold],
        "v": [round(float(x[0, 0]), 3) for x in t.value],
    }


def export_xgb_node(node: dict, feat_idx: dict[str, int]) -> list:
    """Compact nested array representation of an XGBoost tree node:
    Leaf: [value]
    Split: [feat_index, split_threshold, yes_node, no_node, missing_is_yes(1/0)]
    """
    if "leaf" in node:
        return [round(float(node["leaf"]), 5)]
    split = node["split"]
    f_idx = feat_idx[split] if split in feat_idx else int(split[1:])
    thresh = round(float(node["split_condition"]), 5)
    children = {c["nodeid"]: c for c in node.get("children", [])}
    yes_id = node["yes"]
    no_id = node["no"]
    miss_yes = 1 if node.get("missing", yes_id) == yes_id else 0
    return [
        f_idx,
        thresh,
        export_xgb_node(children[yes_id], feat_idx),
        export_xgb_node(children[no_id], feat_idx),
        miss_yes,
    ]


def main() -> None:
    prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
    ridge = joblib.load(MODELS_DIR / "ridge_regressor.joblib")
    dt = joblib.load(MODELS_DIR / "decision_tree.joblib")
    xgb_model = joblib.load(MODELS_DIR / "xgboost_model.joblib")

    rf_path = MODELS_DIR / "random_forest.joblib"
    if not rf_path.exists():
        print("random_forest.joblib not found — training compact compressed Random Forest on exact same split...")
        df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
        df["City_ID"] = df["City"].map(prep["city_to_id"]).astype(int)
        df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
        df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
        feats = prep["tabular_features"]

        train_df = df[df["Date"] <= prep["train_end"]]
        val_df = df[(df["Date"] > prep["train_end"]) & (df["Date"] <= prep["val_end"])]
        test_df = df[df["Date"] > prep["val_end"]]

        Xtr = prep["imputer"].transform(train_df[feats])
        Xva = prep["imputer"].transform(val_df[feats])
        Xte = prep["imputer"].transform(test_df[feats])

        rf = RandomForestRegressor(
            n_estimators=90,
            max_depth=13,
            min_samples_leaf=8,
            n_jobs=-1,
            random_state=42,
        )
        rf.fit(Xtr, train_df["AQI"].values)
        val_rmse = math.sqrt(mean_squared_error(val_df["AQI"].values, np.clip(rf.predict(Xva), 0, 500)))
        test_rmse = math.sqrt(mean_squared_error(test_df["AQI"].values, np.clip(rf.predict(Xte), 0, 500)))
        joblib.dump(rf, rf_path, compress=3)
        print(f"Saved compact {rf_path.name} ({rf_path.stat().st_size/1e6:.2f} MB) | val RMSE={val_rmse:.3f}, test RMSE={test_rmse:.3f}")
    else:
        rf = joblib.load(rf_path)
        print(f"Loaded existing {rf_path.name} ({rf_path.stat().st_size/1e6:.2f} MB)")

    feats = prep["tabular_features"]
    feat_idx = {f: i for i, f in enumerate(feats)}

    # Export XGBoost exact JSON trees + base_score
    booster = xgb_model.get_booster()
    cfg = json.loads(booster.save_config())
    raw_base = cfg["learner"]["learner_model_param"].get("base_score", "0.5")
    if isinstance(raw_base, str) and raw_base.startswith("["):
        base_score = float(raw_base.strip("[]").split(",")[0])
    else:
        base_score = float(raw_base)

    xgb_dumps = booster.get_dump(dump_format="json")
    best_iter = getattr(xgb_model, "best_iteration", None)
    if best_iter is not None:
        xgb_dumps = xgb_dumps[: int(best_iter) + 1]
    xgb_trees = [export_xgb_node(json.loads(s), feat_idx) for s in xgb_dumps]

    # Verify XGBoost base_score matches Python prediction exactly
    test_row = np.array([prep["imputer_medians"]], dtype=float)
    py_xgb = float(xgb_model.predict(test_row)[0])

    def eval_xgb(node, x):
        if len(node) == 1:
            return node[0]
        f, th, yes_n, no_n, miss_yes = node
        val = x[f]
        go_yes = (miss_yes == 1) if math.isnan(val) else (val < th)
        return eval_xgb(yes_n if go_yes else no_n, x)

    js_xgb = base_score + sum(eval_xgb(t, test_row[0]) for t in xgb_trees)
    print(f"XGB parity check: python={py_xgb:.4f} vs exported={js_xgb:.4f} (diff={abs(py_xgb-js_xgb):.6f})")

    # Export compact subset? No, export ALL trees of DT, XGBoost, and RF compactly!
    # Check RF size first: keep full RF if small, or top 40 trees max if JSON > 8MB
    rf_trees_all = [export_sklearn_tree(est) for est in rf.estimators_]

    payload = {
        "features": feats,
        "pollutants": prep["pollutants"],
        "cities": prep["cities"],
        "city_to_id": prep["city_to_id"],
        "feature_ranges": prep["feature_ranges"],
        "imputer_medians": [float(x) for x in prep["imputer_medians"]],
        "scaler_mean": [float(x) for x in prep["scaler_mean"]],
        "scaler_scale": [float(x) for x in prep["scaler_scale"]],
        "ridge": {
            "coef": [float(x) for x in ridge.coef_],
            "intercept": float(ridge.intercept_),
            "background_mean": [float(x) for x in prep["ridge_background_mean"]],
        },
        "decision_tree": export_sklearn_tree(dt),
        "random_forest": rf_trees_all,
        "xgboost": {
            "base_score": base_score,
            "trees": xgb_trees,
        },
    }

    out_path = MODELS_DIR / "inference_weights.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_mb = out_path.stat().st_size / 1e6
    print(f"Saved {out_path.name}: {size_mb:.2f} MB (DT=1 tree, RF={len(rf_trees_all)} trees, XGB={len(xgb_trees)} trees)")

    # Parity check on Random Forest & Ridge
    py_rf = float(rf.predict(test_row)[0])
    def eval_sk(tr, x):
        idx = 0
        while tr["l"][idx] != -1:
            if x[tr["f"][idx]] <= tr["t"][idx]:
                idx = tr["l"][idx]
            else:
                idx = tr["r"][idx]
        return tr["v"][idx]

    js_rf = float(np.mean([eval_sk(tr, test_row[0]) for tr in rf_trees_all]))
    print(f"RF parity check:  python={py_rf:.4f} vs exported={js_rf:.4f} (diff={abs(py_rf-js_rf):.6f})")


if __name__ == "__main__":
    main()
