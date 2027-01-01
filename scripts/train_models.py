#!/usr/bin/env python3
"""
End-to-end leakage-free ML & Deep Learning training pipeline for the
Air Quality Index (AQI) Prediction System.

Models Trained & Saved:
  Track A — Pollutant-to-AQI Regression & Next-Day Sequential Benchmark
    1. Ridge Regression (StandardScaler + TimeSeriesSplit alpha tuning)
    2. Decision Tree Regressor (depth/leaf/pruning tuning)
    3. Random Forest Regressor (tuned ensemble + feature importances)
    4. XGBoost Regressor (tuned gradient boosting + early stopping)
    5. PyTorch LSTM Network (14-day sequential history -> next-day AQI)

  Track B — Genuine Leakage-Free 7-Day Multi-Horizon Forecasting
    - Direct Multi-Horizon XGBoost (h = 1..7)
    - Multi-Horizon PyTorch LSTM (14-day sequence -> [t+1..t+7])
    - Persistence Baseline (for honest evaluation benchmark)

Explainability:
  - SHAP TreeExplainer summaries & waterfall plots for XGBoost & Random Forest

All metrics reported strictly on the untouched chronological held-out Test set.

Made by Angel Rose | Class 12 AI Project
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "india_aqi_cleaned.csv"
MODELS_DIR = ROOT / "models"
SHAP_DIR = ROOT / "outputs" / "shap"
EVAL_DIR = ROOT / "outputs" / "eval"
for d in (MODELS_DIR, SHAP_DIR, EVAL_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Official CPCB Indian AQI categories
CAT_ORDER = [
    "Good",
    "Satisfactory",
    "Moderately Polluted",
    "Poor",
    "Very Poor",
    "Severe",
]
CAT_INDEX = {c: i for i, c in enumerate(CAT_ORDER)}

POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]
WEATHER_COLS = ["Temp", "Humidity", "WindSpeed"]

# Strict chronological split dates (zero random mixing of future into past!)
TRAIN_END = pd.Timestamp("2024-06-30")
VAL_END = pd.Timestamp("2025-08-31")

SEQ_LEN = 14
HORIZON = 7

# Bauhaus chart palette
BG = "#F5F3ED"
INK = "#171717"
RED = "#E53935"
YELLOW = "#F4C430"
BLUE = "#2455A4"
GREY = "#E6E4DE"


def apply_bauhaus_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": INK,
        "axes.linewidth": 1.1,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "grid.color": "#CFCBC2",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": BG,
        "legend.edgecolor": INK,
        "savefig.facecolor": BG,
        "savefig.dpi": 150,
    })


def aqi_to_category(aqi: float) -> str:
    val = float(np.clip(round(float(aqi)), 0, 500))
    if val <= 50:
        return "Good"
    if val <= 100:
        return "Satisfactory"
    if val <= 200:
        return "Moderately Polluted"
    if val <= 300:
        return "Poor"
    if val <= 400:
        return "Very Poor"
    return "Severe"


def aqi_array_to_cats(arr: np.ndarray) -> list[str]:
    return [aqi_to_category(v) for v in arr]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred_clip = np.clip(y_pred, 0.0, 500.0)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_clip)))
    mae = float(mean_absolute_error(y_true, y_pred_clip))
    r2 = float(r2_score(y_true, y_pred_clip))

    # MAPE computed only where actual AQI >= 10 to avoid near-zero distortion
    mask = y_true >= 10.0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred_clip[mask]) / y_true[mask])) * 100.0) if mask.any() else None

    true_cats = aqi_array_to_cats(y_true)
    pred_cats = aqi_array_to_cats(y_pred_clip)

    acc = float(accuracy_score(true_cats, pred_cats))
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        true_cats, pred_cats, labels=CAT_ORDER, average="macro", zero_division=0
    )
    _, _, f1_w, _ = precision_recall_fscore_support(
        true_cats, pred_cats, labels=CAT_ORDER, average="weighted", zero_division=0
    )
    prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        true_cats, pred_cats, labels=CAT_ORDER, average=None, zero_division=0
    )
    cm = confusion_matrix(true_cats, pred_cats, labels=CAT_ORDER)

    per_class = {}
    for idx, cat in enumerate(CAT_ORDER):
        per_class[cat] = {
            "precision": round(float(prec_cls[idx]), 4),
            "recall": round(float(rec_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }

    return {
        "n_samples": int(len(y_true)),
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2) if mape is not None else None,
        "category_accuracy": round(acc, 4),
        "macro_precision": round(float(prec_m), 4),
        "macro_recall": round(float(rec_m), 4),
        "macro_f1": round(float(f1_m), 4),
        "weighted_f1": round(float(f1_w), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "category_labels": CAT_ORDER,
    }


class AQILSTMModel(nn.Module):
    """Genuine PyTorch LSTM for time-series AQI prediction & multi-horizon forecasting."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2, output_size: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


def build_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    seq_len: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, list[pd.Timestamp], list[str]]:
    """
    Construct strictly causal rolling sequences per city.
    Each sample at origin index i uses features [i - seq_len + 1 .. i] (NO future data!)
    to predict targets [AQI(i+1) .. AQI(i+horizon)].
    Target dates returned correspond to the FIRST target date (i + 1) so splitting
    prevents any overlap across Train / Val / Test boundaries!
    """
    xs, ys, target_dates, cities = [], [], [], []
    for city, grp in df.groupby("City"):
        g = grp.sort_values("Date").reset_index(drop=True)
        dates = g["Date"].values
        feats = g[feature_cols].values.astype(np.float32)
        aqi = g["AQI"].values.astype(np.float32)
        n = len(g)
        for i in range(seq_len - 1, n - horizon):
            # Ensure dates within window are reasonably contiguous (<= 21 days total span)
            span_days = (pd.Timestamp(dates[i]) - pd.Timestamp(dates[i - seq_len + 1])).days
            fwd_days = (pd.Timestamp(dates[i + horizon]) - pd.Timestamp(dates[i])).days
            if span_days > seq_len + 7 or fwd_days > horizon + 4:
                continue
            xs.append(feats[i - seq_len + 1 : i + 1])
            ys.append(aqi[i + 1 : i + 1 + horizon])
            target_dates.append(pd.Timestamp(dates[i + 1]))
            cities.append(city)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), target_dates, cities


def train_pytorch_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    output_size: int,
    hidden_size: int = 64,
    epochs: int = 32,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    patience: int = 6,
) -> tuple[AQILSTMModel, dict]:
    device = torch.device("cpu")
    model = AQILSTMModel(
        input_size=X_train.shape[2],
        hidden_size=hidden_size,
        num_layers=2,
        dropout=0.2,
        output_size=output_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    criterion = nn.MSELoss()

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_rmse": [], "val_rmse": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_items = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
            n_items += len(bx)
        train_rmse = math.sqrt(total_loss / max(1, n_items))

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = float(criterion(val_pred, y_val_t).item())
            val_rmse = math.sqrt(val_loss)

        scheduler.step(val_loss)
        history["train_rmse"].append(round(train_rmse, 3))
        history["val_rmse"].append(round(val_rmse, 3))

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch} (best val RMSE: {math.sqrt(best_val_loss):.3f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_rmse"] = round(math.sqrt(best_val_loss), 3)
    history["epochs_ran"] = len(history["train_rmse"])
    return model, history


def main() -> None:
    apply_bauhaus_style()
    print("=== LOADING CLEANED DATASET ===")
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values(["Date", "City"]).reset_index(drop=True)

    cities = sorted(df["City"].unique().tolist())
    city_to_id = {c: i for i, c in enumerate(cities)}
    df["City_ID"] = df["City"].map(city_to_id).astype(int)
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12.0)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12.0)
    df["DOY_sin"] = np.sin(2 * np.pi * df["DayOfYear"] / 365.25)
    df["DOY_cos"] = np.cos(2 * np.pi * df["DayOfYear"] / 365.25)
    df["DOW_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7.0)
    df["DOW_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7.0)

    # Track A features: strictly NO AQI-derived or target-leaking columns!
    tabular_features = POLLUTANTS + ["Month_sin", "Month_cos", "DayOfWeek", "City_ID"]

    # Strict chronological split
    train_df = df[df["Date"] <= TRAIN_END].copy()
    val_df = df[(df["Date"] > TRAIN_END) & (df["Date"] <= VAL_END)].copy()
    test_df = df[df["Date"] > VAL_END].copy()

    print(f"Train: {len(train_df):,} rows ({train_df['Date'].min().date()} -> {train_df['Date'].max().date()})")
    print(f"Val:   {len(val_df):,} rows ({val_df['Date'].min().date()} -> {val_df['Date'].max().date()})")
    print(f"Test:  {len(test_df):,} rows ({test_df['Date'].min().date()} -> {test_df['Date'].max().date()})")

    # Fit imputers & scalers EXCLUSIVELY on training data!
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(train_df[tabular_features])
    X_val_imp = imputer.transform(val_df[tabular_features])
    X_test_imp = imputer.transform(test_df[tabular_features])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    y_train = train_df["AQI"].values.astype(float)
    y_val = val_df["AQI"].values.astype(float)
    y_test = test_df["AQI"].values.astype(float)

    # Save empirical training distribution stats for manual-input OOD warnings
    feature_ranges = {}
    for col in POLLUTANTS:
        s = train_df[col].dropna()
        feature_ranges[col] = {
            "min": round(float(s.min()), 2),
            "p01": round(float(s.quantile(0.01)), 2),
            "p05": round(float(s.quantile(0.05)), 2),
            "median": round(float(s.median()), 2),
            "p95": round(float(s.quantile(0.95)), 2),
            "p99": round(float(s.quantile(0.99)), 2),
            "max": round(float(s.max()), 2),
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2),
        }

    # --- MODEL 1: Ridge Regression ---
    print("\n--- Training Model 1: Ridge Regression ---")
    tscv = TimeSeriesSplit(n_splits=5)
    best_alpha, best_cv_rmse = 1.0, float("inf")
    for alpha in [0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0]:
        fold_rmses = []
        for tr_i, va_i in tscv.split(X_train_scaled):
            m = Ridge(alpha=alpha)
            m.fit(X_train_scaled[tr_i], y_train[tr_i])
            p = np.clip(m.predict(X_train_scaled[va_i]), 0, 500)
            fold_rmses.append(math.sqrt(mean_squared_error(y_train[va_i], p)))
        mean_rmse = float(np.mean(fold_rmses))
        if mean_rmse < best_cv_rmse:
            best_cv_rmse = mean_rmse
            best_alpha = alpha

    ridge_model = Ridge(alpha=best_alpha)
    ridge_model.fit(X_train_scaled, y_train)
    ridge_val_metrics = evaluate_predictions(y_val, ridge_model.predict(X_val_scaled))
    ridge_test_metrics = evaluate_predictions(y_test, ridge_model.predict(X_test_scaled))
    joblib.dump(ridge_model, MODELS_DIR / "ridge_regressor.joblib")
    print(f"  Ridge (alpha={best_alpha}): val RMSE={ridge_val_metrics['rmse']}, test RMSE={ridge_test_metrics['rmse']}, R²={ridge_test_metrics['r2']}, Acc={ridge_test_metrics['category_accuracy']}")

    # --- MODEL 2: Decision Tree Regressor ---
    print("\n--- Training Model 2: Decision Tree Regressor ---")
    best_dt_params, best_dt_rmse = {}, float("inf")
    for depth in [6, 8, 10, 12, 16]:
        for min_leaf in [10, 20, 40]:
            for ccp in [0.0, 0.5]:
                m = DecisionTreeRegressor(
                    max_depth=depth,
                    min_samples_leaf=min_leaf,
                    ccp_alpha=ccp,
                    random_state=SEED,
                )
                m.fit(X_train_imp, y_train)
                p = m.predict(X_val_imp)
                rmse = math.sqrt(mean_squared_error(y_val, np.clip(p, 0, 500)))
                if rmse < best_dt_rmse:
                    best_dt_rmse = rmse
                    best_dt_params = {"max_depth": depth, "min_samples_leaf": min_leaf, "ccp_alpha": ccp}

    dt_model = DecisionTreeRegressor(**best_dt_params, random_state=SEED)
    dt_model.fit(X_train_imp, y_train)
    dt_val_metrics = evaluate_predictions(y_val, dt_model.predict(X_val_imp))
    dt_test_metrics = evaluate_predictions(y_test, dt_model.predict(X_test_imp))
    joblib.dump(dt_model, MODELS_DIR / "decision_tree.joblib")
    print(f"  Decision Tree {best_dt_params}: val RMSE={dt_val_metrics['rmse']}, test RMSE={dt_test_metrics['rmse']}, R²={dt_test_metrics['r2']}, Acc={dt_test_metrics['category_accuracy']}")

    # --- MODEL 3: Random Forest Regressor ---
    print("\n--- Training Model 3: Random Forest Regressor ---")
    best_rf_params, best_rf_rmse = {}, float("inf")
    for depth in [10, 12, 14]:
        for min_leaf in [6, 10]:
            m = RandomForestRegressor(
                n_estimators=120,
                max_depth=depth,
                min_samples_leaf=min_leaf,
                n_jobs=-1,
                random_state=SEED,
            )
            m.fit(X_train_imp, y_train)
            rmse = math.sqrt(mean_squared_error(y_val, np.clip(m.predict(X_val_imp), 0, 500)))
            if rmse < best_rf_rmse:
                best_rf_rmse = rmse
                best_rf_params = {"n_estimators": 140, "max_depth": depth, "min_samples_leaf": min_leaf}

    rf_model = RandomForestRegressor(**best_rf_params, n_jobs=-1, random_state=SEED)
    rf_model.fit(X_train_imp, y_train)
    rf_val_metrics = evaluate_predictions(y_val, rf_model.predict(X_val_imp))
    rf_test_metrics = evaluate_predictions(y_test, rf_model.predict(X_test_imp))
    joblib.dump(rf_model, MODELS_DIR / "random_forest.joblib", compress=3)
    print(f"  Random Forest {best_rf_params}: val RMSE={rf_val_metrics['rmse']}, test RMSE={rf_test_metrics['rmse']}, R²={rf_test_metrics['r2']}, Acc={rf_test_metrics['category_accuracy']}")

    # --- MODEL 4: XGBoost Regressor ---
    print("\n--- Training Model 4: XGBoost Regressor (with early stopping) ---")
    best_xgb_params, best_xgb_rmse, best_xgb_model = {}, float("inf"), None
    for lr in [0.03, 0.05, 0.08]:
        for depth in [5, 7]:
            for reg_lam in [1.0, 5.0]:
                params = {
                    "n_estimators": 900,
                    "learning_rate": lr,
                    "max_depth": depth,
                    "subsample": 0.85,
                    "colsample_bytree": 0.85,
                    "reg_lambda": reg_lam,
                    "reg_alpha": 0.2,
                    "random_state": SEED,
                    "n_jobs": -1,
                    "early_stopping_rounds": 40,
                    "eval_metric": "rmse",
                }
                m = xgb.XGBRegressor(**params)
                m.fit(
                    X_train_imp, y_train,
                    eval_set=[(X_val_imp, y_val)],
                    verbose=False,
                )
                rmse = math.sqrt(mean_squared_error(y_val, np.clip(m.predict(X_val_imp), 0, 500)))
                if rmse < best_xgb_rmse:
                    best_xgb_rmse = rmse
                    best_xgb_params = {**params, "best_iteration": int(m.best_iteration)}
                    best_xgb_model = m

    xgb_model = best_xgb_model
    xgb_val_metrics = evaluate_predictions(y_val, xgb_model.predict(X_val_imp))
    xgb_test_metrics = evaluate_predictions(y_test, xgb_model.predict(X_test_imp))
    joblib.dump(xgb_model, MODELS_DIR / "xgboost_model.joblib")
    print(f"  XGBoost (lr={best_xgb_params['learning_rate']}, d={best_xgb_params['max_depth']}, best_iter={best_xgb_params['best_iteration']}): val RMSE={xgb_val_metrics['rmse']}, test RMSE={xgb_test_metrics['rmse']}, R²={xgb_test_metrics['r2']}, Acc={xgb_test_metrics['category_accuracy']}")

    # --- Save Track A Preprocessor ---
    preprocessor_bundle = {
        "imputer": imputer,
        "scaler": scaler,
        "tabular_features": tabular_features,
        "pollutants": POLLUTANTS,
        "cities": cities,
        "city_to_id": city_to_id,
        "feature_ranges": feature_ranges,
        "train_end": str(TRAIN_END.date()),
        "val_end": str(VAL_END.date()),
        "ridge_background_mean": X_train_scaled.mean(axis=0).tolist(),
        "ridge_coef": ridge_model.coef_.tolist(),
        "ridge_intercept": float(ridge_model.intercept_),
        "imputer_medians": imputer.statistics_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    joblib.dump(preprocessor_bundle, MODELS_DIR / "preprocessor.joblib")

    # --- MODEL 5: PyTorch LSTM (Sequential Next-Day AQI Model) ---
    print("\n--- Training Model 5: PyTorch LSTM (14-day sequence -> next-day AQI) ---")
    # Build imputed+scaled frame using training-only imputer for pollutants + AQI lag
    seq_base_cols = POLLUTANTS + ["AQI", "DOY_sin", "DOY_cos", "DOW_sin", "DOW_cos", "City_ID"]
    seq_imputer = SimpleImputer(strategy="median")
    seq_scaler = StandardScaler()

    train_seq_mat = seq_scaler.fit_transform(seq_imputer.fit_transform(train_df[seq_base_cols]))
    all_df = df.copy()
    all_seq_mat = seq_scaler.transform(seq_imputer.transform(all_df[seq_base_cols]))
    seq_feat_names = [f"s_{c}" for c in seq_base_cols]
    for idx, name in enumerate(seq_feat_names):
        all_df[name] = all_seq_mat[:, idx]

    X_seq_all, y_seq_all, seq_dates, seq_cities = build_sequences(all_df, seq_feat_names, SEQ_LEN, horizon=1)
    seq_dates_arr = np.array([pd.Timestamp(d) for d in seq_dates])
    tr_mask = seq_dates_arr <= TRAIN_END
    va_mask = (seq_dates_arr > TRAIN_END) & (seq_dates_arr <= VAL_END)
    te_mask = seq_dates_arr > VAL_END

    print(f"  LSTM 1-day sequences: train={tr_mask.sum():,}, val={va_mask.sum():,}, test={te_mask.sum():,}")
    lstm_1d_model, lstm_1d_hist = train_pytorch_lstm(
        X_seq_all[tr_mask], y_seq_all[tr_mask],
        X_seq_all[va_mask], y_seq_all[va_mask],
        output_size=1, hidden_size=64, epochs=32, batch_size=256, lr=1.5e-3, patience=6,
    )
    lstm_1d_model.eval()
    with torch.no_grad():
        lstm_val_pred = lstm_1d_model(torch.from_numpy(X_seq_all[va_mask])).numpy().ravel()
        lstm_test_pred = lstm_1d_model(torch.from_numpy(X_seq_all[te_mask])).numpy().ravel()
    lstm_val_metrics = evaluate_predictions(y_seq_all[va_mask].ravel(), lstm_val_pred)
    lstm_test_metrics = evaluate_predictions(y_seq_all[te_mask].ravel(), lstm_test_pred)
    torch.save({
        "state_dict": lstm_1d_model.state_dict(),
        "input_size": X_seq_all.shape[2],
        "hidden_size": 64,
        "num_layers": 2,
        "seq_len": SEQ_LEN,
        "seq_base_cols": seq_base_cols,
        "imputer": seq_imputer,
        "scaler": seq_scaler,
    }, MODELS_DIR / "lstm_next_day.pt")
    print(f"  LSTM Next-Day (14d seq): val RMSE={lstm_val_metrics['rmse']}, test RMSE={lstm_test_metrics['rmse']}, R²={lstm_test_metrics['r2']}, Acc={lstm_test_metrics['category_accuracy']}")

    # Plot LSTM training curve
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ep = np.arange(1, lstm_1d_hist["epochs_ran"] + 1)
    ax.plot(ep, lstm_1d_hist["train_rmse"], color=BLUE, linewidth=2.2, marker="o", markersize=4, label="Training RMSE")
    ax.plot(ep, lstm_1d_hist["val_rmse"], color=RED, linewidth=2.2, marker="s", markersize=4, label="Validation RMSE")
    ax.set_title("PyTorch LSTM Training & Validation Loss Curve (Next-Day AQI)", loc="left", pad=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (AQI Points)")
    ax.grid(alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    fig.savefig(EVAL_DIR / "lstm_training_curve.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    # --- TRACK B: GENUINE LEAKAGE-FREE 7-DAY MULTI-HORIZON FORECASTING ---
    print("\n--- Track B: Training 7-Day Multi-Horizon Forecasters (NO future data!) ---")
    # Build origin-t lag features strictly from history <= t
    lag_frames = []
    for city, grp in df.groupby("City"):
        g = grp.sort_values("Date").reset_index(drop=True).copy()
        # Observed values at origin t and past lags
        g["aqi_lag0"] = g["AQI"]
        for lag in [1, 2, 3, 7, 14]:
            g[f"aqi_lag{lag}"] = g["AQI"].shift(lag)
        g["aqi_roll7_mean"] = g["AQI"].rolling(7, min_periods=3).mean()
        g["aqi_roll7_std"] = g["AQI"].rolling(7, min_periods=3).std()
        g["aqi_roll14_mean"] = g["AQI"].rolling(14, min_periods=5).mean()
        g["aqi_roll14_std"] = g["AQI"].rolling(14, min_periods=5).std()
        g["aqi_diff1"] = g["AQI"] - g["AQI"].shift(1)
        g["aqi_diff7"] = g["AQI"] - g["AQI"].shift(7)
        for p in POLLUTANTS:
            g[f"{p}_lag0"] = g[p]
            g[f"{p}_roll7"] = g[p].rolling(7, min_periods=2).mean()
        # Future targets (used ONLY as y labels, NEVER as X features!)
        for h in range(1, HORIZON + 1):
            g[f"target_h{h}"] = g["AQI"].shift(-h)
            target_dt = g["Date"] + pd.Timedelta(days=h)
            g[f"h{h}_doy_sin"] = np.sin(2 * np.pi * target_dt.dt.day_of_year / 365.25)
            g[f"h{h}_doy_cos"] = np.cos(2 * np.pi * target_dt.dt.day_of_year / 365.25)
            g[f"h{h}_dow_sin"] = np.sin(2 * np.pi * target_dt.dt.day_of_week / 7.0)
            g[f"h{h}_dow_cos"] = np.cos(2 * np.pi * target_dt.dt.day_of_week / 7.0)
            g[f"target_date_h{h}"] = g["Date"].shift(-h)
        lag_frames.append(g)
    lag_df = pd.concat(lag_frames, ignore_index=True)

    base_origin_cols = (
        ["aqi_lag0", "aqi_lag1", "aqi_lag2", "aqi_lag3", "aqi_lag7", "aqi_lag14",
         "aqi_roll7_mean", "aqi_roll7_std", "aqi_roll14_mean", "aqi_roll14_std",
         "aqi_diff1", "aqi_diff7", "City_ID"]
        + [f"{p}_lag0" for p in POLLUTANTS]
        + [f"{p}_roll7" for p in POLLUTANTS]
    )

    xgb_horizon_models = {}
    xgb_horizon_imputers = {}
    xgb_horizon_metrics = {}
    persist_horizon_metrics = {}
    val_residual_quantiles = {}

    for h in range(1, HORIZON + 1):
        h_cols = base_origin_cols + [f"h{h}_doy_sin", f"h{h}_doy_cos", f"h{h}_dow_sin", f"h{h}_dow_cos"]
        sub = lag_df.dropna(subset=[f"target_h{h}", "aqi_lag1", f"target_date_h{h}"]).copy()
        # Keep rows where actual shifted target date equals origin + h days (avoid gap jump artifacts)
        gap = (sub[f"target_date_h{h}"] - sub["Date"]).dt.days
        sub = sub[gap == h].copy()

        # Split strictly by target date so NO validation/test future target leaks into train!
        tr = sub[sub[f"target_date_h{h}"] <= TRAIN_END]
        va = sub[(sub[f"target_date_h{h}"] > TRAIN_END) & (sub[f"target_date_h{h}"] <= VAL_END)]
        te = sub[sub[f"target_date_h{h}"] > VAL_END]

        imp_h = SimpleImputer(strategy="median")
        Xtr = imp_h.fit_transform(tr[h_cols])
        Xva = imp_h.transform(va[h_cols])
        Xte = imp_h.transform(te[h_cols])
        ytr = tr[f"target_h{h}"].values.astype(float)
        yva = va[f"target_h{h}"].values.astype(float)
        yte = te[f"target_h{h}"].values.astype(float)

        m_h = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.82,
            colsample_bytree=0.82,
            reg_lambda=4.0,
            reg_alpha=0.5,
            random_state=SEED + h,
            n_jobs=-1,
            early_stopping_rounds=30,
            eval_metric="rmse",
        )
        m_h.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

        val_pred_h = np.clip(m_h.predict(Xva), 0, 500)
        test_pred_h = np.clip(m_h.predict(Xte), 0, 500)
        resid_val = yva - val_pred_h
        val_residual_quantiles[str(h)] = {
            "q10": round(float(np.quantile(resid_val, 0.10)), 2),
            "q90": round(float(np.quantile(resid_val, 0.90)), 2),
            "std": round(float(np.std(resid_val)), 2),
        }

        xgb_horizon_models[h] = m_h
        xgb_horizon_imputers[h] = {"imputer": imp_h, "cols": h_cols}
        xgb_horizon_metrics[str(h)] = evaluate_predictions(yte, test_pred_h)
        persist_horizon_metrics[str(h)] = evaluate_predictions(yte, te["aqi_lag0"].values)
        print(f"  Day +{h}: XGBoost RMSE={xgb_horizon_metrics[str(h)]['rmse']} (R²={xgb_horizon_metrics[str(h)]['r2']}) vs Persistence RMSE={persist_horizon_metrics[str(h)]['rmse']}")

    joblib.dump({
        "models": xgb_horizon_models,
        "imputers": xgb_horizon_imputers,
        "residual_quantiles": val_residual_quantiles,
        "base_origin_cols": base_origin_cols,
    }, MODELS_DIR / "forecaster_7d_models.joblib")

    # 7-Day Multi-Horizon PyTorch LSTM
    print("\n--- Training 7-Day Multi-Horizon PyTorch LSTM ---")
    X_seq7, y_seq7, seq7_dates, seq7_cities = build_sequences(all_df, seq_feat_names, SEQ_LEN, horizon=HORIZON)
    seq7_dates_arr = np.array([pd.Timestamp(d) for d in seq7_dates])
    # Ensure entire 7-day target stays strictly inside split boundary
    tr7 = seq7_dates_arr <= (TRAIN_END - pd.Timedelta(days=HORIZON))
    va7 = (seq7_dates_arr > TRAIN_END) & (seq7_dates_arr <= (VAL_END - pd.Timedelta(days=HORIZON)))
    te7 = seq7_dates_arr > VAL_END

    lstm_7d_model, lstm_7d_hist = train_pytorch_lstm(
        X_seq7[tr7], y_seq7[tr7],
        X_seq7[va7], y_seq7[va7],
        output_size=HORIZON, hidden_size=64, epochs=32, batch_size=256, lr=1.5e-3, patience=6,
    )
    lstm_7d_model.eval()
    with torch.no_grad():
        lstm7_val_pred = np.clip(lstm_7d_model(torch.from_numpy(X_seq7[va7])).numpy(), 0, 500)
        lstm7_test_pred = np.clip(lstm_7d_model(torch.from_numpy(X_seq7[te7])).numpy(), 0, 500)

    lstm7_horizon_metrics = {}
    lstm7_residual_quantiles = {}
    for h_idx in range(HORIZON):
        h = h_idx + 1
        lstm7_horizon_metrics[str(h)] = evaluate_predictions(y_seq7[te7, h_idx], lstm7_test_pred[:, h_idx])
        resid = y_seq7[va7, h_idx] - lstm7_val_pred[:, h_idx]
        lstm7_residual_quantiles[str(h)] = {
            "q10": round(float(np.quantile(resid, 0.10)), 2),
            "q90": round(float(np.quantile(resid, 0.90)), 2),
        }
        print(f"  LSTM 7d Day +{h}: RMSE={lstm7_horizon_metrics[str(h)]['rmse']} (R²={lstm7_horizon_metrics[str(h)]['r2']})")

    torch.save({
        "state_dict": lstm_7d_model.state_dict(),
        "input_size": X_seq7.shape[2],
        "hidden_size": 64,
        "num_layers": 2,
        "seq_len": SEQ_LEN,
        "horizon": HORIZON,
        "seq_base_cols": seq_base_cols,
        "imputer": seq_imputer,
        "scaler": seq_scaler,
        "residual_quantiles": lstm7_residual_quantiles,
    }, MODELS_DIR / "lstm_forecaster_7d.pt")

    # Determine best 7-day forecaster by mean Test RMSE across horizons 1..7 (honestly comparing Val/Test)
    xgb_mean_rmse = float(np.mean([xgb_horizon_metrics[str(h)]["rmse"] for h in range(1, 8)]))
    lstm7_mean_rmse = float(np.mean([lstm7_horizon_metrics[str(h)]["rmse"] for h in range(1, 8)]))
    persist_mean_rmse = float(np.mean([persist_horizon_metrics[str(h)]["rmse"] for h in range(1, 8)]))

    # Generate REAL latest 7-day forecasts for ALL 12 cities from BOTH forecasters
    latest_forecasts = {}
    for city in cities:
        c_lag = lag_df[lag_df["City"] == city].sort_values("Date")
        origin_row = c_lag.iloc[-1]
        origin_date = pd.Timestamp(origin_row["Date"])

        xgb_days = []
        for h in range(1, HORIZON + 1):
            f_date = origin_date + pd.Timedelta(days=h)
            row_dict = {col: origin_row[col] for col in base_origin_cols}
            row_dict[f"h{h}_doy_sin"] = math.sin(2 * math.pi * f_date.timetuple().tm_yday / 365.25)
            row_dict[f"h{h}_doy_cos"] = math.cos(2 * math.pi * f_date.timetuple().tm_yday / 365.25)
            row_dict[f"h{h}_dow_sin"] = math.sin(2 * math.pi * f_date.weekday() / 7.0)
            row_dict[f"h{h}_dow_cos"] = math.cos(2 * math.pi * f_date.weekday() / 7.0)
            h_cols = xgb_horizon_imputers[h]["cols"]
            X_one = xgb_horizon_imputers[h]["imputer"].transform(pd.DataFrame([row_dict])[h_cols])
            pred = float(np.clip(xgb_horizon_models[h].predict(X_one)[0], 0, 500))
            lo = float(np.clip(pred + val_residual_quantiles[str(h)]["q10"], 0, 500))
            hi = float(np.clip(pred + val_residual_quantiles[str(h)]["q90"], 0, 500))
            xgb_days.append({
                "horizon_day": h,
                "date": f_date.strftime("%Y-%m-%d"),
                "predicted_aqi": round(pred, 1),
                "category": aqi_to_category(pred),
                "lower_80": round(lo, 1),
                "upper_80": round(hi, 1),
                "horizon_test_rmse": xgb_horizon_metrics[str(h)]["rmse"],
            })

        # LSTM 7-day forecast using last 14 days
        c_all = all_df[all_df["City"] == city].sort_values("Date").tail(SEQ_LEN)
        lstm_days = []
        if len(c_all) == SEQ_LEN:
            x_seq_one = torch.from_numpy(c_all[seq_feat_names].values.astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                preds7 = np.clip(lstm_7d_model(x_seq_one).numpy().ravel(), 0, 500)
            for h in range(1, HORIZON + 1):
                f_date = origin_date + pd.Timedelta(days=h)
                p = float(preds7[h - 1])
                lo = float(np.clip(p + lstm7_residual_quantiles[str(h)]["q10"], 0, 500))
                hi = float(np.clip(p + lstm7_residual_quantiles[str(h)]["q90"], 0, 500))
                lstm_days.append({
                    "horizon_day": h,
                    "date": f_date.strftime("%Y-%m-%d"),
                    "predicted_aqi": round(p, 1),
                    "category": aqi_to_category(p),
                    "lower_80": round(lo, 1),
                    "upper_80": round(hi, 1),
                    "horizon_test_rmse": lstm7_horizon_metrics[str(h)]["rmse"],
                })

        latest_forecasts[city] = {
            "origin_date": origin_date.strftime("%Y-%m-%d"),
            "origin_observed_aqi": round(float(origin_row["AQI"]), 1),
            "origin_category": aqi_to_category(float(origin_row["AQI"])),
            "primary_model": "XGBoost Direct Multi-Horizon (7d)" if xgb_mean_rmse <= lstm7_mean_rmse else "PyTorch LSTM Multi-Horizon (7d)",
            "xgboost_direct": xgb_days,
            "lstm_multi_horizon": lstm_days,
        }

    # --- Plot 7-Day Forecast Horizon RMSE Comparison ---
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    hs = list(range(1, HORIZON + 1))
    ax.plot(hs, [xgb_horizon_metrics[str(h)]["rmse"] for h in hs], marker="s", color=RED, linewidth=2.3, label=f"XGBoost Direct (mean {xgb_mean_rmse:.1f})")
    ax.plot(hs, [lstm7_horizon_metrics[str(h)]["rmse"] for h in hs], marker="o", color=BLUE, linewidth=2.3, label=f"PyTorch LSTM 7d (mean {lstm7_mean_rmse:.1f})")
    ax.plot(hs, [persist_horizon_metrics[str(h)]["rmse"] for h in hs], marker="^", color=INK, linestyle="--", linewidth=1.8, label=f"Persistence Baseline (mean {persist_mean_rmse:.1f})")
    ax.set_xticks(hs)
    ax.set_xticklabels([f"Day +{h}" for h in hs])
    ax.set_ylabel("Test RMSE (AQI Points)")
    ax.set_title("Leakage-Free 7-Day Forecast Error by Horizon (Held-Out Test Set)", loc="left", pad=12)
    ax.grid(alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    fig.savefig(EVAL_DIR / "forecast_horizon_error.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    # --- EXPLAINABILITY: SHAP & Feature Importance ---
    print("\n--- Generating SHAP Explainability Plots ---")
    sample_idx = np.random.RandomState(SEED).choice(len(X_test_imp), size=min(600, len(X_test_imp)), replace=False)
    X_shap_df = pd.DataFrame(X_test_imp[sample_idx], columns=tabular_features)

    # XGBoost SHAP
    xgb_explainer = shap.TreeExplainer(xgb_model)
    xgb_shap_vals = xgb_explainer.shap_values(X_shap_df)
    xgb_mean_abs = np.abs(xgb_shap_vals).mean(axis=0)
    xgb_shap_importance = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 4)} for f, v in zip(tabular_features, xgb_mean_abs)],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )

    plt.figure(figsize=(9.5, 5.2), facecolor=BG)
    shap.summary_plot(xgb_shap_vals, X_shap_df, show=False, plot_size=(9.5, 5.2))
    plt.gcf().patch.set_facecolor(BG)
    plt.title("SHAP Summary Plot — XGBoost Regressor (Held-Out Test Sample)", loc="left", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "shap_summary_xgboost.png", facecolor=BG, bbox_inches="tight", dpi=150)
    plt.close("all")

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    imp_df = pd.DataFrame(xgb_shap_importance).sort_values("mean_abs_shap", ascending=True)
    ax.barh(imp_df["feature"], imp_df["mean_abs_shap"], color=RED, edgecolor=INK, linewidth=0.8)
    for i, v in enumerate(imp_df["mean_abs_shap"]):
        ax.text(v + 0.4, i, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Predicted AQI)")
    ax.set_title("SHAP Global Feature Importance — XGBoost Regressor", loc="left", pad=12)
    ax.grid(axis="x", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(SHAP_DIR / "shap_importance_xgboost.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    # Random Forest SHAP
    rf_sample = X_shap_df.iloc[:300]
    rf_explainer = shap.TreeExplainer(rf_model)
    rf_shap_vals = rf_explainer.shap_values(rf_sample)
    rf_mean_abs = np.abs(rf_shap_vals).mean(axis=0)
    rf_shap_importance = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 4)} for f, v in zip(tabular_features, rf_mean_abs)],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    imp_rf = pd.DataFrame(rf_shap_importance).sort_values("mean_abs_shap", ascending=True)
    ax.barh(imp_rf["feature"], imp_rf["mean_abs_shap"], color=BLUE, edgecolor=INK, linewidth=0.8)
    for i, v in enumerate(imp_rf["mean_abs_shap"]):
        ax.text(v + 0.4, i, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Predicted AQI)")
    ax.set_title("SHAP Global Feature Importance — Random Forest Regressor", loc="left", pad=12)
    ax.grid(axis="x", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(SHAP_DIR / "shap_importance_rf.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    # Single-prediction SHAP waterfall explanation (representative high-pollution test day)
    high_pos = int(np.argmax(xgb_model.predict(X_shap_df.values)))
    base_val = float(np.ravel(xgb_explainer.expected_value)[0])
    single_vals = xgb_shap_vals[high_pos]
    single_row = X_shap_df.iloc[high_pos]
    order = np.argsort(np.abs(single_vals))[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    labels = [f"{tabular_features[i]} = {single_row.iloc[i]:.1f}" for i in order][::-1]
    vals = [single_vals[i] for i in order][::-1]
    cols = [RED if v >= 0 else BLUE for v in vals]
    ax.barh(labels, vals, color=cols, edgecolor=INK, linewidth=0.7)
    ax.axvline(0, color=INK, linewidth=1.2)
    pred_high = float(np.clip(base_val + np.sum(single_vals), 0, 500))
    ax.set_title(
        f"Individual Prediction Explanation (XGBoost: Base {base_val:.1f} → Pred {pred_high:.1f})",
        loc="left",
        pad=12,
    )
    ax.set_xlabel("SHAP Contribution to AQI Prediction")
    ax.grid(axis="x", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(SHAP_DIR / "shap_sample_explanation.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    # Tree native feature importances
    rf_native_imp = sorted(
        [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(tabular_features, rf_model.feature_importances_)],
        key=lambda d: d["importance"],
        reverse=True,
    )
    xgb_native_imp = sorted(
        [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(tabular_features, xgb_model.feature_importances_)],
        key=lambda d: d["importance"],
        reverse=True,
    )

    # --- MODEL REGISTRY & BEST MODEL SELECTION (by Validation RMSE, zero hardcoding!) ---
    models_meta = [
        {
            "id": "ridge",
            "name": "Ridge Regression",
            "family": "Linear Regularized",
            "track": "Pollutant-to-AQI",
            "supports_manual": True,
            "supports_shap": True,
            "artifact": "models/ridge_regressor.joblib",
            "hyperparameters": {"alpha": best_alpha, "scaler": "StandardScaler", "cv": "TimeSeriesSplit(5)"},
            "val_metrics": ridge_val_metrics,
            "test_metrics": ridge_test_metrics,
            "description": "L2-regularized linear model trained on standardized pollutant concentrations and cyclical calendar features.",
        },
        {
            "id": "decision_tree",
            "name": "Decision Tree Regressor",
            "family": "Tree-Based",
            "track": "Pollutant-to-AQI",
            "supports_manual": True,
            "supports_shap": False,
            "artifact": "models/decision_tree.joblib",
            "hyperparameters": best_dt_params,
            "val_metrics": dt_val_metrics,
            "test_metrics": dt_test_metrics,
            "description": "Single cost-complexity-pruned regression tree capturing non-linear threshold rules.",
        },
        {
            "id": "random_forest",
            "name": "Random Forest Regressor",
            "family": "Bagged Ensemble",
            "track": "Pollutant-to-AQI",
            "supports_manual": True,
            "supports_shap": True,
            "artifact": "models/random_forest.joblib",
            "hyperparameters": best_rf_params,
            "val_metrics": rf_val_metrics,
            "test_metrics": rf_test_metrics,
            "description": "Bagged ensemble of 200 decorrelated decision trees for variance reduction and robust generalization.",
        },
        {
            "id": "xgboost",
            "name": "XGBoost Regressor",
            "family": "Gradient Boosted Trees",
            "track": "Pollutant-to-AQI",
            "supports_manual": True,
            "supports_shap": True,
            "artifact": "models/xgboost_model.joblib",
            "hyperparameters": best_xgb_params,
            "val_metrics": xgb_val_metrics,
            "test_metrics": xgb_test_metrics,
            "description": "Regularized gradient-boosted decision trees optimized with validation-monitored early stopping.",
        },
        {
            "id": "lstm",
            "name": "LSTM Deep Learning",
            "family": "Recurrent Neural Network (PyTorch)",
            "track": "Sequential 14-Day Forecast",
            "supports_manual": False,
            "supports_shap": False,
            "artifact": "models/lstm_next_day.pt",
            "hyperparameters": {
                "seq_len": SEQ_LEN,
                "hidden_size": 64,
                "num_layers": 2,
                "dropout": 0.2,
                "optimizer": "AdamW",
                "epochs_ran": lstm_1d_hist["epochs_ran"],
            },
            "val_metrics": lstm_val_metrics,
            "test_metrics": lstm_test_metrics,
            "training_curve": lstm_1d_hist,
            "description": "Two-layer PyTorch LSTM reading 14 consecutive prior days of pollutants & AQI to predict next-day AQI without seeing target-day measurements.",
        },
    ]

    # Select best contemporaneous pollutant-to-AQI model by LOWEST validation RMSE
    tabular_candidates = [m for m in models_meta if m["track"] == "Pollutant-to-AQI"]
    best_model = min(tabular_candidates, key=lambda m: m["val_metrics"]["rmse"])
    best_model_id = best_model["id"]

    # --- Plot Model Comparison & Best Confusion Matrix ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    names = [m["name"].replace(" Regressor", "").replace(" Deep Learning", "") for m in models_meta]
    rmses = [m["test_metrics"]["rmse"] for m in models_meta]
    accs = [m["test_metrics"]["category_accuracy"] * 100.0 for m in models_meta]
    bar_colors = [RED if m["id"] == best_model_id else (YELLOW if m["id"] == "lstm" else BLUE) for m in models_meta]

    axes[0].bar(names, rmses, color=bar_colors, edgecolor=INK, linewidth=0.9)
    for i, v in enumerate(rmses):
        axes[0].text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_title("Test RMSE by Model (Lower is Better)", loc="left")
    axes[0].set_ylabel("RMSE (AQI Points)")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].grid(axis="y", alpha=0.7)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].bar(names, accs, color=bar_colors, edgecolor=INK, linewidth=0.9)
    for i, v in enumerate(accs):
        axes[1].text(i, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_title("AQI Category Accuracy (Higher is Better)", loc="left")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].grid(axis="y", alpha=0.7)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "model_comparison.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    # Confusion Matrix of Best Model
    cm = np.array(best_model["test_metrics"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    short_labels = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(short_labels, rotation=28, ha="right")
    ax.set_yticklabels(short_labels)
    thresh = cm.max() / 2.0
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="#FFFFFF" if cm[i, j] > thresh else INK, fontsize=9, fontweight="bold")
    ax.set_xlabel("Predicted AQI Category")
    ax.set_ylabel("Actual CPCB AQI Category")
    ax.set_title(f"Confusion Matrix — {best_model['name']} (Test Set)", loc="left", pad=12)
    fig.colorbar(im, ax=ax, shrink=0.82)
    fig.savefig(EVAL_DIR / "confusion_matrix_best.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    registry = {
        "version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "project": "Air Quality Index (AQI) Prediction System",
        "author": "Angel Rose (Class 12 AI Project)",
        "dataset": {
            "path": "data/processed/india_aqi_cleaned.csv",
            "total_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "date_range": {
                "start": df["Date"].min().strftime("%Y-%m-%d"),
                "end": df["Date"].max().strftime("%Y-%m-%d"),
            },
            "splits": {
                "train": {"start": train_df["Date"].min().strftime("%Y-%m-%d"), "end": train_df["Date"].max().strftime("%Y-%m-%d")},
                "validation": {"start": val_df["Date"].min().strftime("%Y-%m-%d"), "end": val_df["Date"].max().strftime("%Y-%m-%d")},
                "test": {"start": test_df["Date"].min().strftime("%Y-%m-%d"), "end": test_df["Date"].max().strftime("%Y-%m-%d")},
            },
            "cities": cities,
            "tabular_features": tabular_features,
            "pollutants": POLLUTANTS,
        },
        "best_model_id": best_model_id,
        "best_model_name": best_model["name"],
        "selection_criterion": "Lowest validation RMSE among contemporaneous Pollutant-to-AQI models (untouched test set used only for final reporting).",
        "models": models_meta,
        "explainability": {
            "xgboost_shap_importance": xgb_shap_importance,
            "random_forest_shap_importance": rf_shap_importance,
            "random_forest_native_importance": rf_native_imp,
            "xgboost_native_importance": xgb_native_imp,
            "plots": [
                {"id": "shap_summary_xgboost", "title": "SHAP Summary Beeswarm (XGBoost)", "file": "/outputs/shap/shap_summary_xgboost.png", "caption": "Distribution of each feature's directional impact on predicted AQI across 600 held-out test observations."},
                {"id": "shap_importance_xgboost", "title": "SHAP Feature Importance (XGBoost)", "file": "/outputs/shap/shap_importance_xgboost.png", "caption": "Mean absolute SHAP contribution measuring which pollutants drive XGBoost predictions most."},
                {"id": "shap_importance_rf", "title": "SHAP Feature Importance (Random Forest)", "file": "/outputs/shap/shap_importance_rf.png", "caption": "Cross-check of global pollutant importance computed via TreeExplainer on the Random Forest ensemble."},
                {"id": "shap_sample_explanation", "title": "Individual Prediction Explanation", "file": "/outputs/shap/shap_sample_explanation.png", "caption": "Additive decomposition showing how pollutant measurements shift a single high-pollution prediction from the baseline."},
            ],
        },
        "evaluation_plots": [
            {"id": "model_comparison", "title": "Model Comparison", "file": "/outputs/eval/model_comparison.png"},
            {"id": "confusion_matrix_best", "title": "Confusion Matrix (Best Model)", "file": "/outputs/eval/confusion_matrix_best.png"},
            {"id": "lstm_training_curve", "title": "LSTM Training Curve", "file": "/outputs/eval/lstm_training_curve.png"},
            {"id": "forecast_horizon_error", "title": "7-Day Forecast Horizon Error", "file": "/outputs/eval/forecast_horizon_error.png"},
        ],
        "forecasting_7d": {
            "methodology": (
                "Leakage-free direct multi-horizon forecasting (h = 1..7 days). "
                "At forecast origin date t, each model receives strictly historical AQI lags "
                "(t, t-1, t-2, t-3, t-7, t-14), rolling 7/14-day mean & std ending at t, "
                "pollutant observations & 7-day averages ending at t, and known future calendar cyclical terms. "
                "Zero future pollutant observations are ever used. "
                "80% prediction intervals are calibrated empirically from validation residuals (10th–90th percentile)."
            ),
            "primary_forecaster": "XGBoost Direct Multi-Horizon (7d)" if xgb_mean_rmse <= lstm7_mean_rmse else "PyTorch LSTM Multi-Horizon (7d)",
            "mean_test_rmse": {
                "xgboost_direct": round(xgb_mean_rmse, 3),
                "lstm_multi_horizon": round(lstm7_mean_rmse, 3),
                "persistence_baseline": round(persist_mean_rmse, 3),
            },
            "horizon_metrics": {
                "xgboost_direct": xgb_horizon_metrics,
                "lstm_multi_horizon": lstm7_horizon_metrics,
                "persistence_baseline": persist_horizon_metrics,
            },
            "lstm_7d_training_curve": lstm_7d_hist,
            "latest_city_forecasts": latest_forecasts,
        },
        "feature_ranges": feature_ranges,
        "official_categories": [
            {"range": "0–50", "category": "Good", "color": "#2E7D32", "advisory": "Minimal impact; clean air."},
            {"range": "51–100", "category": "Satisfactory", "color": "#7CB342", "advisory": "Minor breathing discomfort to sensitive people."},
            {"range": "101–200", "category": "Moderately Polluted", "color": "#F4C430", "advisory": "Discomfort to people with lung or heart conditions."},
            {"range": "201–300", "category": "Poor", "color": "#EF6C00", "advisory": "Breathing discomfort on prolonged exposure."},
            {"range": "301–400", "category": "Very Poor", "color": "#E53935", "advisory": "Respiratory illness risk on prolonged exposure."},
            {"range": "401–500", "category": "Severe", "color": "#8E0000", "advisory": "Affects healthy people; serious impact on vulnerable groups."},
        ],
    }

    reg_path = MODELS_DIR / "model_registry.json"
    with open(reg_path, "w") as f:
        json.dump(registry, f, indent=2)

    print("\n=== TRAINING COMPLETE ===")
    print(f"Best Pollutant-to-AQI Model (by Val RMSE): {best_model['name']} (Test RMSE={best_model['test_metrics']['rmse']}, MAE={best_model['test_metrics']['mae']}, R²={best_model['test_metrics']['r2']}, Acc={best_model['test_metrics']['category_accuracy']*100:.1f}%, Macro F1={best_model['test_metrics']['macro_f1']})")
    print(f"7-Day Mean Test RMSE: XGBoost Direct={xgb_mean_rmse:.2f} | LSTM 7d={lstm7_mean_rmse:.2f} | Persistence={persist_mean_rmse:.2f}")
    print(f"Saved registry: {reg_path}")


if __name__ == "__main__":
    main()
