# Air Quality Index (AQI) Prediction System

**Made by Angel Rose**
*Class 12 AI Project*

---

## 1. Project Overview

The **Air Quality Index (AQI) Prediction System** is an end-to-end machine learning, deep learning, and environmental research platform built to analyze multi-year air pollution observations across **12 major Indian cities** and generate **genuine, locally computed AQI predictions and 7-day forecasts**.

Unlike API-wrapper dashboards that fetch third-party forecast numbers, **zero external AQI prediction APIs** are called anywhere in this application. Every single prediction, category classification, SHAP explanation, and 7-day forecast is generated directly from locally trained and permanently saved Python models loaded into memory.

---

## 2. Project Objectives

- Collect and rigorously clean multi-year **observed** Indian air pollution measurements (2019–2026) from official Central Pollution Control Board (CPCB) archives.
- Enforce strict anti-leakage machine learning practices (chronological splits, training-only imputation and scaling, lag-only multi-horizon forecasting).
- Train, tune, evaluate, compare, and permanently save five diverse algorithms spanning linear models, decision trees, ensembles, gradient boosting, and deep learning (PyTorch LSTM).
- Provide transparent **SHAP explainability** for both global pollutant importance and individual predictions.
- Deliver a genuine **7-day multi-horizon forecasting system** with validation-calibrated 80% prediction intervals.
- Present findings inside a responsive **Bauhaus-styled research dashboard** deployable on Render.

---

## 3. Features

- **Home Dashboard**: Dataset coverage, model count, best-performing model (selected strictly by validation RMSE), benchmark chart, and next-day city outlooks.
- **City Explorer**: Interactive historical trends (2019–2026 monthly & recent 180 daily observations), individual pollutant curves, official CPCB category distribution, and 7-day forecasts with toggleable **XGBoost Direct** and **PyTorch LSTM** models.
- **Manual AQI Prediction**: Validated pollutant input form (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`, `NH3`), model selector, out-of-distribution range warnings, explicit `"Prediction generated: <Model Name>."` labeling, and live per-prediction **SHAP contribution chart**.
- **India-Wide Comparison**: Multi-city monthly trend overlay (1–6 simultaneous cities), pollutant ranking bars, 100% stacked category distribution, and sortable city summary table.
- **Model Performance & SHAP Dashboard**: Exact held-out test metrics table, interactive 6×6 confusion matrix switcher, PyTorch LSTM learning curve, 7-day horizon degradation chart vs persistence baseline, and saved SHAP plot gallery.
- **EDA & Dataset Report**: Complete data quality audit, chronological split timeline, outlier flagging report, and all 10 saved exploratory figures.

---

## 4. Technology Stack

- **Machine Learning & Deep Learning (Python 3.11)**: `scikit-learn`, `xgboost`, `torch` (PyTorch CPU LSTM), `shap`, `pandas`, `numpy`, `scipy`, `joblib`
- **Data Visualization (Offline & Interactive)**: `matplotlib`, `seaborn`, `recharts`
- **Frontend Dashboard**: React 19, TypeScript, Vite, Tailwind CSS v4 (Bauhaus Design System)
- **Serving & Deployment**:
  - Express + persistent Python inference worker (`server.ts` + `scripts/predict_worker.py`) for local full-stack execution
  - Flask + Gunicorn (`app.py`) for Render Python deployment

---

## 5. Dataset Sources

- **Primary Authority**: Central Pollution Control Board (CPCB) India — Daily 24-hour station measurements and daily 4 p.m. city AQI reports (`https://airquality.cpcb.gov.in/`).
- **Open Archive Mirror**: [`Vonter/india-cpcb-aqi`](https://github.com/Vonter/india-cpcb-aqi) under Open Database License (ODbL 1.0).
- **Integrity Guarantee**: Only observed historical measurements are downloaded. No external prediction/forecast APIs or reverse-engineered synthetic pollutants are used.

---

## 6. Dataset Description

- **Actual Date Range**: `2019-01-01` to `2026-11-30` (~7.9 years)
- **Supported Cities (12)**: Ahmedabad, Bengaluru, Bhopal, Chennai, Delhi, Hyderabad, Jaipur, Kolkata, Lucknow, Mumbai, Patna, Pune
- **Raw Station Records Filtered**: `405,995` station-day records
- **Merged City-Day Records**: `34,013`
- **Cleaned Dataset Rows**: `34,011` (all with observed official CPCB AQI target and ≥3 observed pollutants)
- **Criteria Pollutants**: `PM2.5` (µg/m³), `PM10` (µg/m³), `NO2` (µg/m³), `SO2` (µg/m³), `CO` (mg/m³), `O3` (µg/m³), `NH3` (µg/m³)
- **Meteorological Variables**: Ambient temperature (`Temp`, °C), relative humidity (`Humidity`, %), wind speed (`WindSpeed`, m/s)
- **Target Variable**: Official CPCB daily 4 p.m. `AQI` (0–500 scale)

---

## 7. Data Preprocessing

Implemented in `scripts/prepare_data.py`:

1. City name normalization (`Bangalore` → `Bengaluru`, `Bombay` → `Mumbai`, etc.).
2. UTC-safe timestamp parsing and normalization to midnight.
3. Duplicate checks and removal (`0` station duplicates, `0` city-day duplicates found in this archive slice).
4. Physical sensor-bound validation converting impossible glitches to `NaN` (`Temp`: 237 flagged, `Humidity`: 14 flagged, `WindSpeed`: 334 flagged, criteria pollutants & AQI: 0 out-of-range).
5. Robust station-to-city aggregation using daily **median** across monitoring stations.
6. Calendar & IMD season feature engineering (`Year`, `Month`, `Day`, `DayOfWeek`, `DayOfYear`, `Season`).
7. **Missing-Value Policy**: Raw missing values are preserved in `data/processed/india_aqi_cleaned.csv`. Missingness before cleaning: `PM2.5` 0.03%, `PM10` 3.46%, `NO2` 0.11%, `SO2` 0.19%, `CO` 0.03%, `O3` 0.14%, `NH3` 8.28%, `Temp` 11.22%, `Humidity` 2.95%, `WindSpeed` 0.76%, `AQI` 0.00%. Median imputation is fit **strictly on the training split only** during training.

---

## 8. Exploratory Data Analysis

Generated by `scripts/generate_eda.py` and saved under `outputs/eda/`:

1. `01_historical_aqi_trend.png` — Historical AQI trend with 30-day rolling mean & metro comparisons
2. `02_city_aqi_comparison.png` — City-wise mean AQI with median & IQR
3. `03_pollutant_correlation_heatmap.png` — Pollutant, weather & AQI Pearson correlation matrix
4. `04_pm25_distribution.png` — PM2.5 histogram vs CPCB 60 µg/m³ NAAQS standard
5. `05_pm10_distribution.png` — PM10 histogram vs CPCB 100 µg/m³ NAAQS standard
6. `06_aqi_category_distribution.png` — Official CPCB category breakdown
7. `07_monthly_aqi_trends.png` — Monthly pollution cycle across India
8. `08_seasonal_aqi_trends.png` — IMD seasonal AQI comparison
9. `09_missing_values.png` — Missing-value profile before imputation
10. `10_pollutant_aqi_relationships.png` — Scatter distributions & binned median trends vs AQI

---

## 9. Machine Learning Algorithms

1. **Ridge Regression** — `StandardScaler` + L2 regularization tuned with 5-fold `TimeSeriesSplit` (`alpha = 0.01`).
2. **Decision Tree Regressor** — Pruned regression tree tuned over depth, minimum leaf samples, and cost-complexity alpha (`max_depth = 12, min_samples_leaf = 20, ccp_alpha = 0.5`).
3. **Random Forest Regressor** — Bagged ensemble tuned over depth & leaf size (`n_estimators = 200, max_depth = 16, min_samples_leaf = 6`).
4. **XGBoost Regressor** — Regularized gradient boosting with validation-monitored early stopping (`learning_rate = 0.03, max_depth = 7, best_iteration = 138`).

---

## 10. Deep Learning — LSTM

Built genuinely in **PyTorch** (`AQILSTMModel`):

- **Architecture**: 2-layer LSTM (`hidden_size = 64`, `dropout = 0.2`) followed by a `Linear(64→32) + ReLU + Dropout + Linear(32→output)` head.
- **Optimization**: `AdamW` (`lr = 1.5e-3`, `weight_decay = 1e-4`), gradient clipping (`1.0`), `ReduceLROnPlateau` scheduler, and early stopping monitored on validation RMSE.
- **Two Trained Networks**:
  1. `models/lstm_next_day.pt` — 14-day historical sequence → next-day AQI (`early stopping at epoch 18`, best val RMSE `18.845`).
  2. `models/lstm_forecaster_7d.pt` — 14-day historical sequence → 7-day vector `[t+1 .. t+7]` (`early stopping at epoch 15`, best val RMSE `29.939`).

---

## 11. Model Training Methodology

Chronological splitting across all 12 cities (`scripts/train_models.py`):

| Split | Date Range | Rows | Share |
| ----- | ---------- | ---- | ----- |
| Training | `2019-01-01` to `2024-06-30` | `23,427` | 68.9% |
| Validation | `2024-07-01` to `2025-08-31` | `5,124` | 15.1% |
| Test (Untouched) | `2025-09-01` to `2026-11-30` | `5,460` | 16.1% |

Model selection chooses the winner solely by **lowest validation RMSE** among contemporaneous Pollutant-to-AQI models. The test set is evaluated once for final reporting.

---

## 12. Data Leakage Prevention

1. Strict chronological train/validation/test split — zero random shuffling of dates.
2. `SimpleImputer(strategy="median")` and `StandardScaler()` are fit **only on the training set**.
3. `Prominent_Pollutant`, `AQI_Category`, and any AQI-derived variables are strictly excluded from tabular inputs.
4. Time-series LSTM sequences and 7-day direct horizon targets verify that target timestamps fall strictly inside their split boundary.
5. 7-day forecasting uses **only historical data ≤ origin date `t`** plus known cyclical calendar terms.

---

## 13. Model Evaluation Metrics

- **Regression**: RMSE, MAE, R², and MAPE (computed strictly where actual `AQI ≥ 10`).
- **Official Indian CPCB AQI Category Classification**:
  - `0–50`: Good
  - `51–100`: Satisfactory
  - `101–200`: Moderately Polluted
  - `201–300`: Poor
  - `301–400`: Very Poor
  - `401–500`: Severe
- **Classification Metrics**: Category Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, and 6×6 Confusion Matrix.

---

## 14. Actual Model Performance Results

Measured strictly on the untouched held-out test set (`2025-09-01` to `2026-11-30`, `5,460` rows):

| Model | Track | Val RMSE | Test RMSE | MAE | R² | MAPE | Category Accuracy | Macro F1 | Weighted F1 |
| ----- | ----- | -------- | --------- | --- | -- | ---- | ----------------- | -------- | ----------- |
| **Random Forest Regressor (Selected Best)** | Pollutant-to-AQI | **14.062** | 14.363 | **10.181** | 0.9428 | **10.47%** | 83.81% | **0.7798** | 0.8304 |
| XGBoost Regressor | Pollutant-to-AQI | 14.227 | **14.331** | 10.431 | **0.9431** | 10.94% | 83.64% | 0.7622 | 0.8263 |
| Decision Tree Regressor | Pollutant-to-AQI | 14.788 | 14.874 | 10.471 | 0.9387 | 10.71% | **84.14%** | 0.7378 | **0.8357** |
| Ridge Regression | Pollutant-to-AQI | 16.220 | 16.755 | 12.235 | 0.9222 | 12.30% | 81.17% | 0.6578 | 0.8037 |
| PyTorch LSTM (14-day seq) | Next-Day Forecast | 18.845 | 19.235 | 13.303 | 0.8975 | 13.15% | 80.99% | 0.6099 | 0.8021 |

*(Note: **Random Forest Regressor** was selected as best model because it achieved the lowest validation RMSE of `14.062`, highest Macro F1 of `0.7798`, and lowest test MAE of `10.181`. Notice LSTM does not see target-day pollutants, so its task is strictly harder.)*

---

## 15. Model Explainability using SHAP

Exact `shap.TreeExplainer` values were computed on held-out test samples for both **XGBoost** and **Random Forest**. Top 5 drivers (XGBoost mean `|SHAP|` impact on predicted AQI):

1. `PM2.5` — `27.63`
2. `PM10` — `17.42`
3. `City_ID` — `2.59`
4. `CO` — `1.68`
5. `Month_cos` (Seasonality) — `1.46`

Saved plots under `outputs/shap/`:
- `shap_summary_xgboost.png`
- `shap_importance_xgboost.png`
- `shap_importance_rf.png`
- `shap_sample_explanation.png`

---

## 16. Seven-Day Forecasting Methodology

Two independent leakage-free forecasting systems predict Days `+1` through `+7` using only past observations `≤ origin t`:

1. **XGBoost Direct Multi-Horizon (Primary)** — 7 dedicated XGBoost models trained per horizon `h = 1..7` on AQI lags (`0, 1, 2, 3, 7, 14`), 7/14-day rolling statistics, pollutant lags & rolling means, and cyclical calendar features for `t + h`.
2. **PyTorch LSTM Multi-Horizon (7d)** — Sequence-to-vector network mapping the last 14 observed days directly to all 7 future days.

**Actual Held-Out Test RMSE by Horizon:**

| Horizon | XGBoost Direct | PyTorch LSTM (7d) | Naive Persistence Baseline |
| ------- | -------------- | ----------------- | -------------------------- |
| Day +1 | **19.581** | 25.871 | 23.998 |
| Day +2 | **26.927** | 29.181 | 31.483 |
| Day +3 | **29.886** | 31.143 | 35.121 |
| Day +4 | **31.573** | 32.493 | 37.445 |
| Day +5 | **32.519** | 33.329 | 39.069 |
| Day +6 | **33.166** | 34.070 | 40.458 |
| Day +7 | **33.927** | 34.643 | 41.236 |
| **Mean (7d)** | **29.654** | **31.533** | **35.544** |

80% prediction intervals are empirically calibrated per horizon using the 10th and 90th percentiles of validation residuals.

---

## 17. Project Directory Structure

```text
├── app.py                          # Flask + Gunicorn server for Render deployment
├── server.ts                       # Express server + persistent Python ML worker
├── requirements.txt                # Python dependencies
├── runtime.txt                     # Python 3.11.9 runtime pin
├── render.yaml                     # Render Blueprint config
├── scripts/
│   ├── prepare_data.py             # Download, clean & audit CPCB 2019–2026 dataset
│   ├── generate_eda.py             # Generate all 10 Bauhaus EDA plots & dashboard JSON
│   ├── train_models.py             # Train all 5 models + 7d forecasters + SHAP
│   └── predict_worker.py           # Resident JSON-RPC inference + SHAP engine
├── data/processed/
│   ├── india_aqi_cleaned.csv       # Cleaned 34,011-row dataset
│   ├── data_quality_report.json    # Complete preprocessing & missingness audit
│   └── dashboard_summary.json      # Compact pre-aggregated UI data
├── models/
│   ├── ridge_regressor.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── xgboost_model.joblib
│   ├── lstm_next_day.pt
│   ├── lstm_forecaster_7d.pt
│   ├── forecaster_7d_models.joblib
│   ├── preprocessor.joblib
│   └── model_registry.json
├── outputs/
│   ├── eda/                        # 10 saved EDA figures
│   ├── shap/                       # 4 saved SHAP figures
│   └── eval/                       # 4 evaluation & learning curve figures
├── tests/
│   └── test_pipeline.py            # 8 automated scientific & integrity unit tests
└── src/                            # Bauhaus React + TypeScript dashboard
```

---

## 18. Installation Instructions

```bash
# Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Node frontend dependencies
npm install
```

---

## 19. How to Run Locally

```bash
npm run build
npm run dev
# Open http://localhost:3000
```

---

## 20. How to Train the Models

To reproduce the entire pipeline from scratch:

```bash
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/generate_eda.py
.venv/bin/python scripts/train_models.py
.venv/bin/python tests/test_pipeline.py
```

---

## 21. How to Run the Dashboard

- **Development (Express + Vite + Local Python Worker)**: `npm run dev`
- **Production (Flask + Gunicorn serving built `dist/`)**:
  ```bash
  npm run build
  gunicorn app:app --bind 0.0.0.0:3000 --workers 1 --threads 4 --timeout 120
  ```

---

## 22. Render Deployment Instructions

1. Ensure `dist/`, `models/`, `data/processed/`, and `outputs/` are committed (total ~58 MB; large raw zip downloads are automatically removed after processing).
2. Connect the repository to [Render](https://render.com) as a **Blueprint** (reads `render.yaml`) or **Web Service**:
   - **Runtime**: Python `3.11.9` (`runtime.txt`)
   - **Build Command**: `pip install --upgrade pip && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
   - **Health Check Path**: `/api/health`
3. Render binds to `$PORT` automatically. Models are loaded **once** into memory on boot and never retrained on startup. Because Render's default disk is ephemeral, keep saved `models/` checked into the repository or mount a persistent disk if retraining in production.

---

## 23. Saved Model Information

- **Registry**: `models/model_registry.json` (version `1.0.0`)
- **Total Artifacts Size**: ~50 MB across all 5 primary models, both PyTorch LSTMs, 7-day direct XGBoost models, preprocessors, and feature-range statistics.
- **Security**: Only locally generated project files are loaded; never accept or deserialize untrusted external model uploads.

---

## 24. Limitations

- Daily 7-day forecasting cannot observe sudden unforecasted events such as dust storms, stubble-burning spikes, fireworks, or abrupt meteorological fronts without live numerical weather prediction (NWP) feeds.
- Extreme `Severe` days represent a small minority (`168` rows / `0.49%` of dataset), which lowers macro-averaged recall/F1 on the rarest tail class compared to `Satisfactory` and `Moderately Polluted`.
- The PyTorch LSTM consumes 14 consecutive prior days and therefore serves sequential forecasting rather than single-row manual input.

---

## 25. Future Improvements

- Incorporate historical meteorological reanalysis variables (`Temp`, `Humidity`, `WindSpeed`, boundary layer height) into the multi-horizon forecasting models.
- Expand station-level spatial graph modeling (GNN / spatio-temporal Transformer) across adjacent Indo-Gangetic Plain cities.
- Add conformal prediction intervals conditioned on city and season for tighter coverage across monsoon vs winter regimes.
- Support automated scheduled offline retraining as CPCB publishes new monthly historical archives.

---

## 26. Project Credits

**Air Quality Index (AQI) Prediction System**
**Made by Angel Rose** — *Class 12 AI Project*
Historical data attributed to the **Central Pollution Control Board (CPCB), India**, archived openly under ODbL 1.0 via `Vonter/india-cpcb-aqi`.
