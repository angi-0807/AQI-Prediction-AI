#!/usr/bin/env python3
"""
Generate all 10 Exploratory Data Analysis (EDA) plots with a unified Bauhaus
editorial aesthetic and export compact dashboard summary JSON.

Plots saved under outputs/eda/:
  01_historical_aqi_trend.png
  02_city_aqi_comparison.png
  03_pollutant_correlation_heatmap.png
  04_pm25_distribution.png
  05_pm10_distribution.png
  06_aqi_category_distribution.png
  07_monthly_aqi_trends.png
  08_seasonal_aqi_trends.png
  09_missing_values.png
  10_pollutant_aqi_relationships.png

Made by Angel Rose | Class 12 AI Project
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "india_aqi_cleaned.csv"
RAW_PATH = ROOT / "data" / "raw" / "cpcb_target_cities_raw.csv"
EDA_DIR = ROOT / "outputs" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# Bauhaus palette
BG = "#F5F3ED"
INK = "#171717"
RED = "#E53935"
YELLOW = "#F4C430"
BLUE = "#2455A4"
GREY = "#E6E4DE"
MUTED = "#5A5A55"

CAT_ORDER = [
    "Good",
    "Satisfactory",
    "Moderately Polluted",
    "Poor",
    "Very Poor",
    "Severe",
]
CAT_COLORS = {
    "Good": "#2E7D32",
    "Satisfactory": "#7CB342",
    "Moderately Polluted": "#F4C430",
    "Poor": "#EF6C00",
    "Very Poor": "#E53935",
    "Severe": "#8E0000",
}
POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]


def apply_bauhaus_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": INK,
        "axes.linewidth": 1.1,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": INK,
        "grid.color": "#CFCBC2",
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "legend.frameon": True,
        "legend.facecolor": BG,
        "legend.edgecolor": INK,
        "legend.fontsize": 9,
        "savefig.facecolor": BG,
        "savefig.dpi": 160,
        "font.family": "DejaVu Sans",
    })


def save_fig(fig: plt.Figure, name: str) -> None:
    path = EDA_DIR / name
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT)}")


def main() -> None:
    apply_bauhaus_style()
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    raw_df = pd.read_csv(RAW_PATH, parse_dates=["Date"]) if RAW_PATH.exists() else df.copy()

    # 1. Historical AQI trend (national daily median + 30-day rolling mean + key metros)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    daily = df.groupby("Date")["AQI"].mean().sort_index()
    roll30 = daily.rolling(30, min_periods=7).mean()
    ax.fill_between(daily.index, daily.values, color=GREY, alpha=0.85, label="Daily mean (all cities)")
    ax.plot(roll30.index, roll30.values, color=INK, linewidth=2.2, label="30-day rolling mean")
    for city, col in [("Delhi", RED), ("Mumbai", BLUE), ("Bengaluru", "#2E7D32")]:
        if city in df["City"].values:
            c_roll = (
                df[df["City"] == city].groupby("Date")["AQI"].mean().sort_index().rolling(45, min_periods=10).mean()
            )
            ax.plot(c_roll.index, c_roll.values, color=col, linewidth=1.4, alpha=0.85, label=f"{city} (45d avg)")
    ax.axhline(100, color="#7CB342", linestyle="--", linewidth=0.9, alpha=0.8)
    ax.axhline(200, color=YELLOW, linestyle="--", linewidth=1.0, alpha=0.9)
    ax.axhline(300, color=RED, linestyle="--", linewidth=0.9, alpha=0.8)
    ax.set_title("Historical Daily AQI Trend Across Indian Cities", loc="left", pad=12)
    ax.set_ylabel("Official CPCB AQI")
    ax.set_xlabel("Date")
    ax.grid(axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(ncol=3, loc="upper right", frameon=True)
    save_fig(fig, "01_historical_aqi_trend.png")

    # 2. City-wise AQI comparison (mean + IQR bar)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    c_stats = df.groupby("City")["AQI"].agg(["mean", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
    c_stats.columns = ["mean", "median", "q25", "q75"]
    c_stats = c_stats.sort_values("mean", ascending=True)
    colors = [
        RED if v > 200 else (YELLOW if v > 100 else BLUE)
        for v in c_stats["mean"].values
    ]
    y_pos = np.arange(len(c_stats))
    ax.barh(y_pos, c_stats["mean"].values, color=colors, edgecolor=INK, linewidth=0.8, height=0.68)
    ax.errorbar(
        c_stats["median"].values,
        y_pos,
        xerr=[c_stats["median"] - c_stats["q25"], c_stats["q75"] - c_stats["median"]],
        fmt="o",
        color=INK,
        markersize=4,
        linewidth=1.3,
        capsize=3,
        label="Median & IQR (25th–75th)",
    )
    for idx, val in enumerate(c_stats["mean"].values):
        ax.text(val + 3, idx, f"{val:.1f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(c_stats.index)
    ax.set_xlabel("AQI (Official CPCB Scale)")
    ax.set_title("City-Wise Average AQI with Median & Interquartile Range", loc="left", pad=12)
    ax.set_xlim(0, max(c_stats["q75"].max() + 35, 320))
    ax.grid(axis="x", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right")
    save_fig(fig, "02_city_aqi_comparison.png")

    # 3. Pollutant correlation heatmap
    avail_corr_cols = [c for c in POLLUTANTS + ["Temp", "Humidity", "WindSpeed", "AQI"] if c in df.columns]
    corr = df[avail_corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(avail_corr_cols)))
    ax.set_yticks(np.arange(len(avail_corr_cols)))
    ax.set_xticklabels(avail_corr_cols, rotation=35, ha="right")
    ax.set_yticklabels(avail_corr_cols)
    for i in range(len(avail_corr_cols)):
        for j in range(len(avail_corr_cols)):
            v = corr.values[i, j]
            txt_color = "#FFFFFF" if abs(v) > 0.55 else INK
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Pearson Correlation (r)")
    ax.set_title("Pollutant, Weather & AQI Correlation Matrix", loc="left", pad=12)
    save_fig(fig, "03_pollutant_correlation_heatmap.png")

    # 4. PM2.5 distribution
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    pm25 = df["PM2.5"].dropna()
    pm25_clip = pm25[pm25 <= pm25.quantile(0.995)]
    ax.hist(pm25_clip, bins=55, color=RED, edgecolor=INK, linewidth=0.5, alpha=0.88)
    ax.axvline(60, color=INK, linestyle="--", linewidth=1.4, label="CPCB 24h NAAQS (60 µg/m³)")
    ax.axvline(pm25.median(), color=BLUE, linestyle="-", linewidth=1.8, label=f"Median ({pm25.median():.1f} µg/m³)")
    ax.set_title("Distribution of Daily Observed PM2.5 Concentrations", loc="left", pad=12)
    ax.set_xlabel("PM2.5 (µg/m³)")
    ax.set_ylabel("City-Day Observations")
    ax.grid(axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    save_fig(fig, "04_pm25_distribution.png")

    # 5. PM10 distribution
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    pm10 = df["PM10"].dropna()
    pm10_clip = pm10[pm10 <= pm10.quantile(0.995)]
    ax.hist(pm10_clip, bins=55, color=BLUE, edgecolor=INK, linewidth=0.5, alpha=0.88)
    ax.axvline(100, color=INK, linestyle="--", linewidth=1.4, label="CPCB 24h NAAQS (100 µg/m³)")
    ax.axvline(pm10.median(), color=YELLOW, linestyle="-", linewidth=2.0, label=f"Median ({pm10.median():.1f} µg/m³)")
    ax.set_title("Distribution of Daily Observed PM10 Concentrations", loc="left", pad=12)
    ax.set_xlabel("PM10 (µg/m³)")
    ax.set_ylabel("City-Day Observations")
    ax.grid(axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    save_fig(fig, "05_pm10_distribution.png")

    # 6. AQI category distribution
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    cat_counts = df["AQI_Category"].value_counts().reindex(CAT_ORDER, fill_value=0)
    bar_colors = [CAT_COLORS[c] for c in CAT_ORDER]
    bars = ax.bar(CAT_ORDER, cat_counts.values, color=bar_colors, edgecolor=INK, linewidth=0.9, width=0.66)
    total = max(1, int(cat_counts.sum()))
    for bar, val in zip(bars, cat_counts.values):
        pct = 100.0 * val / total
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + total * 0.012,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_title("Official Indian AQI Category Distribution", loc="left", pad=12)
    ax.set_ylabel("City-Day Observations")
    ax.set_ylim(0, cat_counts.max() * 1.18)
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "06_aqi_category_distribution.png")

    # 7. Monthly AQI trends
    fig, ax = plt.subplots(figsize=(10, 4.6))
    m_stats = df.groupby("Month")["AQI"].agg(["mean", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
    m_stats.columns = ["mean", "median", "q25", "q75"]
    x = np.arange(1, 13)
    ax.fill_between(x, m_stats["q25"].values, m_stats["q75"].values, color=GREY, label="IQR (25th–75th percentile)")
    ax.plot(x, m_stats["mean"].values, marker="s", markersize=6, color=RED, linewidth=2.2, label="Monthly Mean AQI")
    ax.plot(x, m_stats["median"].values, marker="o", markersize=5, color=BLUE, linewidth=1.8, linestyle="--", label="Monthly Median AQI")
    ax.set_xticks(x)
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_ylabel("AQI")
    ax.set_title("Monthly AQI Cycle Across Supported Indian Cities", loc="left", pad=12)
    ax.grid(axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    save_fig(fig, "07_monthly_aqi_trends.png")

    # 8. Seasonal AQI trends (grouped by season across top cities)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    s_mean = df.groupby("Season")["AQI"].mean().reindex(SEASON_ORDER)
    s_med = df.groupby("Season")["AQI"].median().reindex(SEASON_ORDER)
    x = np.arange(len(SEASON_ORDER))
    w = 0.36
    b1 = ax.bar(x - w / 2, s_mean.values, width=w, color=RED, edgecolor=INK, linewidth=0.8, label="Mean AQI")
    b2 = ax.bar(x + w / 2, s_med.values, width=w, color=BLUE, edgecolor=INK, linewidth=0.8, label="Median AQI")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Winter\n(Dec–Feb)", "Summer\n(Mar–May)", "Monsoon\n(Jun–Sep)", "Post-Monsoon\n(Oct–Nov)"])
    ax.set_ylabel("AQI")
    ax.set_title("Seasonal Air Quality Index Comparison (IMD Seasons)", loc="left", pad=12)
    ax.set_ylim(0, max(s_mean.max(), s_med.max()) * 1.2)
    ax.grid(axis="y", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    save_fig(fig, "08_seasonal_aqi_trends.png")

    # 9. Missing values visualization (BEFORE cleaning/imputation)
    check_cols = [c for c in POLLUTANTS + ["Temp", "Humidity", "WindSpeed", "AQI"] if c in raw_df.columns]
    miss_pct = (raw_df[check_cols].isna().mean() * 100.0).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bar_cols = [RED if v > 20 else (YELLOW if v > 5 else BLUE) for v in miss_pct.values]
    y = np.arange(len(miss_pct))
    ax.barh(y, miss_pct.values, color=bar_cols, edgecolor=INK, linewidth=0.8, height=0.65)
    for i, v in enumerate(miss_pct.values):
        ax.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(miss_pct.index)
    ax.set_xlabel("Missing Values (%) — Raw Merged City-Days")
    ax.set_xlim(0, max(miss_pct.max() + 10, 25))
    ax.set_title("Missing-Value Analysis Before Preprocessing & Imputation", loc="left", pad=12)
    ax.grid(axis="x", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "09_missing_values.png")

    # 10. Pollutant relationships with AQI (2x3 scatter grid with binned mean trend)
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2))
    fig.suptitle("Pollutant Relationships with Official CPCB AQI", x=0.04, ha="left", fontsize=14, fontweight="bold")
    sample = df.sample(n=min(4000, len(df)), random_state=42)
    scatter_pollutants = [
        ("PM2.5", "µg/m³", RED),
        ("PM10", "µg/m³", BLUE),
        ("NO2", "µg/m³", "#2E7D32"),
        ("SO2", "µg/m³", "#EF6C00"),
        ("CO", "mg/m³", INK),
        ("O3", "µg/m³", "#6A1B9A"),
    ]
    for ax, (pol, unit, col) in zip(axes.flat, scatter_pollutants):
        sub = sample[[pol, "AQI"]].dropna()
        hi = sub[pol].quantile(0.99)
        sub = sub[sub[pol] <= hi]
        ax.scatter(sub[pol], sub["AQI"], s=9, alpha=0.28, color=col, edgecolors="none")
        # Binned trend line
        try:
            bins = pd.qcut(sub[pol], q=12, duplicates="drop")
            trend = sub.groupby(bins, observed=False)[[pol, "AQI"]].median()
            ax.plot(trend[pol], trend["AQI"], color=INK, linewidth=2.0)
        except Exception:
            pass
        r_val = df[[pol, "AQI"]].corr().iloc[0, 1]
        ax.set_title(f"{pol} vs AQI (r = {r_val:.2f})", loc="left", fontsize=11)
        ax.set_xlabel(f"{pol} ({unit})")
        ax.set_ylabel("AQI")
        ax.grid(alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "10_pollutant_aqi_relationships.png")

    # Export compact interactive JSON for the web dashboard
    print("\nBuilding compact dashboard summary JSON...")
    cities = sorted(df["City"].unique().tolist())

    city_monthly = {}
    city_pollutant_avg = {}
    city_cat_dist = {}
    city_seasonal = {}
    city_recent_daily = {}

    for city in cities:
        cdf = df[df["City"] == city].sort_values("Date")
        # Monthly time-series (YYYY-MM) for clean interactive long-horizon charts
        m_grp = cdf.set_index("Date").resample("ME")["AQI"].mean().dropna()
        city_monthly[city] = [
            {"date": d.strftime("%Y-%m"), "aqi": round(float(v), 1)}
            for d, v in m_grp.items()
        ]
        # Recent 180 daily observations for granular chart
        rec = cdf.tail(180)
        city_recent_daily[city] = [
            {
                "date": r.Date.strftime("%Y-%m-%d"),
                "aqi": round(float(r.AQI), 1),
                "pm25": round(float(r._asdict().get("PM2.5", np.nan)), 1) if pd.notna(getattr(r, "_3", np.nan)) else None,
            }
            for r in rec[["Date", "AQI"]].itertuples(index=False)
        ]
        # Proper pollutant daily recent array
        rec_rows = []
        for _, row in rec.iterrows():
            rec_rows.append({
                "date": row["Date"].strftime("%Y-%m-%d"),
                "aqi": round(float(row["AQI"]), 1),
                "PM2.5": None if pd.isna(row["PM2.5"]) else round(float(row["PM2.5"]), 1),
                "PM10": None if pd.isna(row["PM10"]) else round(float(row["PM10"]), 1),
                "NO2": None if pd.isna(row["NO2"]) else round(float(row["NO2"]), 1),
                "SO2": None if pd.isna(row["SO2"]) else round(float(row["SO2"]), 1),
                "CO": None if pd.isna(row["CO"]) else round(float(row["CO"]), 2),
                "O3": None if pd.isna(row["O3"]) else round(float(row["O3"]), 1),
                "NH3": None if pd.isna(row["NH3"]) else round(float(row["NH3"]), 1),
            })
        city_recent_daily[city] = rec_rows

        # Average pollutants
        city_pollutant_avg[city] = {
            p: (None if pd.isna(cdf[p].mean()) else round(float(cdf[p].mean()), 2))
            for p in POLLUTANTS
        }
        # Category distribution
        vc = cdf["AQI_Category"].value_counts()
        total_c = max(1, len(cdf))
        city_cat_dist[city] = {
            cat: {"count": int(vc.get(cat, 0)), "pct": round(100.0 * int(vc.get(cat, 0)) / total_c, 1)}
            for cat in CAT_ORDER
        }
        # Seasonal avg
        sv = cdf.groupby("Season")["AQI"].mean()
        city_seasonal[city] = {
            s: (None if s not in sv else round(float(sv[s]), 1))
            for s in SEASON_ORDER
        }

    # All-city seasonal/monthly averages
    national_monthly_cycle = [
        {
            "month": MONTH_LABELS[m - 1],
            "mean": round(float(df[df["Month"] == m]["AQI"].mean()), 1),
            "median": round(float(df[df["Month"] == m]["AQI"].median()), 1),
        }
        for m in range(1, 13)
    ]

    city_overview = []
    for city in cities:
        cdf = df[df["City"] == city]
        city_overview.append({
            "city": city,
            "rows": int(len(cdf)),
            "start_date": cdf["Date"].min().strftime("%Y-%m-%d"),
            "end_date": cdf["Date"].max().strftime("%Y-%m-%d"),
            "mean_aqi": round(float(cdf["AQI"].mean()), 1),
            "median_aqi": round(float(cdf["AQI"].median()), 1),
            "p90_aqi": round(float(cdf["AQI"].quantile(0.90)), 1),
            "max_aqi": round(float(cdf["AQI"].max()), 1),
            "latest_aqi": round(float(cdf.sort_values("Date").iloc[-1]["AQI"]), 1),
            "latest_date": cdf["Date"].max().strftime("%Y-%m-%d"),
            "max_stations": int(cdf["Station_Count"].max()),
            "severe_plus_vp_pct": round(
                100.0 * float(cdf["AQI_Category"].isin(["Very Poor", "Severe"]).mean()), 1
            ),
            "good_plus_sat_pct": round(
                100.0 * float(cdf["AQI_Category"].isin(["Good", "Satisfactory"]).mean()), 1
            ),
        })
    city_overview.sort(key=lambda r: r["mean_aqi"], reverse=True)

    # Pollutant correlation matrix JSON
    corr_cols = [c for c in POLLUTANTS + ["AQI"] if c in df.columns]
    corr_mat = df[corr_cols].corr().round(3)

    summary = {
        "cities": cities,
        "city_overview": city_overview,
        "city_monthly": city_monthly,
        "city_recent_daily": city_recent_daily,
        "city_pollutant_avg": city_pollutant_avg,
        "city_category_distribution": city_cat_dist,
        "city_seasonal": city_seasonal,
        "national_monthly_cycle": national_monthly_cycle,
        "national_category_distribution": {
            cat: {
                "count": int((df["AQI_Category"] == cat).sum()),
                "pct": round(100.0 * float((df["AQI_Category"] == cat).mean()), 1),
            }
            for cat in CAT_ORDER
        },
        "correlation_matrix": {
            "columns": corr_cols,
            "values": corr_mat.values.tolist(),
        },
        "eda_plots": [
            {"id": "01_historical_aqi_trend", "title": "Historical AQI Trend", "file": "/outputs/eda/01_historical_aqi_trend.png", "caption": "Daily mean AQI across all supported cities with 30-day rolling mean and metro comparisons."},
            {"id": "02_city_aqi_comparison", "title": "City-Wise AQI Comparison", "file": "/outputs/eda/02_city_aqi_comparison.png", "caption": "Mean AQI bars with median and interquartile range across supported Indian cities."},
            {"id": "03_pollutant_correlation_heatmap", "title": "Pollutant Correlation Heatmap", "file": "/outputs/eda/03_pollutant_correlation_heatmap.png", "caption": "Pearson correlations between criteria pollutants, meteorological features, and official AQI."},
            {"id": "04_pm25_distribution", "title": "PM2.5 Distribution", "file": "/outputs/eda/04_pm25_distribution.png", "caption": "Histogram of 24-hour PM2.5 readings against the 60 µg/m³ CPCB NAAQS benchmark."},
            {"id": "05_pm10_distribution", "title": "PM10 Distribution", "file": "/outputs/eda/05_pm10_distribution.png", "caption": "Histogram of 24-hour PM10 readings against the 100 µg/m³ CPCB NAAQS benchmark."},
            {"id": "06_aqi_category_distribution", "title": "AQI Category Distribution", "file": "/outputs/eda/06_aqi_category_distribution.png", "caption": "Count and share of observations falling into each official Indian CPCB AQI category."},
            {"id": "07_monthly_aqi_trends", "title": "Monthly AQI Trends", "file": "/outputs/eda/07_monthly_aqi_trends.png", "caption": "Annual pollution seasonality showing winter spikes and monsoon clean-up."},
            {"id": "08_seasonal_aqi_trends", "title": "Seasonal AQI Trends", "file": "/outputs/eda/08_seasonal_aqi_trends.png", "caption": "Mean and median AQI grouped by Indian Meteorological Department (IMD) seasons."},
            {"id": "09_missing_values", "title": "Missing-Value Analysis", "file": "/outputs/eda/09_missing_values.png", "caption": "Proportion of missing sensor records per feature before training-only median imputation."},
            {"id": "10_pollutant_aqi_relationships", "title": "Pollutant Relationships with AQI", "file": "/outputs/eda/10_pollutant_aqi_relationships.png", "caption": "Scatter distributions with median binned trends illustrating each pollutant's relationship with AQI."},
        ],
    }

    out_json = ROOT / "data" / "processed" / "dashboard_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f)
    print(f"Saved dashboard summary JSON: {out_json} ({out_json.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
