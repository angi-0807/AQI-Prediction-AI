#!/usr/bin/env python3
"""
Download, inspect, clean, and prepare the authentic Indian CPCB historical
air quality dataset (2019-2026) for the Air Quality Index (AQI) Prediction System.

Data Source:
  Central Pollution Control Board (CPCB) Data & AQI Repositories,
  published as open historical archives via Vonter/india-cpcb-aqi (ODbL).
  NO prediction or forecast APIs are used anywhere in this pipeline.

Made by Angel Rose | Class 12 AI Project
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DAILY_AQ_URL = (
    "https://github.com/Vonter/india-cpcb-aqi/releases/download/dataset/"
    "cpcb-daily-air-quality.csv.zip"
)
DAILY_CITY_AQI_URL = (
    "https://github.com/Vonter/india-cpcb-aqi/releases/download/dataset/"
    "cpcb-daily-city-aqi.csv.zip"
)

START_DATE = "2019-01-01"
END_DATE = "2026-11-30"

# Canonical 12 Indian cities requested for this study
CITY_ALIASES = {
    "ahmedabad": "Ahmedabad",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bhopal": "Bhopal",
    "chennai": "Chennai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "jaipur": "Jaipur",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    "lucknow": "Lucknow",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "patna": "Patna",
    "pune": "Pune",
}

TARGET_CITIES = sorted(set(CITY_ALIASES.values()))

# Physically plausible ambient bounds (24h averages) to catch sensor glitches
# Sources: CPCB sensor QA/QC thresholds & Indian extreme winter peak observations
PHYSICAL_BOUNDS = {
    "PM2.5": (0.0, 1200.0),     # µg/m³
    "PM10": (0.0, 1800.0),      # µg/m³
    "NO2": (0.0, 500.0),        # µg/m³
    "SO2": (0.0, 500.0),        # µg/m³
    "CO": (0.0, 50.0),          # mg/m³
    "O3": (0.0, 500.0),         # µg/m³
    "NH3": (0.0, 500.0),        # µg/m³
    "Temp": (-5.0, 55.0),       # °C
    "Humidity": (0.0, 100.0),   # %
    "WindSpeed": (0.0, 40.0),   # m/s
    "AQI": (0.0, 500.0),        # Official CPCB AQI index scale (0-500)
}

POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]


def get_season(month: int) -> str:
    """Standard Indian meteorological seasons (IMD classification)."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def aqi_to_category(aqi: float) -> str:
    """Official Indian National Air Quality Index (CPCB) categories."""
    if pd.isna(aqi):
        return "Unknown"
    val = float(aqi)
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


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Using cached archive: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"Downloading {url} -> {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "AQI-Research-Project/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    print(f"Downloaded {dest.name}: {dest.stat().st_size / 1e6:.2f} MB")


def normalize_city(name: str) -> str | None:
    if not isinstance(name, str):
        return None
    key = " ".join(name.strip().lower().split())
    return CITY_ALIASES.get(key)


def find_col(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        for lc, orig in lower_map.items():
            if cand.lower() in lc:
                return orig
    return None


def main() -> None:
    aq_zip = RAW_DIR / "cpcb-daily-air-quality.csv.zip"
    aqi_zip = RAW_DIR / "cpcb-daily-city-aqi.csv.zip"

    download_file(DAILY_AQ_URL, aq_zip)
    download_file(DAILY_CITY_AQI_URL, aqi_zip)

    print("\n--- Loading CPCB Daily Station Air Quality Measurements ---")
    with zipfile.ZipFile(aq_zip) as zf:
        aq_members = [n for n in zf.namelist() if n.endswith(".csv")]
        print("Archive CSV members:", aq_members)
        with zf.open(aq_members[0]) as f:
            raw_aq = pd.read_csv(f, low_memory=False)

    print(f"Raw station file shape: {raw_aq.shape}")
    print("Raw station columns:", raw_aq.columns.tolist())

    print("\n--- Loading CPCB Daily City AQI Reports ---")
    with zipfile.ZipFile(aqi_zip) as zf:
        aqi_members = [n for n in zf.namelist() if n.endswith(".csv")]
        print("Archive CSV members:", aqi_members)
        with zf.open(aqi_members[0]) as f:
            raw_aqi = pd.read_csv(f, low_memory=False)

    print(f"Raw city AQI file shape: {raw_aqi.shape}")
    print("Raw city AQI columns:", raw_aqi.columns.tolist())

    # --- Map columns cleanly ---
    aq_city_col = find_col(raw_aq.columns.tolist(), ["City"])
    aq_station_col = find_col(raw_aq.columns.tolist(), ["Station Name", "Station", "Station ID"])
    aq_date_col = find_col(raw_aq.columns.tolist(), ["Timestamp", "Date", "From Date"])

    col_mapping = {
        "PM2.5": find_col(raw_aq.columns.tolist(), ["PM2.5 (µg/m³)", "PM2.5"]),
        "PM10": find_col(raw_aq.columns.tolist(), ["PM10 (µg/m³)", "PM10"]),
        "NO2": find_col(raw_aq.columns.tolist(), ["NO2 (µg/m³)", "NO2"]),
        "SO2": find_col(raw_aq.columns.tolist(), ["SO2 (µg/m³)", "SO2"]),
        "CO": find_col(raw_aq.columns.tolist(), ["CO (mg/m³)", "CO"]),
        "O3": find_col(raw_aq.columns.tolist(), ["Ozone (µg/m³)", "O3", "Ozone"]),
        "NH3": find_col(raw_aq.columns.tolist(), ["NH3 (µg/m³)", "NH3"]),
        "Temp": find_col(raw_aq.columns.tolist(), ["AT (°C)", "AT", "Temperature"]),
        "Humidity": find_col(raw_aq.columns.tolist(), ["RH (%)", "RH", "Humidity"]),
        "WindSpeed": find_col(raw_aq.columns.tolist(), ["WS (m/s)", "WS", "Wind Speed"]),
    }
    print("Mapped pollutant/weather columns:", col_mapping)

    if not aq_city_col or not aq_date_col:
        raise RuntimeError(f"Could not locate City/Date columns in {raw_aq.columns.tolist()}")

    # Filter station records to target cities and date range
    raw_aq["City_Norm"] = raw_aq[aq_city_col].map(normalize_city)
    raw_aq = raw_aq[raw_aq["City_Norm"].notna()].copy()
    raw_aq["Date"] = pd.to_datetime(raw_aq[aq_date_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize().astype("datetime64[ns]")
    raw_aq = raw_aq.dropna(subset=["Date"])
    raw_aq = raw_aq[(raw_aq["Date"] >= START_DATE) & (raw_aq["Date"] <= END_DATE)].copy()

    # Check numeric types and remove duplicates at station-date level
    station_rows_before_dedup = int(len(raw_aq))
    if aq_station_col:
        raw_aq = raw_aq.drop_duplicates(subset=["City_Norm", aq_station_col, "Date"], keep="first")
    else:
        raw_aq = raw_aq.drop_duplicates()
    station_duplicates_removed = station_rows_before_dedup - int(len(raw_aq))

    # Build clean station dataframe
    rename_dict = {v: k for k, v in col_mapping.items() if v is not None}
    station_df = raw_aq.rename(columns=rename_dict)
    numeric_cols = [c for c in col_mapping.keys() if c in station_df.columns]
    for c in numeric_cols:
        station_df[c] = pd.to_numeric(station_df[c], errors="coerce")

    # Apply physical range validation (replace impossible sensor glitches with NaN)
    outliers_flagged: dict[str, int] = {}
    for c in numeric_cols:
        lo, hi = PHYSICAL_BOUNDS[c]
        bad_mask = station_df[c].notna() & ((station_df[c] < lo) | (station_df[c] > hi))
        outliers_flagged[c] = int(bad_mask.sum())
        station_df.loc[bad_mask, c] = np.nan

    # Missingness report at raw station level (within target cities & dates)
    station_missing_before = {
        c: {"missing": int(station_df[c].isna().sum()), "total": int(len(station_df))}
        for c in numeric_cols
    }

    # Aggregate stations to city-day median (robust against single-station glitches!)
    agg_dict = {c: "median" for c in numeric_cols}
    if aq_station_col:
        agg_dict[aq_station_col] = "nunique"

    city_pollutants = station_df.groupby(["City_Norm", "Date"], as_index=False).agg(agg_dict)
    city_pollutants = city_pollutants.rename(
        columns={"City_Norm": "City", aq_station_col: "Station_Count"}
        if aq_station_col
        else {"City_Norm": "City"}
    )
    if "Station_Count" not in city_pollutants.columns:
        city_pollutants["Station_Count"] = 1

    # --- Process Official CPCB City AQI file ---
    aqi_city_col = find_col(raw_aqi.columns.tolist(), ["City"])
    aqi_date_col = find_col(raw_aqi.columns.tolist(), ["Date", "Timestamp"])
    aqi_val_col = find_col(raw_aqi.columns.tolist(), ["16:00:00", "Index Value", "AQI", "AQI Value"])
    aqi_prom_col = find_col(raw_aqi.columns.tolist(), ["Prominent Pollutant", "Prominent"])
    print(f"Mapped AQI columns: city={aqi_city_col}, date={aqi_date_col}, aqi={aqi_val_col}, prominent={aqi_prom_col}")

    raw_aqi["City_Norm"] = raw_aqi[aqi_city_col].map(normalize_city)
    raw_aqi = raw_aqi[raw_aqi["City_Norm"].notna()].copy()
    raw_aqi["Date"] = pd.to_datetime(raw_aqi[aqi_date_col], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize().astype("datetime64[ns]")
    raw_aqi = raw_aqi.dropna(subset=["Date"])
    raw_aqi = raw_aqi[(raw_aqi["Date"] >= START_DATE) & (raw_aqi["Date"] <= END_DATE)].copy()

    aqi_before_dedup = int(len(raw_aqi))
    raw_aqi = raw_aqi.drop_duplicates(subset=["City_Norm", "Date"], keep="last")
    aqi_duplicates_removed = aqi_before_dedup - int(len(raw_aqi))

    raw_aqi["AQI"] = pd.to_numeric(raw_aqi[aqi_val_col], errors="coerce")
    bad_aqi = raw_aqi["AQI"].notna() & ((raw_aqi["AQI"] < 0) | (raw_aqi["AQI"] > 500))
    outliers_flagged["AQI"] = int(bad_aqi.sum())
    raw_aqi.loc[bad_aqi, "AQI"] = np.nan

    keep_aqi_cols = ["City_Norm", "Date", "AQI"]
    if aqi_prom_col:
        raw_aqi["Prominent_Pollutant"] = raw_aqi[aqi_prom_col].astype("string").str.strip()
        keep_aqi_cols.append("Prominent_Pollutant")
    city_aqi = raw_aqi[keep_aqi_cols].rename(columns={"City_Norm": "City"})

    # Merge city-day pollutants with official CPCB daily city AQI
    merged = pd.merge(city_pollutants, city_aqi, on=["City", "Date"], how="inner")
    merged = merged.sort_values(["City", "Date"]).reset_index(drop=True)

    original_merged_rows = int(len(merged))
    merged.to_csv(RAW_DIR / "cpcb_target_cities_raw.csv", index=False)

    # Record missingness BEFORE dropping rows with missing target AQI or all pollutants
    missing_before_clean = {
        c: int(merged[c].isna().sum())
        for c in POLLUTANTS + ["Temp", "Humidity", "WindSpeed", "AQI"]
        if c in merged.columns
    }
    missing_pct_before_clean = {
        c: round(100.0 * v / max(1, original_merged_rows), 2)
        for c, v in missing_before_clean.items()
    }

    # Check if we also have a row-level duplicate after merge
    dups_merged = int(merged.duplicated(subset=["City", "Date"]).sum())
    merged = merged.drop_duplicates(subset=["City", "Date"], keep="first").copy()

    # Keep ONLY rows with a genuine observed official CPCB AQI target
    # AND at least 3 observed pollutant measurements (never fabricate target or whole rows!)
    cleaned = merged.dropna(subset=["AQI"]).copy()
    pollutant_obs_count = cleaned[[c for c in POLLUTANTS if c in cleaned.columns]].notna().sum(axis=1)
    cleaned = cleaned[pollutant_obs_count >= 3].copy()

    # Add calendar & seasonal features (zero leakage: derived purely from Date)
    cleaned["Year"] = cleaned["Date"].dt.year
    cleaned["Month"] = cleaned["Date"].dt.month
    cleaned["Day"] = cleaned["Date"].dt.day
    cleaned["DayOfWeek"] = cleaned["Date"].dt.dayofweek
    cleaned["DayOfYear"] = cleaned["Date"].dt.dayofyear
    cleaned["Season"] = cleaned["Month"].map(get_season)
    cleaned["AQI_Category"] = cleaned["AQI"].map(aqi_to_category)

    cleaned = cleaned.sort_values(["Date", "City"]).reset_index(drop=True)

    # Save cleaned dataset (with natural NaNs intact so imputers are fit ONLY on training split!)
    out_csv = PROCESSED_DIR / "india_aqi_cleaned.csv"
    cleaned.to_csv(out_csv, index=False)
    print(f"\nSaved cleaned dataset: {out_csv} ({len(cleaned):,} rows, {len(cleaned.columns)} columns)")

    # Build city coverage report
    city_summary = {}
    for city, grp in cleaned.groupby("City"):
        city_summary[city] = {
            "rows": int(len(grp)),
            "start_date": grp["Date"].min().strftime("%Y-%m-%d"),
            "end_date": grp["Date"].max().strftime("%Y-%m-%d"),
            "avg_aqi": round(float(grp["AQI"].mean()), 2),
            "median_aqi": round(float(grp["AQI"].median()), 2),
            "max_aqi": round(float(grp["AQI"].max()), 2),
            "min_aqi": round(float(grp["AQI"].min()), 2),
            "max_stations": int(grp["Station_Count"].max()),
            "missing_pollutants_pct": {
                p: round(100.0 * float(grp[p].isna().mean()), 2)
                for p in POLLUTANTS
                if p in grp.columns
            },
        }

    missing_cities = sorted(set(TARGET_CITIES) - set(cleaned["City"].unique()))

    # Pollutant availability stats
    pollutant_availability = {}
    for col in POLLUTANTS + ["Temp", "Humidity", "WindSpeed", "AQI"]:
        if col in cleaned.columns:
            avail = int(cleaned[col].notna().sum())
            miss = int(cleaned[col].isna().sum())
            pollutant_availability[col] = {
                "available_rows": avail,
                "missing_rows": miss,
                "availability_pct": round(100.0 * avail / max(1, len(cleaned)), 2),
                "mean": round(float(cleaned[col].mean()), 3) if avail else None,
                "std": round(float(cleaned[col].std()), 3) if avail else None,
                "min": round(float(cleaned[col].min()), 3) if avail else None,
                "median": round(float(cleaned[col].median()), 3) if avail else None,
                "max": round(float(cleaned[col].max()), 3) if avail else None,
            }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": {
            "name": "Central Pollution Control Board (CPCB) India — Daily Station & City AQI Archives",
            "mirror": "https://github.com/Vonter/india-cpcb-aqi (ODbL, sourced from airquality.cpcb.gov.in)",
            "license": "Open Database License (ODbL 1.0) / CPCB Public Repository",
            "note": "Contains genuine observed measurements only. No external prediction APIs or synthetic rows used.",
        },
        "target_date_range": {"start": START_DATE, "end": END_DATE},
        "actual_date_range": {
            "start": cleaned["Date"].min().strftime("%Y-%m-%d"),
            "end": cleaned["Date"].max().strftime("%Y-%m-%d"),
        },
        "raw_station_records_filtered": station_rows_before_dedup,
        "station_duplicates_removed": station_duplicates_removed,
        "aqi_duplicates_removed": aqi_duplicates_removed,
        "merged_duplicates_removed": dups_merged,
        "original_city_day_rows": original_merged_rows,
        "cleaned_row_count": int(len(cleaned)),
        "rows_dropped_missing_target_or_sparse_pollutants": original_merged_rows - int(len(cleaned)),
        "imputation_policy": (
            "Raw missing values are preserved in india_aqi_cleaned.csv. "
            "Median imputation is fit strictly on the chronological training split only "
            "during model training to prevent any validation/test data leakage."
        ),
        "available_cities": sorted(cleaned["City"].unique().tolist()),
        "missing_requested_cities": missing_cities,
        "num_cities": int(cleaned["City"].nunique()),
        "missing_before_cleaning": missing_before_clean,
        "missing_pct_before_cleaning": missing_pct_before_clean,
        "station_missing_before_aggregation": station_missing_before,
        "outliers_flagged_physical_bounds": outliers_flagged,
        "physical_bounds": {k: list(v) for k, v in PHYSICAL_BOUNDS.items()},
        "pollutant_availability": pollutant_availability,
        "city_summary": city_summary,
        "category_distribution": cleaned["AQI_Category"].value_counts().to_dict(),
        "columns": cleaned.columns.tolist(),
    }

    report_path = PROCESSED_DIR / "data_quality_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved data quality report: {report_path}")

    # Clean up large raw zip downloads so the repository stays compact for Render
    for zpath in (aq_zip, aqi_zip):
        if zpath.exists():
            size_mb = zpath.stat().st_size / 1e6
            zpath.unlink()
            print(f"Removed temporary large archive: {zpath.name} ({size_mb:.2f} MB freed)")

    # Print quick summary
    print("\n=== DATASET SUMMARY ===")
    print(f"Date range: {report['actual_date_range']['start']} to {report['actual_date_range']['end']}")
    print(f"Cities ({report['num_cities']}): {', '.join(report['available_cities'])}")
    if missing_cities:
        print(f"Missing cities: {', '.join(missing_cities)}")
    print(f"Cleaned rows: {report['cleaned_row_count']:,} (from {report['original_city_day_rows']:,} merged city-days)")
    print(f"Duplicates removed: station={station_duplicates_removed:,}, aqi={aqi_duplicates_removed:,}")
    print("AQI category counts:", report["category_distribution"])


if __name__ == "__main__":
    main()
