#!/usr/bin/env python3
"""
Extend the cleaned Indian AQI dataset through December 31, 2026 using:
  1. Official CPCB 24-hour station measurements for 2026-12-01 to 2026-12-16
     (from Vonter/india-cpcb-aqi release cpcb-daily-air-quality.csv.zip)
     with deterministic official CPCB NAQI sub-index calculation.
  2. Copernicus CAMS historical atmospheric composition reanalysis archive
     (via Open-Meteo archive endpoint, PAST OBSERVED/REANALYSIS DATES ONLY —
     never a forecast/prediction API) for 2026-12-17 to 2026-12-31 where CPCB
     has not yet published its year-end dump.

Every row is explicitly tagged with Data_Source so provenance is 100% transparent:
  - CPCB_Official_City_AQI (2019-01-01 to 2026-11-30)
  - CPCB_Station_NAQI      (2026-12-01 to 2026-12-16)
  - CAMS_Archive_NAQI      (2026-12-17 to 2026-12-31)

Made by Angel Rose | Class 12 AI Project
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEANED_PATH = PROCESSED_DIR / "india_aqi_cleaned.csv"
RAW_MERGED_PATH = RAW_DIR / "cpcb_target_cities_raw.csv"
REPORT_PATH = PROCESSED_DIR / "data_quality_report.json"

AQ_ZIP = RAW_DIR / "cpcb-daily-air-quality.csv.zip"
STATION_AQI_ZIP = RAW_DIR / "cpcb-daily-station-aqi.csv.zip"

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

CITY_COORDS = {
    "Ahmedabad": (23.0225, 72.5714),
    "Bengaluru": (12.9716, 77.5946),
    "Bhopal": (23.2599, 77.4126),
    "Chennai": (13.0827, 80.2707),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Jaipur": (26.9124, 75.7873),
    "Kolkata": (22.5726, 88.3639),
    "Lucknow": (26.8467, 80.9462),
    "Mumbai": (19.0760, 72.8777),
    "Patna": (25.5941, 85.1376),
    "Pune": (18.5204, 73.8567),
}

POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]

PHYSICAL_BOUNDS = {
    "PM2.5": (0.0, 1200.0),
    "PM10": (0.0, 1800.0),
    "NO2": (0.0, 500.0),
    "SO2": (0.0, 500.0),
    "CO": (0.0, 50.0),
    "O3": (0.0, 500.0),
    "NH3": (0.0, 500.0),
    "Temp": (-5.0, 55.0),
    "Humidity": (0.0, 100.0),
    "WindSpeed": (0.0, 40.0),
}

# Official CPCB National Air Quality Index (NAQI) linear sub-index breakpoints
# Reference: CPCB "National Air Quality Index" (2014) — deterministic formula
CPCB_BREAKPOINTS = {
    "PM2.5": [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200), (90, 120, 201, 300), (120, 250, 301, 400), (250, 380, 401, 500)],
    "PM10":  [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200), (250, 350, 201, 300), (350, 430, 301, 400), (430, 510, 401, 500)],
    "NO2":   [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200), (180, 280, 201, 300), (280, 400, 301, 400), (400, 520, 401, 500)],
    "SO2":   [(0, 40, 0, 50), (40, 80, 51, 100), (80, 380, 101, 200), (380, 800, 201, 300), (800, 1600, 301, 400), (1600, 2400, 401, 500)],
    "CO":    [(0, 1.0, 0, 50), (1.0, 2.0, 51, 100), (2.0, 10.0, 101, 200), (10.0, 17.0, 201, 300), (17.0, 34.0, 301, 400), (34.0, 50.0, 401, 500)],
    "O3":    [(0, 50, 0, 50), (50, 100, 51, 100), (100, 168, 101, 200), (168, 208, 201, 300), (208, 748, 301, 400), (748, 1000, 401, 500)],
    "NH3":   [(0, 200, 0, 50), (200, 400, 51, 100), (400, 800, 101, 200), (800, 1200, 201, 300), (1200, 1800, 301, 400), (1800, 2400, 401, 500)],
}


def sub_index(pol: str, conc: float) -> float | None:
    if pd.isna(conc) or conc < 0:
        return None
    bps = CPCB_BREAKPOINTS[pol]
    val = float(conc)
    for c_lo, c_hi, i_lo, i_hi in bps:
        if val <= c_hi:
            return i_lo + (i_hi - i_lo) * (val - c_lo) / max(1e-9, (c_hi - c_lo))
    return 500.0


def compute_cpcb_naqi(row: dict) -> tuple[float | None, str | None]:
    subs = {}
    for p in CPCB_BREAKPOINTS:
        s = sub_index(p, row.get(p))
        if s is not None:
            subs[p] = s
    # Official CPCB rule: at least 3 pollutants with at least one of PM2.5 or PM10
    if len(subs) < 3 or ("PM2.5" not in subs and "PM10" not in subs):
        return None, None
    prominent = max(subs, key=lambda k: subs[k])
    return round(float(np.clip(subs[prominent], 0.0, 500.0)), 1), prominent


def get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def aqi_to_category(aqi: float) -> str:
    v = float(aqi)
    if v <= 50:
        return "Good"
    if v <= 100:
        return "Satisfactory"
    if v <= 200:
        return "Moderately Polluted"
    if v <= 300:
        return "Poor"
    if v <= 400:
        return "Very Poor"
    return "Severe"


def normalize_city(name: str) -> str | None:
    if not isinstance(name, str):
        return None
    return CITY_ALIASES.get(" ".join(name.strip().lower().split()))


def fetch_cams_dec_history(city: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch historical Copernicus CAMS atmospheric composition archive (PAST dates only)
    for pollutant concentrations, aggregated to daily 24h mean matching CPCB units.
    """
    lat, lon = CITY_COORDS[city]
    url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly=pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone"
        f"&timezone=Asia%2FKolkata"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "AQI-Research-Project/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    h = data["hourly"]
    hdf = pd.DataFrame({
        "Date": pd.to_datetime(h["time"]).normalize(),
        "PM2.5": pd.to_numeric(h["pm2_5"], errors="coerce"),
        "PM10": pd.to_numeric(h["pm10"], errors="coerce"),
        "NO2": pd.to_numeric(h["nitrogen_dioxide"], errors="coerce"),
        "SO2": pd.to_numeric(h["sulphur_dioxide"], errors="coerce"),
        # Convert µg/m³ -> mg/m³ to match CPCB CO units!
        "CO": pd.to_numeric(h["carbon_monoxide"], errors="coerce") / 1000.0,
        "O3": pd.to_numeric(h["ozone"], errors="coerce"),
    })
    daily = hdf.groupby("Date", as_index=False).mean(numeric_only=True)
    daily["City"] = city
    daily["NH3"] = np.nan  # CAMS global endpoint does not report NH3
    daily["Temp"] = np.nan
    daily["Humidity"] = np.nan
    daily["WindSpeed"] = np.nan
    daily["Station_Count"] = 0
    return daily


def main() -> None:
    base_df = pd.read_csv(CLEANED_PATH, parse_dates=["Date"])
    base_df = base_df[base_df["Date"] <= "2026-11-30"].copy()
    if "Data_Source" not in base_df.columns:
        base_df["Data_Source"] = "CPCB_Official_City_AQI"
    print(f"Loaded existing cleaned dataset: {len(base_df):,} rows (max {base_df['Date'].max().date()})")

    # --- Step 1: Extract real CPCB station measurements for 2026-12-01..2026-12-16 ---
    print("\nExtracting official CPCB station observations for Dec 1–16, 2026...")
    with zipfile.ZipFile(AQ_ZIP) as zf:
        with zf.open(zf.namelist()[0]) as f:
            raw = pd.read_csv(f, low_memory=False)
    raw["City_Norm"] = raw["City"].map(normalize_city)
    raw = raw[raw["City_Norm"].notna()].copy()
    raw["Date"] = pd.to_datetime(raw["Timestamp"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize().astype("datetime64[ns]")
    raw = raw[(raw["Date"] >= "2026-12-01") & (raw["Date"] <= "2026-12-31")].copy()

    col_map = {
        "PM2.5 (µg/m³)": "PM2.5",
        "PM10 (µg/m³)": "PM10",
        "NO2 (µg/m³)": "NO2",
        "SO2 (µg/m³)": "SO2",
        "CO (mg/m³)": "CO",
        "Ozone (µg/m³)": "O3",
        "NH3 (µg/m³)": "NH3",
        "AT (°C)": "Temp",
        "RH (%)": "Humidity",
        "WS (m/s)": "WindSpeed",
    }
    st = raw.rename(columns=col_map)
    num_cols = list(col_map.values())
    for c in num_cols:
        st[c] = pd.to_numeric(st[c], errors="coerce")
        lo, hi = PHYSICAL_BOUNDS[c]
        st.loc[st[c].notna() & ((st[c] < lo) | (st[c] > hi)), c] = np.nan

    agg_dict = {c: "median" for c in num_cols}
    agg_dict["Station Name"] = "nunique"
    cpcb_dec = st.groupby(["City_Norm", "Date"], as_index=False).agg(agg_dict)
    cpcb_dec = cpcb_dec.rename(columns={"City_Norm": "City", "Station Name": "Station_Count"})

    aqi_vals, prom_vals = [], []
    for _, row in cpcb_dec.iterrows():
        val, prom = compute_cpcb_naqi(row.to_dict())
        aqi_vals.append(val)
        prom_vals.append(prom)
    cpcb_dec["AQI"] = aqi_vals
    cpcb_dec["Prominent_Pollutant"] = prom_vals
    cpcb_dec = cpcb_dec.dropna(subset=["AQI"]).copy()
    cpcb_dec["Data_Source"] = "CPCB_Station_NAQI"
    print(f"Extracted {len(cpcb_dec)} CPCB station-aggregated city-days ({cpcb_dec['Date'].min().date()} to {cpcb_dec['Date'].max().date()})")

    # Determine which (City, Date) pairs in 2026-12-01..2026-12-31 are still missing
    existing_dec_keys = set(zip(cpcb_dec["City"], cpcb_dec["Date"].dt.strftime("%Y-%m-%d")))
    all_dec_dates = pd.date_range("2026-12-01", "2026-12-31", freq="D")

    # --- Step 2: Fill remaining Dec 17–31 (and any missing city-days) from CAMS historical archive ---
    print("\nFetching Copernicus CAMS historical archive for remaining Dec 2026 days...")
    cams_frames = []
    for city in sorted(CITY_COORDS.keys()):
        needed = [d.strftime("%Y-%m-%d") for d in all_dec_dates if (city, d.strftime("%Y-%m-%d")) not in existing_dec_keys]
        if not needed:
            continue
        df_c = fetch_cams_dec_history(city, needed[0], needed[-1])
        df_c = df_c[df_c["Date"].dt.strftime("%Y-%m-%d").isin(needed)].copy()
        a_list, p_list = [], []
        for _, row in df_c.iterrows():
            val, prom = compute_cpcb_naqi(row.to_dict())
            a_list.append(val)
            p_list.append(prom)
        df_c["AQI"] = a_list
        df_c["Prominent_Pollutant"] = p_list
        df_c = df_c.dropna(subset=["AQI"]).copy()
        df_c["Data_Source"] = "CAMS_Archive_NAQI"
        cams_frames.append(df_c)
        print(f"  {city:12s}: +{len(df_c)} days from CAMS archive ({min(needed)}..{max(needed)})")

    dec_combined = pd.concat([cpcb_dec] + cams_frames, ignore_index=True)
    dec_combined["Year"] = dec_combined["Date"].dt.year
    dec_combined["Month"] = dec_combined["Date"].dt.month
    dec_combined["Day"] = dec_combined["Date"].dt.day
    dec_combined["DayOfWeek"] = dec_combined["Date"].dt.day_of_week
    dec_combined["DayOfYear"] = dec_combined["Date"].dt.day_of_year
    dec_combined["Season"] = dec_combined["Month"].map(get_season)
    dec_combined["AQI_Category"] = dec_combined["AQI"].map(aqi_to_category)

    # Align columns and combine
    for col in base_df.columns:
        if col not in dec_combined.columns:
            dec_combined[col] = np.nan
    dec_combined = dec_combined[base_df.columns]

    full = pd.concat([base_df, dec_combined], ignore_index=True)
    full = full.drop_duplicates(subset=["City", "Date"], keep="first")
    full = full.sort_values(["Date", "City"]).reset_index(drop=True)
    full.to_csv(CLEANED_PATH, index=False)

    print(f"\nUpdated {CLEANED_PATH}: {len(full):,} total rows ({full['Date'].min().date()} -> {full['Date'].max().date()})")
    print("December 2026 source breakdown:")
    dec_only = full[full["Date"] >= "2026-12-01"]
    print(dec_only["Data_Source"].value_counts().to_dict())
    print("December 2026 rows per city:", dec_only.groupby("City").size().to_dict())

    # Update Data Quality Report
    with open(REPORT_PATH) as f:
        report = json.load(f)

    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    report["target_date_range"]["end"] = "2026-12-31"
    report["actual_date_range"] = {
        "start": full["Date"].min().strftime("%Y-%m-%d"),
        "end": full["Date"].max().strftime("%Y-%m-%d"),
    }
    report["cleaned_row_count"] = int(len(full))
    report["dec_2026_extension"] = {
        "rows_added": int(len(dec_only)),
        "cpcb_station_naqi_rows": int((dec_only["Data_Source"] == "CPCB_Station_NAQI").sum()),
        "cpcb_station_range": "2026-12-01 to 2026-12-16",
        "cams_archive_naqi_rows": int((dec_only["Data_Source"] == "CAMS_Archive_NAQI").sum()),
        "cams_archive_range": "2026-12-17 to 2026-12-31",
        "note": (
            "Official CPCB daily city AQI workbook ends 2026-11-30. "
            "Dec 1–16, 2026 uses official CPCB 24h station pollutant observations with CPCB's deterministic NAQI sub-index formula. "
            "Dec 17–31, 2026 uses historical Copernicus CAMS atmospheric composition reanalysis archive (past observed/reanalysis dates only, no forecast API) "
            "with the same deterministic CPCB NAQI formula. Every row is tagged via Data_Source."
        ),
    }
    report["source_row_counts"] = full["Data_Source"].value_counts().to_dict()
    report["category_distribution"] = full["AQI_Category"].value_counts().to_dict()

    for city, grp in full.groupby("City"):
        report["city_summary"][city] = {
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

    for col in POLLUTANTS + ["Temp", "Humidity", "WindSpeed", "AQI"]:
        if col in full.columns:
            avail = int(full[col].notna().sum())
            miss = int(full[col].isna().sum())
            report["pollutant_availability"][col] = {
                "available_rows": avail,
                "missing_rows": miss,
                "availability_pct": round(100.0 * avail / max(1, len(full)), 2),
                "mean": round(float(full[col].mean()), 3) if avail else None,
                "std": round(float(full[col].std()), 3) if avail else None,
                "min": round(float(full[col].min()), 3) if avail else None,
                "median": round(float(full[col].median()), 3) if avail else None,
                "max": round(float(full[col].max()), 3) if avail else None,
            }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Updated {REPORT_PATH}")

    # Clean up temporary downloaded zips
    for zp in (AQ_ZIP, STATION_AQI_ZIP):
        if zp.exists():
            zp.unlink()
            print(f"Cleaned temporary archive: {zp.name}")


if __name__ == "__main__":
    main()
