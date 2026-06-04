"""
Downloads hourly EIA electricity demand for the Lower 48 states, cleans the data,
and saves raw + processed CSVs.

Usage:
    python src/download_and_clean.py --api_key YOUR_KEY [--start 2015-01-01 --end 2024-12-31]

The EIA API key is free: https://www.eia.gov/opendata/register.php
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

# ── constants ──────────────────────────────────────────────────────────────────
EIA_ENDPOINT = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
RESPONDENT   = "US48"       # Lower 48 states aggregate
DATA_TYPE    = "D"          # D = demand
PAGE_SIZE    = 5000         # EIA max rows per request
RAW_PATH     = "data/raw/electricity_demand_raw.csv"
CLEAN_PATH   = "data/processed/electricity_demand_clean.csv"
OUTLIER_STD  = 3.0


def fetch_all_pages(api_key: str, start: str, end: str) -> pd.DataFrame:
    """Paginate through the EIA API and return a single concatenated DataFrame."""
    all_records = []
    offset = 0

    print(f"Fetching hourly demand for US48 from {start} to {end} ...")

    while True:
        params = {
            "api_key":               api_key,
            "frequency":             "hourly",
            "data[0]":               "value",
            "facets[respondent][]":  RESPONDENT,
            "facets[type][]":        DATA_TYPE,
            "start":                 start,
            "end":                   end,
            "sort[0][column]":       "period",
            "sort[0][direction]":    "asc",
            "offset":                offset,
            "length":                PAGE_SIZE,
        }

        resp = requests.get(EIA_ENDPOINT, params=params, timeout=60)

        if resp.status_code == 403:
            sys.exit("ERROR: API key rejected (403). Check your key at https://www.eia.gov/opendata/")
        if resp.status_code != 200:
            sys.exit(f"ERROR: HTTP {resp.status_code} — {resp.text[:300]}")

        payload = resp.json()
        records = payload.get("response", {}).get("data", [])

        if not records:
            break

        all_records.extend(records)
        fetched = len(all_records)
        total   = payload.get("response", {}).get("total", "?")
        total_str = f"{total:,}" if isinstance(total, int) else str(total)
        print(f"  Retrieved {fetched:,} / {total_str} rows ...", end="\r")

        if len(records) < PAGE_SIZE:
            break

        offset += PAGE_SIZE
        time.sleep(0.2)   # be polite to the API

    print(f"\nDownload complete: {len(all_records):,} rows total.")
    return pd.DataFrame(all_records)


def save_raw(df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(RAW_PATH), exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    print(f"Raw file saved -> {RAW_PATH}  ({os.path.getsize(RAW_PATH) / 1024:.1f} KB)")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    print("\n-- Cleaning ------------------------------------------------------")

    # 1. Keep only the columns we need and rename them
    df = df[["period", "value"]].copy()
    df.rename(columns={"period": "ds", "value": "y"}, inplace=True)

    # 2. Parse datetime
    df["ds"] = pd.to_datetime(df["ds"], utc=True, errors="coerce")
    bad_dates = df["ds"].isna().sum()
    if bad_dates:
        print(f"  Dropped {bad_dates} rows with unparseable dates.")
        df.dropna(subset=["ds"], inplace=True)

    # 3. Coerce demand to numeric
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    missing_before = df["y"].isna().sum()
    print(f"  Missing values found (before fill): {missing_before:,}")

    # 4. Sort chronologically before forward-filling
    df.sort_values("ds", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 5. Forward-fill missing demand values
    df["y"].ffill(inplace=True)
    missing_after = df["y"].isna().sum()
    if missing_after:
        # If leading NaNs remain, back-fill them
        df["y"].bfill(inplace=True)
        print(f"  Remaining NaNs after ffill (back-filled): {missing_after:,}")

    # 6. Remove duplicate timestamps (keep first)
    dupes = df.duplicated(subset=["ds"]).sum()
    if dupes:
        print(f"  Removed {dupes:,} duplicate rows.")
        df.drop_duplicates(subset=["ds"], keep="first", inplace=True)

    # 7. Outlier removal (|z-score| > OUTLIER_STD)
    mean_y = df["y"].mean()
    std_y  = df["y"].std()
    z      = (df["y"] - mean_y) / std_y
    outliers = (z.abs() > OUTLIER_STD).sum()
    if outliers:
        print(f"  Removed {outliers:,} outlier rows (|z| > {OUTLIER_STD}).")
        df = df[z.abs() <= OUTLIER_STD].copy()

    df.reset_index(drop=True, inplace=True)
    print("-- Cleaning done -------------------------------------------------")
    return df


def save_clean(df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Clean file saved -> {CLEAN_PATH}  ({os.path.getsize(CLEAN_PATH) / 1024:.1f} KB)")


def print_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    print("\n==============================================")
    print("  DATA SUMMARY")
    print("==============================================")
    print(f"  Raw rows         : {len(raw_df):,}")
    print(f"  Clean rows       : {len(clean_df):,}")
    print(f"  Rows removed     : {len(raw_df) - len(clean_df):,}")
    print(f"  Date range       : {clean_df['ds'].min()}  ->  {clean_df['ds'].max()}")
    print(f"  Missing (ds)     : {clean_df['ds'].isna().sum()}")
    print(f"  Missing (y)      : {clean_df['y'].isna().sum()}")
    print(f"  Demand min (MWh) : {clean_df['y'].min():,.0f}")
    print(f"  Demand max (MWh) : {clean_df['y'].max():,.0f}")
    print(f"  Demand mean (MWh): {clean_df['y'].mean():,.0f}")
    print("==============================================\n")


def main():
    parser = argparse.ArgumentParser(description="Download & clean EIA hourly demand data.")
    parser.add_argument("--api_key", default=os.environ.get("EIA_API_KEY", ""),
                        help="EIA API key (or set EIA_API_KEY env var)")
    parser.add_argument("--start",   default="2015-01-01T00",
                        help="Start datetime, e.g. 2015-01-01T00 (default: 2015-01-01T00)")
    parser.add_argument("--end",     default="2024-12-31T23",
                        help="End datetime,   e.g. 2024-12-31T23 (default: 2024-12-31T23)")
    args = parser.parse_args()

    if not args.api_key:
        sys.exit(
            "ERROR: No API key provided.\n"
            "  Get a free key at: https://www.eia.gov/opendata/register.php\n"
            "  Then run:  python src/download_and_clean.py --api_key YOUR_KEY\n"
            "  Or set:    export EIA_API_KEY=YOUR_KEY"
        )

    # ── Download ──────────────────────────────────────────────────────────────
    raw_df = fetch_all_pages(api_key=args.api_key, start=args.start, end=args.end)
    save_raw(raw_df)

    # ── Clean ─────────────────────────────────────────────────────────────────
    clean_df = clean(raw_df)
    save_clean(clean_df)

    # ── Summary ───────────────────────────────────────────────────────────────
    print_summary(raw_df, clean_df)


if __name__ == "__main__":
    main()
