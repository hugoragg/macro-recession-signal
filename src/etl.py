"""Download FRED series and build the monthly modelling dataset.

Run from the project root:
    python -m src.etl
"""

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_PATH = ROOT / "data" / "processed" / "dataset.csv"

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

SERIES = {
    "GS10": "10-year Treasury yield (%)",
    "TB3MS": "3-month Treasury bill rate (%)",
    "UNRATE": "Unemployment rate (%)",
    "SAHMREALTIME": "Sahm rule recession indicator (pp)",
    "USREC": "NBER recession indicator (1 = recession)",
}

HORIZON_MONTHS = 12
TARGET = f"rec_next_{HORIZON_MONTHS}m"


def download_series(series_id: str, timeout: int = 30) -> pd.Series:
    """Download one FRED series as a monthly pandas Series indexed by date."""
    response = requests.get(FRED_CSV_URL.format(series_id=series_id), timeout=timeout)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text), na_values=".")
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    return df.set_index(date_col)[series_id].astype(float).rename(series_id)


def download_all(save: bool = True) -> dict[str, pd.Series]:
    """Download every series. Falls back to the saved raw file if FRED is unreachable."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data = {}
    for series_id in SERIES:
        path = RAW_DIR / f"{series_id}.csv"
        try:
            series = download_series(series_id)
            if save:
                series.to_csv(path, index_label="date")
            print(f"Downloaded {series_id}: {series.index.min():%Y-%m} to {series.index.max():%Y-%m}")
        except requests.RequestException as exc:
            if not path.exists():
                raise
            print(f"Could not download {series_id} ({exc}); using saved copy")
            series = pd.read_csv(path, index_col="date", parse_dates=True)[series_id]
        data[series_id] = series
    return data


def build_dataset(data: dict[str, pd.Series]) -> pd.DataFrame:
    """Merge the series and add model features and the 12-month-ahead target."""
    df = pd.concat(data.values(), axis=1, sort=True)
    df.index.name = "date"

    # Fill isolated gaps inside a series (e.g. Oct 2025, not published during
    # the US government shutdown). Never extrapolates past the last value.
    df = df.interpolate(method="linear", limit=2, limit_area="inside")

    # Features
    df["spread"] = df["GS10"] - df["TB3MS"]
    # Lowest spread over the past year: the curve usually inverts 6-18 months
    # before a recession and often re-steepens just before it starts.
    df["spread_min_12m"] = df["spread"].rolling(12).min()
    df["unrate_chg_12m"] = df["UNRATE"] - df["UNRATE"].shift(12)

    # Target: 1 if a recession month occurs in any of the next 12 months.
    # Unknown (NaN) for the last 12 months, where the future is not observed yet.
    future = pd.concat(
        [df["USREC"].shift(-k) for k in range(1, HORIZON_MONTHS + 1)], axis=1
    )
    df[TARGET] = future.max(axis=1, skipna=False)

    # Keep the period where all features exist (SAHMREALTIME starts in Dec 1959)
    features = ["spread", "spread_min_12m", "UNRATE", "unrate_chg_12m", "SAHMREALTIME"]
    df = df.dropna(subset=features)
    return df


def run() -> pd.DataFrame:
    df = build_dataset(download_all())
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH)
    print(f"Saved {len(df)} monthly rows to {PROCESSED_PATH.relative_to(ROOT)}")
    return df


if __name__ == "__main__":
    run()
