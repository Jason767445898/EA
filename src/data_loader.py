"""Data loader for XAUUSD H1 CSV backtesting data.

Reads the semicolon-delimited CSV file at data/XAUUSD_H1_data.csv
and returns structured numpy arrays suitable for backtesting.
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd


def load_csv(filepath: str) -> Dict[str, np.ndarray]:
    """Load the XAUUSD H1 CSV and return structured numpy arrays.

    Args:
        filepath: Absolute or relative path to the CSV file.

    Returns:
        A dictionary with keys:
            'date'  — numpy datetime64 array (UTC)
            'open'  — numpy float64 array
            'high'  — numpy float64 array
            'low'   — numpy float64 array
            'close' — numpy float64 array

        The 'Volume' column is excluded (not used by the strategy spec).
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    # Read with pandas for robust date parsing.
    # The CSV has its own header row — let pandas use it directly.
    df = pd.read_csv(
        filepath,
        sep=";",
        parse_dates=["Date"],
    )

    # Convert the parsed Date column to numpy datetime64[ms]
    date_arr = df["Date"].to_numpy(dtype="datetime64[ms]")

    # Convert OHLC columns to numpy float64 (skip Volume)
    open_arr = df["Open"].to_numpy(dtype=np.float64)
    high_arr = df["High"].to_numpy(dtype=np.float64)
    low_arr = df["Low"].to_numpy(dtype=np.float64)
    close_arr = df["Close"].to_numpy(dtype=np.float64)

    return {
        "date": date_arr,
        "open": open_arr,
        "high": high_arr,
        "low": low_arr,
        "close": close_arr,
    }


def filter_dates(
    data: Dict[str, np.ndarray],
    start: str,
    end: str,
) -> Dict[str, np.ndarray]:
    """Slice data to an inclusive date range.

    Args:
        data:         Dictionary returned by load_csv().
        start:        Start date string in "YYYY-MM-DD" format (inclusive).
        end:          End date string in "YYYY-MM-DD" format (inclusive).

    Returns:
        A dictionary with the same keys as `data`, sliced to rows where
        start <= date <= end.  Arrays may be empty if no rows fall in range.
    """
    start_dt = np.datetime64(start)
    # End is inclusive, so add one day (used with < comparison below)
    end_dt = np.datetime64(end) + np.timedelta64(1, "D")

    dates = data["date"]
    mask = (dates >= start_dt) & (dates < end_dt)

    return {key: arr[mask] for key, arr in data.items()}


def get_rows_between(
    data: Dict[str, np.ndarray],
    start_idx: int,
    end_idx: int,
) -> Dict[str, np.ndarray]:
    """Slice data by zero-based integer row indices.

    Args:
        data:      Dictionary returned by load_csv().
        start_idx: First row index to include (inclusive).
        end_idx:   Last row index to include (exclusive, Python slicing style).

    Returns:
        A dictionary with the same keys, sliced to data[start_idx:end_idx].
    """
    return {key: arr[start_idx:end_idx] for key, arr in data.items()}
