"""Tests for the data_loader module."""

import os

import numpy as np

from src.data_loader import filter_dates, get_rows_between, load_csv

# Absolute path to the CSV file, relative to the test directory
CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "XAUUSD_H1_data.csv"
)


def test_load_csv_returns_correct_rows():
    """Full CSV should yield exactly 125206 data rows (header excluded)."""
    data = load_csv(CSV_PATH)
    assert len(data["date"]) == 125206
    assert len(data["open"]) == 125206
    assert len(data["high"]) == 125206
    assert len(data["low"]) == 125206
    assert len(data["close"]) == 125206


def test_load_csv_columns_present():
    """Returned dict must contain only the 5 expected keys."""
    data = load_csv(CSV_PATH)
    assert set(data.keys()) == {"date", "open", "high", "low", "close"}


def test_price_range_sanity():
    """Gold prices in the dataset must fall within a plausible range.

    Low  >= 380  (~2004 levels)
    High <= 6000 (~room above 2026 peak)
    """
    data = load_csv(CSV_PATH)
    assert data["low"].min() >= 380.0
    assert data["high"].max() <= 6000.0


def test_date_format():
    """The 'date' column must be numpy datetime64 (with any resolution)."""
    data = load_csv(CSV_PATH)
    assert np.issubdtype(data["date"].dtype, np.datetime64)


def test_filter_dates_inclusive():
    """filter_dates with 2010-01-01..2010-12-31: every returned row
    must lie within the inclusive range."""
    data = load_csv(CSV_PATH)
    filtered = filter_dates(data, "2010-01-01", "2010-12-31")
    assert len(filtered["date"]) > 0, "Expected non-empty range"

    start = np.datetime64("2010-01-01")
    end = np.datetime64("2010-12-31T23:59:59")

    assert np.all(filtered["date"] >= start)
    assert np.all(filtered["date"] <= end)


def test_filter_dates_empty():
    """A date range that has no data should return empty arrays."""
    data = load_csv(CSV_PATH)
    filtered = filter_dates(data, "1990-01-01", "1990-12-31")
    assert len(filtered["date"]) == 0
    assert len(filtered["open"]) == 0
    assert len(filtered["high"]) == 0
    assert len(filtered["low"]) == 0
    assert len(filtered["close"]) == 0


def test_get_rows_between():
    """get_rows_between with indices 100..200 should return 100 rows."""
    data = load_csv(CSV_PATH)
    sliced = get_rows_between(data, 100, 200)
    assert len(sliced["date"]) == 100


def test_no_malformed_rows():
    """Loading the full CSV must not crash (column count is correct).

    This implicitly validates that every row has the expected 6 columns
    (Date;Open;High;Low;Close;Volume) and that the parser does not
    encounter malformed rows.
    """
    data = load_csv(CSV_PATH)
    # Post-condition: arrays must be equal-length and non-empty
    n = len(data["date"])
    assert n > 0
    for key in ("open", "high", "low", "close"):
        assert len(data[key]) == n
