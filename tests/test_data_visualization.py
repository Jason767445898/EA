"""原始数据可视化模块的测试。"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src.data_visualization import (
    compute_data_summary,
    filter_frame_dates,
    load_ohlcv_csv,
    plot_market_overview,
    write_summary_markdown,
)


def _write_sample_csv(path: str) -> None:
    rows = [
        "Date;Open;High;Low;Close;Volume",
        "2024.01.01 00:00;2000;2002;1998;2001;100",
        "2024.01.01 01:00;2001;2005;2000;2004;120",
        "2024.02.01 00:00;2004;2010;2003;2008;150",
        "2024.03.01 00:00;2008;2012;2005;2006;130",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows))


def test_load_ohlcv_csv_standardizes_columns(tmp_path):
    """CSV加载后应使用小写标准列名并解析日期。"""
    csv_path = os.path.join(tmp_path, "sample.csv")
    _write_sample_csv(csv_path)

    df = load_ohlcv_csv(csv_path)

    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert len(df) == 4
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_filter_frame_dates_inclusive_end_date(tmp_path):
    """结束日期按整天闭区间处理。"""
    csv_path = os.path.join(tmp_path, "sample.csv")
    _write_sample_csv(csv_path)
    df = load_ohlcv_csv(csv_path)

    filtered = filter_frame_dates(df, "2024-01-01", "2024-01-01")

    assert len(filtered) == 2
    assert filtered["date"].dt.date.nunique() == 1


def test_compute_data_summary_contains_expected_metrics(tmp_path):
    """摘要应包含关键行情统计。"""
    csv_path = os.path.join(tmp_path, "sample.csv")
    _write_sample_csv(csv_path)
    df = load_ohlcv_csv(csv_path)

    summary = compute_data_summary(df)

    assert summary["rows"] == 4
    assert summary["first_close"] == pytest.approx(2001.0)
    assert summary["last_close"] == pytest.approx(2006.0)
    assert summary["max_high"] == pytest.approx(2012.0)
    assert summary["min_low"] == pytest.approx(1998.0)


def test_plot_and_summary_files_are_written(tmp_path):
    """绘图和Markdown摘要应写入非空文件。"""
    csv_path = os.path.join(tmp_path, "sample.csv")
    png_path = os.path.join(tmp_path, "overview.png")
    summary_path = os.path.join(tmp_path, "summary.md")
    _write_sample_csv(csv_path)
    df = load_ohlcv_csv(csv_path)
    summary = compute_data_summary(df)

    plot_market_overview(df, png_path, close_window=2, range_window=2, max_points=10)
    write_summary_markdown(summary, summary_path)

    assert os.path.getsize(png_path) > 0
    assert os.path.getsize(summary_path) > 0
