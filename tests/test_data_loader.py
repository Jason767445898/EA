"""数据加载模块的测试。"""

import os

import numpy as np

from src.data_loader import filter_dates, get_rows_between, load_csv

# CSV文件的绝对路径，相对于测试目录
CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "XAUUSD_H1_data_from_kaggle_2004_2026.csv"
)


def test_load_csv_returns_correct_rows():
    """完整CSV应恰好产生125206行数据（不含表头）。"""
    data = load_csv(CSV_PATH)
    assert len(data["date"]) == 125206
    assert len(data["open"]) == 125206
    assert len(data["high"]) == 125206
    assert len(data["low"]) == 125206
    assert len(data["close"]) == 125206


def test_load_csv_columns_present():
    """返回的字典必须只包含5个预期的键。"""
    data = load_csv(CSV_PATH)
    assert set(data.keys()) == {"date", "open", "high", "low", "close"}


def test_price_range_sanity():
    """数据集中黄金价格必须在合理范围内。

    最低价 >= 380（约2004年水平）
    最高价 <= 6000（为2026年峰值留有余地）
    """
    data = load_csv(CSV_PATH)
    assert data["low"].min() >= 380.0
    assert data["high"].max() <= 6000.0


def test_date_format():
    """日期列必须是numpy datetime64类型（任意精度）。"""
    data = load_csv(CSV_PATH)
    assert np.issubdtype(data["date"].dtype, np.datetime64)


def test_filter_dates_inclusive():
    """filter_dates在2010-01-01至2010-12-31范围内：所有返回的行
    必须在此闭区间内。"""
    data = load_csv(CSV_PATH)
    filtered = filter_dates(data, "2010-01-01", "2010-12-31")
    assert len(filtered["date"]) > 0, "Expected non-empty range"

    start = np.datetime64("2010-01-01")
    end = np.datetime64("2010-12-31T23:59:59")

    assert np.all(filtered["date"] >= start)
    assert np.all(filtered["date"] <= end)


def test_filter_dates_empty():
    """没有数据对应的日期范围应返回空数组。"""
    data = load_csv(CSV_PATH)
    filtered = filter_dates(data, "1990-01-01", "1990-12-31")
    assert len(filtered["date"]) == 0
    assert len(filtered["open"]) == 0
    assert len(filtered["high"]) == 0
    assert len(filtered["low"]) == 0
    assert len(filtered["close"]) == 0


def test_get_rows_between():
    """get_rows_between在索引100至200范围内应返回100行。"""
    data = load_csv(CSV_PATH)
    sliced = get_rows_between(data, 100, 200)
    assert len(sliced["date"]) == 100


def test_no_malformed_rows():
    """加载完整CSV不得崩溃（列数正确）。

    这隐式验证了每一行都有预期的6列
    （Date;Open;High;Low;Close;Volume），且解析器不会
    遇到格式错误的行。
    """
    data = load_csv(CSV_PATH)
    # 后置条件：数组必须等长且非空
    n = len(data["date"])
    assert n > 0
    for key in ("open", "high", "low", "close"):
        assert len(data[key]) == n
