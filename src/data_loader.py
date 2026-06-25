"""XAUUSD H1 CSV回测数据加载器。

支持两种数据源（格式统一为分号分隔CSV）:
    - Kaggle: 2004–2026, ~125k bars（覆盖面更广）
    - MT5:   2010–2025, ~94k bars（券商原生数据）

读取 data/ 下的分号分隔CSV文件，
返回适合回测的结构化numpy数组。
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd


def load_csv(filepath: str) -> Dict[str, np.ndarray]:
    """加载XAUUSD H1 CSV并返回结构化numpy数组。

    参数:
        filepath: CSV文件的绝对或相对路径。

    返回:
        包含以下键的字典:
            'date'  — numpy datetime64数组 (UTC)
            'open'  — numpy float64数组
            'high'  — numpy float64数组
            'low'   — numpy float64数组
            'close' — numpy float64数组

        不包含'Volume'列（策略规范中未使用）。
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"CSV file not found: {filepath}")

    # 使用pandas进行稳健的日期解析。
    # CSV自带表头行 — 让pandas直接使用。
    df = pd.read_csv(
        filepath,
        sep=";",
        parse_dates=["Date"],
    )

    # 将解析后的Date列转换为numpy datetime64[ms]
    date_arr = df["Date"].to_numpy(dtype="datetime64[ms]")

    # 将OHLC列转换为numpy float64（跳过Volume）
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
    """将数据切片到指定的日期范围（含两端）。

    参数:
        data:         load_csv()返回的字典。
        start:        起始日期字符串，格式为"YYYY-MM-DD"（含）。
        end:          结束日期字符串，格式为"YYYY-MM-DD"（含）。

    返回:
        与`data`具有相同键的字典，切片到 start <= date <= end 的行。
        如果范围内没有数据行，数组可能为空。
    """
    start_dt = np.datetime64(start)
    # 结束日期含两端，所以加一天（配合下面 < 比较使用）
    end_dt = np.datetime64(end) + np.timedelta64(1, "D")

    dates = data["date"]
    mask = (dates >= start_dt) & (dates < end_dt)

    return {key: arr[mask] for key, arr in data.items()}


def get_rows_between(
    data: Dict[str, np.ndarray],
    start_idx: int,
    end_idx: int,
) -> Dict[str, np.ndarray]:
    """按基于零的整数行索引切片数据。

    参数:
        data:      load_csv()返回的字典。
        start_idx: 要包含的第一行索引（含）。
        end_idx:   要包含的最后一行索引（不含，Python切片风格）。

    返回:
        相同键的字典，切片为 data[start_idx:end_idx]。
    """
    return {key: arr[start_idx:end_idx] for key, arr in data.items()}
