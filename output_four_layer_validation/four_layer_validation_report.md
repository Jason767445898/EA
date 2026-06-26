# Four-Layer Validation Results

## 设置

- 数据源：`data/XAUUSD_H1_data_from_kaggle_2004_2026.csv`
- WFA 区间：`2010-01-01` 到 `2023-12-31`
- 最终 OOS 门控区间：`2024-01-01` 到 `2025-12-31`
- WFA 窗口：5 年训练，1 年测试，每 1 年滚动
- 每窗口参数采样：`window_trials=80`
- 参数层级：Tier 1 / 2 / 3

## 通过规则

- WFA：`WFE >= 0.6`
- PSR：`PSR > 0.95`
- DSR：`DSR p-value <= 0.05`
- 参数稳定性：`param_stability >= 0.6`

## 总结

16 个候选都没有通过四层全部过滤。

主要失败原因：

- 所有候选的 WFE 都远低于 `0.6`，实际约 `0.0758` 到 `0.0965`。
- 所有候选的 DSR p-value 都高于 `0.05`，没有通过 DSR 显著性。
- 所有候选都通过 PSR。
- 所有候选都通过参数稳定性。

最接近 DSR 通过的是 `output_exhaustive_v3_deep/candidate_08`，DSR p-value 为 `0.0550`，但仍未达到 `<= 0.05`。

## 结果表

| Set | Candidate | OOS Ret | OOS Sharpe | WFE | WFA | PSR | DSR p | Stability | All 4 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| output_exhaustive_v3 | candidate_01 | 85.75% | 2.94 | 0.0929 | false | 1.0000 | 0.1495 | 0.8017 | false |
| output_exhaustive_v3 | candidate_02 | 94.37% | 3.01 | 0.0825 | false | 1.0000 | 0.1781 | 0.7580 | false |
| output_exhaustive_v3 | candidate_03 | 82.13% | 2.59 | 0.0840 | false | 1.0000 | 0.2642 | 0.7184 | false |
| output_exhaustive_v3 | candidate_04 | 88.15% | 3.34 | 0.0890 | false | 0.9999 | 0.2972 | 0.6940 | false |
| output_exhaustive_v3 | candidate_05 | 70.16% | 2.64 | 0.0826 | false | 1.0000 | 0.1811 | 0.8130 | false |
| output_exhaustive_v3 | candidate_06 | 105.60% | 3.54 | 0.0809 | false | 1.0000 | 0.1552 | 0.7522 | false |
| output_exhaustive_v3 | candidate_07 | 83.07% | 2.36 | 0.0858 | false | 1.0000 | 0.2757 | 0.7112 | false |
| output_exhaustive_v3 | candidate_08 | 69.15% | 3.15 | 0.0965 | false | 1.0000 | 0.0904 | 0.7151 | false |
| output_exhaustive_v3_deep | candidate_01 | 109.01% | 3.93 | 0.0786 | false | 1.0000 | 0.2624 | 0.7885 | false |
| output_exhaustive_v3_deep | candidate_02 | 85.75% | 2.94 | 0.0929 | false | 1.0000 | 0.1495 | 0.8017 | false |
| output_exhaustive_v3_deep | candidate_03 | 149.41% | 3.94 | 0.0758 | false | 0.9997 | 0.3541 | 0.6900 | false |
| output_exhaustive_v3_deep | candidate_04 | 70.44% | 2.48 | 0.0925 | false | 1.0000 | 0.1391 | 0.7166 | false |
| output_exhaustive_v3_deep | candidate_05 | 94.37% | 3.01 | 0.0825 | false | 1.0000 | 0.1781 | 0.7580 | false |
| output_exhaustive_v3_deep | candidate_06 | 82.13% | 2.59 | 0.0840 | false | 1.0000 | 0.2642 | 0.7184 | false |
| output_exhaustive_v3_deep | candidate_07 | 88.15% | 3.34 | 0.0890 | false | 0.9999 | 0.2972 | 0.6940 | false |
| output_exhaustive_v3_deep | candidate_08 | 80.26% | 3.15 | 0.0918 | false | 1.0000 | 0.0550 | 0.8063 | false |

## 解释

这些候选在 2024-2025 OOS 上表现很好，但在 2010-2023 的滚动 WFA 上，OOS 收益相对于 IS 收益的保持比例很低。因此，从严格反过拟合角度看，它们不能被认定为通过真实 WFA/PSR/DSR/参数稳定性四层过滤。

