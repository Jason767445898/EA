# WFA Anti-Overfit Search Archive - 2026-06-26

本目录归档本轮为寻找可通过 WFA / PSR / DSR / 参数稳定性过滤的 XAUUSD H1 参数所做的代码修改、配置、报告和实验输出。

## 归档范围

- `source_snapshot/src/`: 本轮涉及的源码快照，包括 WFA 搜索入口、优化 CLI、策略过滤器、参数空间、回测单仓约束修复。
- `source_snapshot/tests/`: 本轮新增或修改的测试快照。
- `source_snapshot/config/`: 本轮用于方向删除、MACD、ATR ratio、EMA distance 等实验的配置文件。
- `reports/`: 方法论文档、进展报告和当前 README 快照。
- `outputs/`: 本轮所有 `output_wfa*` 实验目录完整复制。
- `patches/tracked_changes.diff`: 已跟踪文件相对当前 git 基线的 diff。
- `metadata/git_status_short.txt`: 归档时的工作区状态。
- `metadata/archive_file_list.txt`: 归档文件清单。

## 关键代码修改

- 新增 `src/wfa_search.py`，实现 WFA 优先的固定参数候选评估流程，并输出候选与窗口级 CSV。
- `src/optimize_cli.py` 新增 `--algo wfa` 和 WFA/PSR/DSR/稳定性相关参数。
- 修复 `src/backtest.py` 中 pending long Buy Stop 可在已有 short 仓位时成交并覆盖仓位的问题。
- 新增策略结构过滤器：方向开关、MACD histogram 过滤、EMA 趋势过滤、ATR ratio 波动过滤、close-vs-EMA distance 过滤。
- 优化参数空间扩展到 25 维，覆盖 MACD、ATR ratio、EMA distance 等结构过滤参数。

## 测试状态

本轮修改后曾通过：

- `PYTHONPATH=. python -m pytest tests/test_config.py tests/test_strategy.py tests/test_optimizer.py tests/test_wfa_search.py -q`
  - 结果：`172 passed, 2 warnings`
- `PYTHONPATH=. python -m pytest tests/ -q -m "not slow"`
  - 结果：`284 passed, 7 deselected, 8 warnings`

最后一次 EMA distance WFA 搜索之后未再重新跑全量测试；该次搜索只新增实验输出，没有继续改源码。

## 实验结论

归档时仍没有找到四层全部通过的参数配置。

当前最强的 corrected-engine 候选来自：

- `outputs/output_wfa_position_fix_both_macd_filter_tuned_consistency_tier123_local`
- `WFE = 1.0470`
- `PSR = 0.9512`
- `DSR p-value = 0.9562`
- `param_stability = 1.0000`
- `OOS Sharpe mean = 0.5699`
- `worst window OOS Sharpe = -0.3160`
- `positive window ratio = 0.7143`
- 四层全通过：`0`

严格复检候选：

- `outputs/output_wfa_position_fix_both_macd_filter_tuned_strict_candidate01`
- `WFE = 1.0470`
- `PSR = 0.9512`
- `DSR p-value = 0.9562`
- `param_stability = 0.7706`
- 通过 WFE / PSR / 稳定性，但未通过 DSR 与窗口一致性约束。

最后一次 EMA distance 搜索：

- `outputs/output_wfa_position_fix_both_macd_ema_distance_tier123_local`
- 总候选：`260`
- 四层全通过：`0`
- 最佳候选：`WFE = 0.9873`, `PSR = 0.8767`, `DSR p-value = 0.9740`, `param_stability = 1.0000`
- `OOS Sharpe mean = 0.4395`
- `worst window OOS Sharpe = -0.5828`
- `positive window ratio = 0.5714`

结论：EMA distance 过滤没有改善本轮最强候选，反而降低 PSR 和窗口一致性；ATR ratio 也未解决失效窗口问题。按用户要求，本次归档后停止继续推进该目标。
