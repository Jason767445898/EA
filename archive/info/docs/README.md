# 文档目录

本目录集中存放策略说明、优化流程、审计报告和视频资料笔记。根目录 `README.md` 只保留项目总览、运行命令和目录结构。

## 目录结构

| 路径 | 说明 |
|------|------|
| `strategy/非对称双驱黄金EA.md` | 策略原始规格文档，需求解释以此为准 |
| `optimization/参数优化全流程命令.md` | 参数优化、OOS 验证和 Walk-Forward 命令手册 |
| `audit/AUDIT.md` | 项目审计报告 |
| `video/实盘7个月_非对称黄金交易策略_视频详解.md` | 视频资料笔记 |

## 相关资料

| 路径 | 说明 |
|------|------|
| `../media/video.mp4` | 原始视频文件 |
| `../media/transcripts/video_transcript.txt` | 视频转写文本 |
| `../media/transcripts/video_transcript.json` | 视频转写结构化结果 |
| `../archive/config/default_backup.yaml` | 历史配置备份 |

## 维护规则

- 策略需求变更先更新 `strategy/非对称双驱黄金EA.md`。
- 优化命令、实验输出约定和避坑说明放在 `optimization/参数优化全流程命令.md`。
- 大体积或生成型资料放在 `media/`、`output/`、`output_optimize/` 或 `archive/`，不要放回根目录。
- 新增文档时同步更新本文件和根目录 `README.md` 的项目结构。
