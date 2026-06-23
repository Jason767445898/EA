#!/bin/bash
# =============================================================================
# XAUUSD H1 穷举寻参 → OOS 验证 → 选最优 — 夜间无人值守脚本
# =============================================================================
set -euo pipefail

OUTPUT="./output_exhaustive_v3"
LOG="${OUTPUT}/run.log"
CPU_CORES=$(sysctl -n hw.ncpu 2>/dev/null || echo 8)
JOBS=$(( CPU_CORES >= 6 ? CPU_CORES - 2 : CPU_CORES ))  # 预留2核给系统

mkdir -p "$OUTPUT"
exec > >(tee -a "$LOG") 2>&1

echo "============================================================"
echo "  开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  CPU 核数: $CPU_CORES  |  使用: $JOBS 核  |  macOS"
echo "============================================================"

# ── 启用防休眠 ──────────────────────────────────────────────
caffeinate -dimsu $$ &
CAFFEINATE_PID=$!
trap 'kill $CAFFEINATE_PID 2>/dev/null; echo "[$(date)] 脚本结束"' EXIT

log_state() {
    local tag="$1"
    local mem_used
    mem_used=$(vm_stat 2>/dev/null | awk '/Pages active/ {a=$NF} /Pages wired/ {w=$NF} END {printf "%.0f", ((a+w)*4096)/1048576}' || echo "N/A")
    echo "[$(date '+%H:%M:%S')] ${tag} | 内存: ${mem_used}MB | 阶段: ${2:-运行中}"
}

# =============================================================================
# Phase 1: 穷举搜索
# =============================================================================
log_state "START" "穷举搜索 (8192 Sobol + 8×500 Optuna)"

PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data.csv \
  --config config/default.yaml \
  --algo exhaustive \
  --start 2010-01-01 --end 2023-12-31 \
  --sobol-samples 8192 \
  --tpe-seeds 8 \
  --trials 500 \
  --candidates 8 \
  --jobs "$JOBS" \
  --output "$OUTPUT"

log_state "PHASE1_DONE" "穷举搜索完成"

# =============================================================================
# Phase 2: OOS 验证（逐组串行，避免内存尖峰）
# =============================================================================
OOS_DIR="${OUTPUT}/oos_validation"
mkdir -p "$OOS_DIR"

BEST_SHARPE=-999
BEST_CANDIDATE=""
echo ""
echo "=============== OOS 验证 (2024-2025) ==============="

for num in 01 02 03 04 05 06 07 08; do
    yaml="${OUTPUT}/live_candidates/candidate_${num}.yaml"
    if [ ! -f "$yaml" ]; then
        echo "[跳过] candidate_${num}.yaml 不存在"
        continue
    fi

    log_state "OOS_${num}_START" "OOS candidate_${num}"

    PYTHONPATH=. python src/main.py \
      --config "$yaml" \
      --data data/XAUUSD_H1_data.csv \
      --start 2024-01-01 --end 2025-12-31 \
      --output "${OOS_DIR}/candidate_${num}/"

    # 提取 Sharpe（找到最新的时间戳目录下的 report.txt）
    report=$(ls -t "${OOS_DIR}/candidate_${num}/"*"/report.txt" 2>/dev/null | head -1)
    if [ -f "$report" ]; then
        sharpe=$(grep "夏普比率" "$report" | awk '{print $NF}' || echo "N/A")
        ret=$(grep "总收益率" "$report" | awk '{print $NF}' || echo "N/A")
        echo "  candidate_${num}: Sharpe=$sharpe  Return=$ret"

        # 比较选最优
        if [[ "$sharpe" != "N/A" ]] && (( $(echo "$sharpe > $BEST_SHARPE" | bc -l 2>/dev/null || echo 0) )); then
            BEST_SHARPE=$sharpe
            BEST_CANDIDATE="candidate_${num}"
        fi
    else
        echo "  candidate_${num}: report.txt 未找到"
    fi

    log_state "OOS_${num}_DONE" "OOS candidate_${num} 完成"
done

# =============================================================================
# Phase 3: 第一阶段结果
# =============================================================================
echo ""
echo "============================================================"
if [ -n "$BEST_CANDIDATE" ]; then
    echo "  🏆 第一阶段最优: ${BEST_CANDIDATE}  (OOS Sharpe = ${BEST_SHARPE})"
    echo "  配置文件: ${OUTPUT}/live_candidates/${BEST_CANDIDATE}.yaml"
else
    echo "  ⚠️  第一阶段无有效候选，跳过深度重搜"
    echo "============================================================"
    echo "  结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "  完整日志: ${LOG}"
    exit 1
fi

# =============================================================================
# Phase 4: 深度重搜（加倍采样密度，~5 小时）
# =============================================================================
DEEP_OUTPUT="./output_exhaustive_v3_deep"
log_state "DEEP_START" "深度重搜 (16384 Sobol + 16×1000 Optuna)"

PYTHONPATH=. python src/optimize_cli.py \
  --data data/XAUUSD_H1_data.csv \
  --config config/default.yaml \
  --algo exhaustive \
  --start 2010-01-01 --end 2023-12-31 \
  --sobol-samples 16384 \
  --tpe-seeds 16 \
  --trials 1000 \
  --candidates 8 \
  --jobs "$JOBS" \
  --output "$DEEP_OUTPUT"

log_state "DEEP_DONE" "深度重搜完成"

# ── 深度结果 OOS 验证 ──────────────────────────────────────
DEEP_OOS="${DEEP_OUTPUT}/oos_validation"
mkdir -p "$DEEP_OOS"

DEEP_BEST_SHARPE=-999
DEEP_BEST=""
echo ""
echo "=============== 深度 OOS 验证 (2024-2025) ==============="

for num in 01 02 03 04 05 06 07 08; do
    yaml="${DEEP_OUTPUT}/live_candidates/candidate_${num}.yaml"
    [ ! -f "$yaml" ] && continue

    log_state "DEEP_OOS_${num}" "深度 OOS candidate_${num}"
    PYTHONPATH=. python src/main.py \
      --config "$yaml" \
      --data data/XAUUSD_H1_data.csv \
      --start 2024-01-01 --end 2025-12-31 \
      --output "${DEEP_OOS}/candidate_${num}/"

    report=$(ls -t "${DEEP_OOS}/candidate_${num}/"*"/report.txt" 2>/dev/null | head -1)
    if [ -f "$report" ]; then
        sharpe=$(grep "夏普比率" "$report" | awk '{print $NF}' || echo "N/A")
        ret=$(grep "总收益率" "$report" | awk '{print $NF}' || echo "N/A")
        echo "  candidate_${num}: Sharpe=$sharpe  Return=$ret"
        if [[ "$sharpe" != "N/A" ]] && (( $(echo "$sharpe > $DEEP_BEST_SHARPE" | bc -l 2>/dev/null || echo 0) )); then
            DEEP_BEST_SHARPE=$sharpe
            DEEP_BEST="candidate_${num}"
        fi
    fi
done

# =============================================================================
# Phase 5: 最终对比输出
# =============================================================================
echo ""
echo "============================================================"
echo "  📊 最终对比"
echo "  第一阶段: ${BEST_CANDIDATE}  Sharpe = ${BEST_SHARPE}"
echo "  深度重搜: ${DEEP_BEST:-无}  Sharpe = ${DEEP_BEST_SHARPE}"

FINAL_CANDIDATE="$BEST_CANDIDATE"
FINAL_SHARPE="$BEST_SHARPE"
FINAL_OUTPUT="$OUTPUT"
if [ -n "$DEEP_BEST" ] && (( $(echo "$DEEP_BEST_SHARPE > $BEST_SHARPE" | bc -l 2>/dev/null || echo 0) )); then
    FINAL_CANDIDATE="$DEEP_BEST"
    FINAL_SHARPE="$DEEP_BEST_SHARPE"
    FINAL_OUTPUT="$DEEP_OUTPUT"
    echo "  ✅ 深度重搜更优！"
else
    echo "  ✅ 第一阶段即可，深度未超越"
fi

echo ""
echo "  🏆 实盘参数: ${FINAL_CANDIDATE}  (OOS Sharpe = ${FINAL_SHARPE})"
echo "  配置文件: ${FINAL_OUTPUT}/live_candidates/${FINAL_CANDIDATE}.yaml"
echo ""
echo "  实盘使用:"
echo "  PYTHONPATH=. python src/main.py \\"
echo "    --config ${FINAL_OUTPUT}/live_candidates/${FINAL_CANDIDATE}.yaml \\"
echo "    --data data/XAUUSD_H1_data.csv \\"
echo "    --start 2024-01-01 --end 2025-12-31 \\"
echo "    --output output_live/"
echo "============================================================"
echo "  结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  完整日志: ${LOG}"
echo "  第一阶段结果: ${OUTPUT}/  |  OOS: ${OOS_DIR}/"
echo "  深度重搜结果: ${DEEP_OUTPUT}/  |  OOS: ${DEEP_OOS}/"
echo "============================================================"

exit 0
