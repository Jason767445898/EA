#!/bin/bash
# =============================================================================
# 批量 WFA — v3 和 v3_deep 全体 16 组候选
# =============================================================================
set -euo pipefail

BASE="output_wfa_v3_v3-deep"
LOG="${BASE}/run.log"
mkdir -p "$BASE"/{v3,v3deep}

exec > >(tee -a "$LOG") 2>&1

echo "============================================================"
echo "  批量 WFA 开始: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  v3 (8组) + v3_deep (8组) = 16 组"
echo "============================================================"

run_wfa() {
    local config="$1" output="$2" tag="$3"
    echo ""
    echo "[$(date '+%H:%M:%S')] ${tag} — WFA 开始"
    PYTHONPATH=. python src/optimize_cli.py \
        --config "$config" \
        --data data/XAUUSD_H1_data.csv \
        --algo optuna \
        --fitness oos_composite \
        --wf-mode auto \
        --start 2010-01-01 --end 2020-12-31 \
        --validate-start 2021-01-01 --validate-end 2023-12-31 \
        --trials 200 \
        --jobs 4 \
        --output "$output"
    echo "[$(date '+%H:%M:%S')] ${tag} — WFA 完成"
}

# =============================================================================
# Phase 1: v3 (8 组)
# =============================================================================
for n in 01 02 03 04 05 06 07 08; do
    config="output_exhaustive_v3/live_candidates/candidate_${n}.yaml"
    if [ -f "$config" ]; then
        run_wfa "$config" "${BASE}/v3/candidate_${n}" "v3_c${n}"
    fi
done

# =============================================================================
# Phase 2: v3_deep (8 组)
# =============================================================================
for n in 01 02 03 04 05 06 07 08; do
    config="output_exhaustive_v3_deep/live_candidates/candidate_${n}.yaml"
    if [ -f "$config" ]; then
        run_wfa "$config" "${BASE}/v3deep/candidate_${n}" "v3deep_c${n}"
    fi
done

# =============================================================================
# Phase 3: 汇总
# =============================================================================
SUMMARY="${BASE}/wfa_summary.txt"
echo "" > "$SUMMARY"
echo "=================================================================" >> "$SUMMARY"
echo "  WFA 对比汇总 — $(date '+%Y-%m-%d %H:%M:%S')" >> "$SUMMARY"
echo "=================================================================" >> "$SUMMARY"
echo "" >> "$SUMMARY"
echo "来源 | 候选 | WFE | OOS Sharpe(均值) | PSR | 95%CI | 趋势 | DSR | p值 | 稳定性" >> "$SUMMARY"
echo "-----|------|-----|-----------------|-----|----------|------|-----|-----|--------" >> "$SUMMARY"

for dir in "${BASE}"/v3/candidate_* "${BASE}"/v3deep/candidate_*; do
    tag=$(echo "$dir" | sed 's|.*/v3deep/||;s|.*/v3/||')
    src=$(echo "$dir" | grep -q "v3deep" && echo "v3deep" || echo "v3")
    report=$(ls -t "$dir"/validate_report_*.txt 2>/dev/null | head -1)
    if [ -f "$report" ]; then
        wfe=$(grep "WFE:" "$report" | head -1 | awk '{print $NF}')
        sharpe=$(grep "OOS Sharpe:" "$report" | head -1 | awk '{print $3}')
        psr=$(grep "PSR" "$report" | head -1 | awk '{print $2}' | cut -d: -f2)
        ci=$(grep "Bootstrap" "$report" | head -1 | grep -o '\[.*\]')
        trend=$(grep "Sharpe 趋势" "$report" | head -1 | awk '{print $NF}')
        dsr=$(grep "DSR:" "$report" | head -1 | awk '{print $2}')
        pval=$(grep "DSR:" "$report" | head -1 | grep -o 'p=[0-9.]*' | cut -d= -f2)
        stability=$(grep "参数稳定性:" "$report" | head -1 | awk '{print $NF}')
        echo "$src | $tag | $wfe | $sharpe | $psr | $ci | $trend | $dsr | $pval | $stability" >> "$SUMMARY"
    fi
done

echo "" >> "$SUMMARY"
echo "=================================================================" | tee -a "$SUMMARY"
echo "  结束时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$SUMMARY"
echo "  汇总表: ${SUMMARY}" | tee -a "$SUMMARY"
echo "=================================================================" | tee -a "$SUMMARY"

# 打印汇总
cat "$SUMMARY"
exit 0
