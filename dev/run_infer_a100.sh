#!/bin/bash
# run_infer_a100.sh — crash-resilient inference on 5×A100.
#
# Two properties that matter in practice:
#   1. `setsid` fully detaches the process from the SSH session, so a dropped
#      connection does not kill the run.
#   2. infer_a100_v8.py flushes the JSONL every 25 samples, so a crash costs at
#      most 25 samples and the run can be resumed by skipping the prefix.
#
# Adjust the GPU list to your allocation — GPU 6 on our host was held by another
# user's job, which made the engine fail to start.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PYTHON="${PYTHON:-/home/user/miniconda3/envs/vllm/bin/python3}"
GPUS="${GPUS:-3,4,5,7}"
MAX_SAMPLES="${MAX_SAMPLES:-500}"
BATCH_SIZE="${BATCH_SIZE:-25}"
OUT="${OUT:-$REPO/results/results_a100_v8.jsonl}"
METRICS="${METRICS:-$REPO/results/results_a100_v8.metrics.json}"
LOG="${LOG:-/tmp/infer_a100_$(date +%Y%m%d_%H%M%S).log}"

ADAPTER="${ADAPTER:-$REPO/LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata}"
VAL_DATA="${VAL_DATA:-$REPO/results/val_cot_motion_enriched.json}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPUS"

echo "=== FSDrive inference ==="
echo "  gpus      : $GPUS"
echo "  adapter   : $ADAPTER"
echo "  val data  : $VAL_DATA"
echo "  samples   : $MAX_SAMPLES"
echo "  log       : $LOG"
echo ""

setsid "$PYTHON" -u dev/infer_a100_v8.py \
    --max_samples "$MAX_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --adapter "$ADAPTER" \
    --val_data "$VAL_DATA" \
    --out "$OUT" \
    --metrics_out "$METRICS" \
    >> "$LOG" 2>&1 &

PID=$!
echo "started (pid $PID), detached via setsid — safe to close this shell"
echo "tail -f $LOG"
