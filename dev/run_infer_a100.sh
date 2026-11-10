#!/usr/bin/env bash
# run_infer_a100.sh — crash-resilient batch inference on the GPU box (107).
#
# ── USAGE ──────────────────────────────────────────────────────────────────
#   bash dev/run_infer_a100.sh                       # 500 samples, shipped adapter
#   MAX_SAMPLES=20 TAG=smoke bash dev/run_infer_a100.sh
#   GPUS=4,5 bash dev/run_infer_a100.sh              # force specific GPUs
#   ADAPTER=/path/to/other bash dev/run_infer_a100.sh
#
# ── TWO THINGS THAT ARE NOT OPTIONAL ──────────────────────────────────────
#   1. setsid. vLLM segfaults (Xid 43) when stdin/stdout stay attached to
#      the shell. Without it the run dies around sample 130 with no trace.
#   2. incremental JSONL flush (--batch_size 25, inside infer_a100_v8.py).
#      A crash then costs at most 25 samples instead of the whole run.
#
# Outputs land in  results/<TAG>/  — one directory per run, with the git
# stamp of the code that produced it written alongside.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO/dev/env.sh"

TAG="${TAG:-v8-500}"
MAX_SAMPLES="${MAX_SAMPLES:-500}"
BATCH_SIZE="${BATCH_SIZE:-25}"
OUT_DIR="${OUT_DIR:-$FSDRIVE_RESULTS/$TAG}"
OUT="$OUT_DIR/preds.jsonl"
METRICS="$OUT_DIR/metrics.json"

# ── GPU selection: pick free cards at run time ─────────────────────────────
# GPU indices were hard-coded in three scripts and every one of them was
# stale. 107 is shared with other users, so the list must be read live.
#
# THIS SCRIPT RUNS ON 107. It does not ssh anywhere: launching it from 183
# would start vLLM on 183's single 3090 using 107's card numbers.
if [ -z "${GPUS:-}" ]; then
  GPUS="$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
          | awk -F', ' '$2-$3 >= 30000 {print $1}' | head -4 | paste -sd, -)"
fi

# ── preflight: fail loudly with an actionable message ─────────────────────
fail=0
[ -n "$GPUS" ] || { echo "❌ no free GPUs found (need 4 with >=30 GB free)"; fail=1; }
if [ "$FSDRIVE_MACHINE" != "107" ] && [ -z "${GPUS:-}" ]; then
  echo "   hint: this script must run ON 107 (5×A100). From 183 use:"
  echo "         tools/remote_107.sh tmux infer 'TAG=$TAG bash dev/run_infer_a100.sh'"
fi
[ -d "$FSDRIVE_ADAPTER" ] || { echo "❌ adapter not found: $FSDRIVE_ADAPTER"; fail=1; }
[ -f "$FSDRIVE_VAL_ENRICHED" ] || { echo "❌ enriched val not found: $FSDRIVE_VAL_ENRICHED"; fail=1; }
[ "$fail" = "1" ] && { echo ""; echo "Free GPUs on this box:"; nvidia-smi --query-gpu=index,memory.used --format=csv; exit 1; }

mkdir -p "$OUT_DIR"
LOG="$FSDRIVE_LOGS/train_$(date +%Y%m%d_%H%M%S)_infer.log"
mkdir -p "$(dirname "$LOG")"

echo "=== FSDrive inference ==="
echo "  machine  : $FSDRIVE_MACHINE"
echo "  code rev : $FSDRIVE_CODE_STAMP"
echo "  gpus     : $GPUS"
echo "  adapter  : $FSDRIVE_ADAPTER"
echo "  val      : $FSDRIVE_VAL_ENRICHED"
echo "  samples  : $MAX_SAMPLES"
echo "  out      : $OUT"
echo "  log      : $LOG"
echo ""

# provenance: which code produced the numbers in this directory
cat > "$OUT_DIR/run_meta.json" <<EOF
{
  "tag": "$TAG",
  "machine": "$FSDRIVE_MACHINE",
  "code_stamp": "$FSDRIVE_CODE_STAMP",
  "gpus": "$GPUS",
  "adapter": "$FSDRIVE_ADAPTER",
  "val_data": "$FSDRIVE_VAL_ENRICHED",
  "max_samples": $MAX_SAMPLES,
  "batch_size": $BATCH_SIZE,
  "started_at": "$(date '+%Y-%m-%dT%H:%M:%S%z')",
  "argv": "$*"
}
EOF

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPUS"
export HF_HOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TOKENIZERS_PARALLELISM PYTHONUNBUFFERED

setsid "$FSDRIVE_PY" -u dev/infer_a100_v8.py \
    --max_samples "$MAX_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --adapter "$FSDRIVE_ADAPTER" \
    --val_data "$FSDRIVE_VAL_ENRICHED" \
    --out "$OUT" \
    --metrics_out "$METRICS" \
    > "$LOG" 2>&1 < /dev/null &

echo "  started (detached via setsid — safe to close this shell)"
echo "  tail -f $LOG"
echo "  then: tools/fetch_results_107.sh --tag $TAG"
