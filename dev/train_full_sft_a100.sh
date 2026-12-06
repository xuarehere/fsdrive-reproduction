#!/usr/bin/env bash
# train_full_sft_a100.sh — launch SFT run on 107.
#
# USAGE
#   bash dev/train_full_sft_a100.sh              # 5 A100s, default recipe
#   GPUS=3,4,5,6,7 CONFIG=configs/sft_p4_visual_grounded.yaml bash dev/train_full_sft_a100.sh
#
# Run this on 107 (the GPU box). The LLaMA-Factory tree and data live there.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO/dev/env.sh"

FSDIR="$REPO/LLaMA-Factory"
CONFIG="${CONFIG:-$REPO/configs/sft_full_a100_fulldata.yaml}"

# If GPUS or CUDA_VISIBLE_DEVICES specified, respect them; default to 5 A100s (3,4,5,6,7)
GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-3,4,5,6,7}}"
export CUDA_VISIBLE_DEVICES="$GPUS"
NGPUS="${1:-$(echo "$GPUS" | tr ',' '\n' | grep -v '^$' | wc -l)}"

# ── preflight ──────────────────────────────────────────────────────────────
fail=0
[ -d "$FSDIR" ] || { echo "❌ LLaMA-Factory not found at $FSDIR"; fail=1; }
[ -f "$CONFIG" ] || { echo "❌ config not found: $CONFIG"; fail=1; }
[ -f "$FSDIR/data/train_cot_motion.json" ] || {
    echo "❌ training set missing: $FSDIR/data/train_cot_motion.json"
    echo "   build it first:  bash $REPO/dev/build_sft_5gpu.sh"
    fail=1; }
[ "$fail" = "1" ] && exit 1

echo "=== FSDrive SFT ==="
echo "  machine : $FSDRIVE_MACHINE"
echo "  code rev: $FSDRIVE_CODE_STAMP"
echo "  config  : $CONFIG"
echo "  gpus    : $CUDA_VISIBLE_DEVICES (count=$NGPUS)"
echo "  data    : $FSDIR/data/train_cot_motion.json"
echo "  HF_HOME : $HF_HOME"
echo ""

# ── dataset_info.json must know about our dataset ─────────────────────────
"$FSDRIVE_PY" - "$FSDIR/data/dataset_info.json" <<'PY'
import json, sys
p = sys.argv[1]
info = json.load(open(p))
entry = {'formatting': 'sharegpt', 'columns': {'messages': 'conversations', 'images': 'images'}}
info['train_cot_motion'] = {'file_name': 'train_cot_motion.json', **entry}
info['val_cot_motion']   = {'file_name': 'val_cot_motion_single.json', **entry}
json.dump(info, open(p, 'w'), indent=2)
print(f"[dataset_info] registered train_cot_motion / val_cot_motion -> {p}")
PY

# ── run ────────────────────────────────────────────────────────────────────
cd "$FSDIR"
LOG="${FSDRIVE_LOGS:-$REPO/logs}/train_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "$LOG")"
echo "  log     : $LOG"
echo ""

# setsid: the trainer must survive an SSH disconnect, immune to client shutdown.
setsid env \
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    PYTHONPATH="$FSDIR/src" \
    HF_HOME="$HF_HOME" \
    HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
    TRANSFORMERS_OFFLINE="$TRANSFORMERS_OFFLINE" \
    TOKENIZERS_PARALLELISM=false \
    DISABLE_VERSION_CHECK=1 \
    torchrun --standalone --nproc_per_node "$NGPUS" src/train.py "$CONFIG" \
    > "$LOG" 2>&1 < /dev/null &

PID=$!
echo "  pid     : $PID"
echo "  started (detached via setsid — safe to close client)."
echo "  tail -f $LOG"
