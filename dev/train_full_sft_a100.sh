#!/usr/bin/env bash
# train_full_sft_a100.sh — launch the SFT run that produced the shipped adapter.
#
# ── WHAT CHANGED AND WHY ────────────────────────────────────────────────────
# This script used to launch configs/sft_full_a100.yaml — full-SFT + FSDP,
# 12 epochs, max_samples 6000 — which is NOT the recipe that produced
# models/adapter_fulldata/. The shipped adapter came from
# configs/sft_full_a100_fulldata.yaml (LoRA r=64, 3 epochs, 19,840 samples,
# 1,488 steps, final loss 0.5419, 4h38m14s on 5×A100).
#
# Following the old script therefore produced a *different* model — the single
# most expensive way to lose reproducibility.
#
# The old config is kept at configs/sft_full_a100.yaml and is a legitimate
# alternative recipe (full-SFT + FSDP); it is just not the default here.
#
# ── USAGE ──────────────────────────────────────────────────────────────────
#   bash dev/train_full_sft_a100.sh              # 5 GPUs, shipped recipe
#   bash dev/train_full_sft_a100.sh 3            # 3 GPUs
#   CONFIG=../configs/sft_full_a100.yaml bash dev/train_full_sft_a100.sh   # alternative
#
# Run this on 107 (the GPU box). The LLaMA-Factory tree and the 19,840-sample
# training json live there; this script never builds them from scratch.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO/dev/env.sh"

FSDIR="$REPO/LLaMA-Factory"
CONFIG="${CONFIG:-$REPO/configs/sft_full_a100_fulldata.yaml}"
NGPUS="${1:-5}"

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
echo "  gpus    : $NGPUS"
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

# setsid: the trainer must survive an SSH disconnect, otherwise a 4.5 h run
# dies at the 3 h mark with no trace.
setsid env \
    PYTHONPATH="$FSDIR/src" \
    HF_HOME="$HF_HOME" \
    HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
    TRANSFORMERS_OFFLINE="$TRANSFORMERS_OFFLINE" \
    TOKENIZERS_PARALLELISM=false \
    DISABLE_VERSION_CHECK=1 \
    torchrun --standalone --nproc_per_node "$NGPUS" src/train.py "$CONFIG" \
    > "$LOG" 2>&1 < /dev/null &

echo "  started (detached). tail the log:"
echo "    tail -f $LOG"
