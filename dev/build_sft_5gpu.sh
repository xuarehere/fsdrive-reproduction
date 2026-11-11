#!/usr/bin/env bash
# build_sft_5gpu.sh — parallel build of SFT data across N GPUs.
#
# NOTE: this script is NOT the one that produced the shipped training set —
# see dev/build_sft_trainval.py (19,840 samples). It emits val_cot_motion_single.json
# (the name the current inference flow needs); the older val_cot_motion.json is retired.
#
# GPU indices are discovered at run time: 107 is shared with other users and any
# hard-coded list goes stale within days.
#
# Every path comes from dev/env.sh (FSDRIVE_ROOT / HF_HOME / FSDRIVE_PY),
# so this script is portable: `source dev/env.sh` then run it anywhere.
#
# Usage: bash dev/build_sft_5gpu.sh [num_gpus]
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
cd "$FSDRIVE_ROOT"

N_GPU="${1:-5}"
GPUS=$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
       | awk -F', ' '$2-$3 >= 30000 {print $1}' | head -"$N_GPU" | tr '\n' ' ')
if [ -z "$GPUS" ]; then
  echo "❌ no free GPUs (need $N_GPU with >=30 GB free)"
  nvidia-smi --query-gpu=index,memory.used --format=csv
  exit 1
fi
echo "Using GPUs: $GPUS"

TOTAL=19840   # the built set is 19,840 samples (not the 34,149 total scenes)
CHUNK=$(( (TOTAL + N_GPU - 1) / N_GPU ))   # ceil division

OUT_DIR="$FSDRIVE_ROOT/LLaMA-Factory/data"
PARTS_DIR="$FSDRIVE_ROOT/build_parts"
rm -f "$PARTS_DIR"/*.json "$PARTS_DIR"/*.log

mkdir -p "$PARTS_DIR"

export HF_HOME
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$FSDRIVE_ROOT/MoVQGAN"

pids=()
for r in $(seq 0 $((N_GPU - 1))); do
    GPU=${GPUS[$r]}
    START=$(( r * CHUNK ))
    END=$(( (r + 1) * CHUNK ))
    if [ $END -gt $TOTAL ]; then END=$TOTAL; fi
    LOG=$PARTS_DIR/build_rank${r}.log
    echo "rank=$r gpu=$GPU samples [$START, $END) -> $LOG"
    nohup bash -c "CUDA_VISIBLE_DEVICES=$GPU $FSDRIVE_PY $FSDRIVE_ROOT/dev/build_sft_server.py \
        --start $START --end $END --out $PARTS_DIR/train_rank${r}.json \
        --val-out $PARTS_DIR/val_rank${r}.json --gt-out $PARTS_DIR/gt_rank${r}.json" \
        > "$LOG" 2>&1 &
    pids+=($!)
done

echo "Spawned ${#pids[@]} workers: ${pids[*]}"
for pid in "${pids[@]}"; do
    wait $pid || echo "rank pid $pid exited non-zero"
done

# Merge
FSDRIVE_ROOT="$FSDRIVE_ROOT" FSDRIVE_PARTS="$PARTS_DIR" FSDRIVE_OUT_DIR="$OUT_DIR" \
python3 - <<'PY'
import json, glob, os
root = os.environ["FSDRIVE_ROOT"]
parts_dir = os.environ["FSDRIVE_PARTS"]
out_dir = os.environ["FSDRIVE_OUT_DIR"]

parts = sorted(glob.glob(f'{parts_dir}/train_rank*.json'))
all_train = []
for p in parts:
    d = json.load(open(p))
    all_train.extend(d)
    print(f"loaded {p}: {len(d)} samples")
print(f"merged train: {len(all_train)}")
with open(f'{out_dir}/train_cot_motion.json', 'w') as f:
    json.dump(all_train, f)

parts = sorted(glob.glob(f'{parts_dir}/val_rank*.json'))
all_val = []
for p in parts:
    d = json.load(open(p))
    all_val.extend(d)
print(f"merged val: {len(all_val)}")
with open(f'{out_dir}/val_cot_motion_single.json', 'w') as f:
    json.dump(all_val, f)

# Merge GT (visual tokens)
gt_train, gt_val = {}, {}
train_ids = {x['id'] for x in all_train}
val_ids = {x['id'] for x in all_val}
for p in sorted(glob.glob(f'{parts_dir}/gt_rank*.json')):
    try:
        d = json.load(open(p))
        gt_train.update({k: v for k, v in d.items() if k in train_ids})
        gt_val.update({k: v for k, v in d.items() if k in val_ids})
    except FileNotFoundError:
        pass
with open(f'{out_dir}/val_cot_motion_tokens.json', 'w') as f:
    json.dump({**gt_train, **gt_val}, f)
print(f"merged gt tokens: {len(gt_train) + len(gt_val)}")
PY

echo "DONE"
