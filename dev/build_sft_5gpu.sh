#!/usr/bin/env bash
# Parallel build of SFT data across N GPUs.
#
# NOTE: this script is NOT the one that produced the shipped training set —
# see dev/build_sft_trainval.py (19,840 samples). It emits val_cot_motion_single.json
# (the name the current inference flow needs); the older val_cot_motion.json is retired.
#
# GPU indices are discovered at run time: 107 is shared with other users and any
# hard-coded list goes stale within days.
#
# Usage: bash build_sft_5gpu.sh [num_gpus]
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
rm -f $PARTS_DIR/*.json $PARTS_DIR/*.log

mkdir -p $PARTS_DIR

export HF_HOME=/home/user/.cache/huggingface
export TRANSFORMERS_CACHE=/home/user/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=<REPO>/MoVQGAN

pids=()
for r in $(seq 0 $((N_GPU - 1))); do
    GPU=${GPUS[$r]}
    START=$(( r * CHUNK ))
    END=$(( (r + 1) * CHUNK ))
    if [ $END -gt $TOTAL ]; then END=$TOTAL; fi
    LOG=$PARTS_DIR/build_rank${r}.log
    echo "rank=$r gpu=$GPU samples [$START, $END) -> $LOG"
    nohup bash -c "CUDA_VISIBLE_DEVICES=$GPU python3 <REPO>/dev/build_sft_server.py \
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
python3 - << 'PY'
import json, glob
parts = sorted(glob.glob('<REPO>/build_parts/train_rank*.json'))
all_train = []
for p in parts:
    d = json.load(open(p))
    all_train.extend(d)
    print(f"loaded {p}: {len(d)} samples")
print(f"merged train: {len(all_train)}")
with open('<REPO>/LLaMA-Factory/data/train_cot_motion.json', 'w') as f:
    json.dump(all_train, f)

parts = sorted(glob.glob('<REPO>/build_parts/val_rank*.json'))
all_val = []
for p in parts:
    d = json.load(open(p))
    all_val.extend(d)
print(f"merged val: {len(all_val)}")
with open('$OUT_DIR/val_cot_motion_single.json', 'w') as f:
    json.dump(all_val, f)

# Merge GT (visual tokens)
gt_train = {}
gt_val = {}
for r in range(5):
    p = f'<REPO>/build_parts/gt_rank{r}.json'
    try:
        d = json.load(open(p))
        # train and val are mixed in d; need to know which is which
        # Actually build_sft_server.py mixes them. Let me re-merge from saved GT.
        gt_train.update({k: v for k, v in d.items() if k in {x['id'] for x in all_train}})
        gt_val.update({k: v for k, v in d.items() if k in {x['id'] for x in all_val}})
    except FileNotFoundError:
        pass
with open('<REPO>/LLaMA-Factory/data/val_cot_motion_tokens.json', 'w') as f:
    json.dump({**gt_train, **gt_val}, f)
print(f"merged gt tokens: {len(gt_train)+len(gt_val)}")
PY

echo "DONE"