#!/usr/bin/env bash
# Parallel build of SFT data on 5 A100 GPUs (3,4,5,6,7).
# Splits 34149 nuScenes samples into 5 chunks; each chunk is encoded on its own GPU.
# Usage: bash build_sft_5gpu.sh
set -e
cd /nfs/xujr/py/fsdrive_a100_run

N_GPU=5
GPUS=(3 4 5 6 7)
TOTAL=34149
CHUNK=$(( (TOTAL + N_GPU - 1) / N_GPU ))   # ceil division

OUT_DIR=/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data
PARTS_DIR=/nfs/xujr/py/fsdrive_a100_run/build_parts
rm -f $PARTS_DIR/*.json $PARTS_DIR/*.log

mkdir -p $PARTS_DIR

export HF_HOME=/home/user/.cache/huggingface
export TRANSFORMERS_CACHE=/home/user/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/nfs/xujr/py/fsdrive_a100_run/MoVQGAN

pids=()
for r in $(seq 0 $((N_GPU - 1))); do
    GPU=${GPUS[$r]}
    START=$(( r * CHUNK ))
    END=$(( (r + 1) * CHUNK ))
    if [ $END -gt $TOTAL ]; then END=$TOTAL; fi
    LOG=$PARTS_DIR/build_rank${r}.log
    echo "rank=$r gpu=$GPU samples [$START, $END) -> $LOG"
    nohup bash -c "CUDA_VISIBLE_DEVICES=$GPU python3 /nfs/xujr/py/fsdrive_a100_run/dev/build_sft_server.py \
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
parts = sorted(glob.glob('/nfs/xujr/py/fsdrive_a100_run/build_parts/train_rank*.json'))
all_train = []
for p in parts:
    d = json.load(open(p))
    all_train.extend(d)
    print(f"loaded {p}: {len(d)} samples")
print(f"merged train: {len(all_train)}")
with open('/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/train_cot_motion.json', 'w') as f:
    json.dump(all_train, f)

parts = sorted(glob.glob('/nfs/xujr/py/fsdrive_a100_run/build_parts/val_rank*.json'))
all_val = []
for p in parts:
    d = json.load(open(p))
    all_val.extend(d)
print(f"merged val: {len(all_val)}")
with open('/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion.json', 'w') as f:
    json.dump(all_val, f)

# Merge GT (visual tokens)
gt_train = {}
gt_val = {}
for r in range(5):
    p = f'/nfs/xujr/py/fsdrive_a100_run/build_parts/gt_rank{r}.json'
    try:
        d = json.load(open(p))
        # train and val are mixed in d; need to know which is which
        # Actually build_sft_server.py mixes them. Let me re-merge from saved GT.
        gt_train.update({k: v for k, v in d.items() if k in {x['id'] for x in all_train}})
        gt_val.update({k: v for k, v in d.items() if k in {x['id'] for x in all_val}})
    except FileNotFoundError:
        pass
with open('/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_tokens.json', 'w') as f:
    json.dump({**gt_train, **gt_val}, f)
print(f"merged gt tokens: {len(gt_train)+len(gt_val)}")
PY

echo "DONE"