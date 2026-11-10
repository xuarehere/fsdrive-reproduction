#!/usr/bin/env bash
# Full SFT training on 5xA100 (or any multi-GPU machine)
# Usage: bash train_full_sft_a100.sh [num_gpus]
# Default 5 GPUs.
set -e
cd /nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory

# 1. Build SFT data (if not already built)
if [ ! -f /nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/train_cot_motion.json ]; then
    echo "Building SFT data..."
    HF_HOME=/nfs/xujr/py/fsdrive_a100_run/hf_cache \
    python3 /nfs/xujr/py/fsdrive_a100_run/dev/build_sft_server.py
fi

# 2. Check number of GPUs
NGPUS=${1:-5}
echo "Using $NGPUS GPUs for full SFT"

# 3. Pre-compute Qwen2-VL visual token cache for all trainval samples
# (so the model doesn't need to re-encode images each epoch)
# This is already done by build_sft_server.py

# 4. Update dataset_info.json
python3 -c "
import json
p = '/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/dataset_info.json'
info = json.load(open(p))
info['train_cot_motion'] = {
    'file_name': 'train_cot_motion.json',
    'formatting': 'sharegpt',
    'columns': {
        'messages': 'conversations',
        'images': 'images'
    }
}
info['val_cot_motion'] = {
    'file_name': 'val_cot_motion.json',
    'formatting': 'sharegpt',
    'columns': {
        'messages': 'conversations',
        'images': 'images'
    }
}
json.dump(info, open(p, 'w'), indent=2)
print('Updated dataset_info.json')
"

# 5. Run full SFT with accelerate/torchrun
# Use FSDP for memory efficiency
HF_HOME=/nfs/xujr/py/fsdrive_a100_run/hf_cache \
DISABLE_VERSION_CHECK=1 \
torchrun --nnodes 1 --nproc_per_node $NGPUS src/train.py \
    /nfs/xujr/py/fsdrive_a100_run/configs/sft_full_a100.yaml
