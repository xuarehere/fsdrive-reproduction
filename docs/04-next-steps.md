# Next Steps

## To reach paper-level (L2@3s ~ 1.2 m)

### Required: Real nuScenes v1.0-trainval
- 6 cameras per sample (vs 1 we have)
- 23,388 training samples (vs 344 mini)
- 6,019 val samples (vs 262 mini)
- HD map expansion file for lane heading

**Sources** (user can provide):
1. nuScenes.org: register + sign ToS + download ~150 GB (samples + sweeps + map expansion)
2. Academic mirrors (Hydra, Labella, etc.) — search for `nuScenes v1.0-trainval mirror`
3. Direct from user's institutional copy (if any)

### Required: Full SFT (not LoRA)
- LoRA caps the model capacity that can be learned
- 5×A100 80GB + FSDP for full SFT
- 12 epochs (paper recipe)

### Once data is on server:

```bash
# On user's machine
cd /nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory
HF_HOME=~/.cache/huggingface HF_HUB_OFFLINE=0 \
  torchrun --nnodes 1 --nproc_per_node 5 \
    /nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/src/train.py \
    /nfs/xujr/py/fsdrive_a100_run/configs/sft_full_a40.yaml
```

(Use full_a40.yaml with proper paths; or modify for FSDP)

### Timeline
- Download data: 4-6 hours
- Build SFT data: 30 min
- Full SFT 12 epoch on 5×A100: 6-12 hours
- Total: 1-2 days of waiting

## Quick wins (without more data)

1. **Use the local 3090 ckpt-50** (2.15 m L2@3s) instead of server LoRA — it's actually the best
2. **Fix the prompt** — current asks for "Trajectory:[...]" format but doesn't enforce enough
3. **More epochs of LoRA on mini with proper data augmentation**

## If you give me the data

I can:
1. Extract real 6-camera data (1 hour)
2. Build proper SFT training set with map context (30 min)
3. Start full SFT on 5×A100 (12-24 hours)
4. Evaluate and report

Just say "go" when ready.
