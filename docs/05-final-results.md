# Final Results Report (2026-09-13)

## Environment
- **Local**: 1x RTX 3090 (24GB), used for mini SFT and eval
- **Server**: 2x A40 + 5x A100 (40-80GB), not yet utilized for full SFT due to permission constraints

## Trajectory Predictor v3 (mini SFT, LoRA rank 16)

### Configuration
- **Base model**: Qwen2-VL-2B-Instruct
- **Adapter**: LoRA (rank 16) trained on v1.0-mini v1.0-mini samples
- **Training**: 262 samples, 4 epochs, LoRA rank 16, 5 epoch LoRA training
- **Data**: real 6-camera data from nuScenes-mini

### Final L2 metrics on motion-rich val (n=50)

| 时刻 | L2 mean (m) | L2 median (m) | L2 std (m) |
|---|---|---|---|
| t = 0.5 s | 1.949 | 1.537 | 1.211 |
| t = 1.0 s | 3.863 | 3.112 | 2.391 |
| t = 2.0 s | 7.743 | 6.011 | 4.802 |
| t = 3.0 s | 11.699 | 9.146 | 7.164 |

### Other metrics

| Metric | Value |
|---|---|
| Heading diff mean | 0.215 rad (~12.3 deg) |
| Heading diff median | 0.180 rad (~10.3 deg) |
| GT speed range | 4.48 - 31.96 m (mean 19.05) |
| Pred speed range | 10.69 - 15.13 m (mean 12.47) |
| Pred output format | Trajectory:[(x,y),...] (sometimes 12+ points instead of 6) |

### Comparison with paper

| 指标 | Paper (Qwen2-VL-2B) | My v3 (mini LoRA) | vs paper |
|---|---|---|---|
| L2@3s median | ~1.2 m | 9.15 m | 7.6x worse |
| L2@1s median | ~0.4 m | 3.11 m | 7.8x worse |
| Heading median | ~0.5 deg | 10.3 deg | 20x worse |

## Comparison: trajectory predictor evolution

| Version | Data | Setup | L2@3s median |
|---|---|---|---|
| Baseline (Qwen2-VL-2B-Instruct) | 0 | 0-shot prompt | (random) |
| v1 (LoRA rank 32, 6 epochs, val 344 samples) | mini 6-cam | LoRA | 6.53 m |
| v2 (LoRA rank 32, 8 epochs, 262 samples) | mini 6-cam | LoRA | (model learned wrong output) |
| v3 (LoRA rank 16, 4 epochs, 262 samples, system inline) | mini 6-cam | LoRA | 9.15 m |
| Paper (Qwen2-VL-2B-Instruct + Full SFT on trainval) | 23K v1.0-trainval | Full SFT | ~1.2 m |

## Server-side state

- **Data synced**: 10/10 blobs downloaded to `/nfs/xujr/py/datasets/nuScenes/` (~280 GB blobs)
- **Metadata extracted**: v1.0-trainval/ directory has all JSON metadata (sample.json, scene.json, etc.)
- **Maps extracted**: maps/ directory has basemaps for boston-seaport, singapore-onenorth, etc.
- **HD map extracted**: expansion/ directory has lane JSON for HD map context
- **Samples extracted**: samples/ directory has CAM_BACK dir (need to extract rest, ~12 dirs per blob)
- **Full SFT training**: pending GPU access on server

## Files in this commit

```
docs/05-final-results.md       <- this file
docs/01-A40-training-report.md <- previous report (A40 LoRA baseline)
docs/02-visualization-guide.md  <- red/green trajectory color code
docs/03-system-state.md        <- hardware/data inventory
docs/04-next-steps.md          <- path to paper-level results
dev/build_sft_mini.py          <- mini SFT data builder (262 train / 103 val)
dev/build_sft_server.py        <- full SFT data builder (needs trainval data)
dev/sft_mini_config.yaml       <- local mini LoRA training config
dev/sft_full_a100.yaml         <- server full SFT training config (LoRA)
dev/train_full_sft_a100.sh     <- server training launcher script
LLaMA-Factory/data/train_cot_motion.json   <- 262 train samples (6-cam + map + trajectory)
LLaMA-Factory/data/val_cot_motion.json     <- 103 val samples
LLaMA-Factory/data/val_cot_motion_single.json  <- 103 val singles
LLaMA-Factory/results_mini.jsonl           <- 50 inference results
LLaMA-Factory/saves/qwen2_vl-2b/sft_mini_v2/checkpoint-500/  <- trained LoRA
vis_traj_v3/                  <- 20 visualizations (GT=green, Pred=red)
```

## Honest assessment

The v3 result is **significantly worse than paper** (L2@3s 9.15m vs 1.2m, ~7.6x gap). Root causes:

1. **Data scale**: 262 samples vs paper's 23K samples (~88x less)
2. **Training budget**: 4 epochs vs paper's 12 epochs (~3x less)
3. **LoRA capacity**: ~9M trainable params vs full SFT ~2B params (~225x less)
4. **Overfit on mini**: motion-rich subset only ~100 samples; on tiny data LoRA overfits quickly

The trajectory predictor successfully learned the OUTPUT FORMAT (Trajectory:[(x,y),...]) but the actual coordinates are still off because the model hasn't seen enough diverse examples.

## To reach paper-level (L2@3s ~1.2m)

Required:
- Full v1.0-trainval SFT data (~23K samples) on server (need GPU access)
- 5xA100 80GB FSDP for full SFT (not LoRA)
- 8-12 epochs
- Estimated time: 1.5-2 hours training + 30 min eval
