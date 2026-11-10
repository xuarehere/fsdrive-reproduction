# FSDrive A100 SFT — Project Progress

> Last update: 2026-09-23 (after v8 full-500 inference completed)
> Goal: end-to-end SFT → inference → eval pipeline producing useful trajectory predictions.

---

## FINAL RESULT (v8, full 500 val samples)

| Metric | Value |
|---|---|
| **ADE** | **0.7522 m** |
| **FDE** | **1.7067 m** |
| n_total | 500 |
| n_parsed | 500 (100%) |
| Runtime | 3100.1 s (0.16 samples/s, TP=4 on A100) |

### Per-waypoint ADE (monotonic growth as expected)
| t (s) | ADE (m) |
|---|---|
| 0.5 | 0.108 |
| 1.0 | 0.261 |
| 1.5 | 0.473 |
| 2.0 | 0.775 |
| 2.5 | 1.189 |
| 3.0 | 1.707 |

### Speed bucket breakdown
| speed (m/s) | n | ADE (m) | FDE (m) |
|---|---|---|---|
| [0,1) | 17 | 1.10 | 2.81 |
| [1,3) | 49 | 0.92 | 2.25 |
| [3,5) | 48 | 0.79 | 1.96 |
| [5,10) | 299 | **0.69** | **1.59** |
| [10,20) | 87 | 0.79 | 1.45 |

### Correlations
- speed ↔ pred_disp: 0.998 (model uses speed hint)
- speed ↔ gt_disp: 0.979
- pred_disp ↔ gt_disp: 0.978 (output magnitude tracks GT)

### Output files
- JSONL: `/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl`
- Metrics: `/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.metrics.json`
- Visualizations: `/nfs/xujr/py/fsdrive_a100_run/results_viz_v8/{trajectories.png,metrics.png,speed_vs_ade.png}`

---

## Hardware / Environment
- **Local Claude control**: `10.192.41.183` (this session)
- **Remote FSDrive box**: `10.3.3.107` (user `user`, SSH key auth, no password)
- **Remote project root**: `/nfs/xujr/py/fsdrive_a100_run/`
- **GPUs on 107**: 3× A40 (0,1,2), 5× A100-PCIE-40GB (3,4,5,6,7)
  - **GPU 6 is held by another user's job** (`research_ucf_wsvad/train_ucf.py`, 20GB used). Don't touch.
  - Use **CUDA_VISIBLE_DEVICES=3,4,5,7** for our inference.
- **NuScenes**: v1.0-trainval at `/nfs/xujr/py/datasets/nuScenes/` (34149 samples, 8 map locations)
- **Model**: Qwen2-VL-2B-Instruct snapshot at `/home/user/.cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c/`

---

## Completed Work

### SFT Training (full data on A100) — DONE
- Config: `configs/sft_full_a100_fulldata.yaml`
- Command: `torchrun --nproc_per_node=5` (5× A100 DDP)
- Started: 2026-09-21 ~22:26; **Finished: 2026-09-22 03:03:39**
- Total runtime: 4h 38m (16694.79s)
- Final loss: **0.5419**, train_loss curve: 1.0194 → 0.5382 → 0.5152 → 0.5419
- Steps: 1488 / 1488, 3 epochs, batch effective ~65
- LoRA rank: 64
- Adapter saved at: `LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/adapter_model.safetensors` (295 MB)
- Training log: `/tmp/sft_full5gpu_20260921_215644.log`

### v6 Inference (broken, abandoned) — REPLACED
- Original `dev/infer_a100_full.py` v6 had hardcoded prompt with no per-sample hints
- 62% mode collapse, ADE/FDE = NaN

### Root Cause Identification & Fix — DONE
- **Bug**: training data had `Current speed / Vehicle state / Mission Goal` per-sample hints, but inference `USER_TEXT` only had `Views: ...`
- **Also**: `val_cot_motion_single.json` (4416 samples, used by inference) was built by `build_sft_trainval.py:out_val` block that wrote only `id/images/predict/label` — **no system/conversations**
- **Side finding**: `rec['log_token']` in `get_lane_heading` is `None` (should go via `scene_token → scene → log_token`). Result: train and val all got goal=FORWARD. Model never learned LEFT/RIGHT distinction.

### Fix Applied (v7) — DONE
- `dev/enrich_val_with_hints.py`: enriches val with same hint format as training data
- `dev/infer_a100_v7.py`: uses enriched val, no hardcoded prompt
- Output: `LLaMA-Factory/data/val_cot_motion_enriched.json` (4416 samples with hints)

### v7 Test 50 — DONE
- ADE 0.8112, FDE 1.9205, 50/50 parsed. Confirmed fix works.

### v7 Full 500 — CRASHED
- Started ~00:32, crashed at sample 131/500 with Python segfault (dmesg showed python segfault + GPU Xid error on PCI:0000:c2:00 = GPU 6)
- GPU 6 is shared with other user's job; suspected NCCL topology scan issue

### v8 Robust Inference — DONE (success)
- New `dev/infer_a100_v8.py`: writes jsonl incrementally every 25 samples, uses setsid for full detach
- Final result: **ADE 0.7522, FDE 1.7067, 500/500 parsed**

### Visualizations — DONE
- `dev/viz_v7.py` (run via `qwen_pretrain` env, has matplotlib)
- Output: `results_viz_v8/{trajectories.png,metrics.png,speed_vs_ade.png}`

---

## Key Insights & Decisions

### What's working well
- Model uses speed hint effectively (correlation 0.998)
- Output magnitude tracks GT displacement (correlation 0.978)
- High-speed scenarios (5-10 m/s, 60% of samples) achieve ADE 0.69m, FDE 1.59m
- Per-waypoint ADE grows monotonically with horizon (0.108m → 1.707m)

### Known limitations (NOT retraining)
- Low-speed scenarios (<1 m/s) the model stops too early; ADE 1.10m, FDE 2.81m
- All training/val goals were FORWARD (lane heading bug). Model can't do LEFT/RIGHT lane changes.
- These are data limitations, not model bugs.

### Decision: NO retraining
- Final v8 metrics are reasonable for the training data and inference pipeline
- Fixing lane heading and adding historical trajectory would require rebuilding training data (4+ hours on 5 A100s)
- Out of scope for current task

---

## Files / Scripts Inventory

| Path | Purpose |
|---|---|
| `LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/adapter_model.safetensors` | Final SFT LoRA adapter |
| `LLaMA-Factory/data/train_cot_motion.json` | 19423 train samples |
| `LLaMA-Factory/data/val_cot_motion_single.json` | 4416 val samples (raw, no hints) |
| `LLaMA-Factory/data/val_cot_motion_enriched.json` | 4416 val samples WITH hints (used by v7/v8) |
| `dev/enrich_val_with_hints.py` | Adds hints to val |
| `dev/infer_a100_v8.py` | Final inference (incremental flush, robust) |
| `dev/infer_a100_v7.py` | Earlier version (worked but not crash-resilient) |
| `dev/viz_v7.py` | Visualization (needs qwen_pretrain env for matplotlib) |
| `results_a100_v8.{jsonl,metrics.json}` | Final 500 results |
| `results_viz_v8/` | Final visualizations |
| `dev/build_sft_trainval.py` | Original train+val builder (has lane heading bug) |
| `CLAUDE_PROGRESS.md` | This file |

---

## Commands cheat-sheet

```bash
# SSH to 107
ssh -i ~/.ssh/id_rsa user@10.3.3.107

# Run inference (must use A100s 3,4,5,7; GPU 6 is occupied by other user)
cd /nfs/xujr/py/fsdrive_a100_run
/tmp/run_infer_v8.sh    # uses setsid for full detach

# Or manually:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3,4,5,7 \
  setsid /home/user/miniconda3/envs/vllm/bin/python3 -u dev/infer_a100_v8.py \
    --max_samples 500 --batch_size 25 --viz \
    > /tmp/infer_v8.log 2>&1 &

# Visualize (use qwen_pretrain env for matplotlib)
/home/user/miniconda3/envs/qwen_pretrain/bin/python3 dev/viz_v7.py \
  --jsonl results_a100_v8.jsonl --out_dir results_viz_v8 --max_n 16
```

---

## 183 Settings Update

Pre-existing config that caused 533k blowup:
- `autoCompact: false`
- `CLAUDE_CODE_AUTO_COMPACT_WINDOW: "700000"`
- `effortLevel: "xhigh"`
- `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS: "true"`

Now (user-edited 2026-09-23):
- `autoCompact: true` ✓
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS: "1000000"` (1M context)
- `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE: "80"` (compact at 80% of context = 800k)
- `CLAUDE_CODE_AUTO_COMPACT_WINDOW: "600000"` (600k hard cap)
- `CLAUDE_CODE_MAX_OUTPUT_TOKENS: "128000"`
- `effortLevel: "xhigh"` (kept)
- `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS: "true"` (kept)