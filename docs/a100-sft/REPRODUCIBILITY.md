# REPRODUCIBILITY.md

> Exact commands + environment to reproduce the inference pipeline.

---

## 🖥️ Environment

### Hardware
- **GPU**: 5× NVIDIA A100-PCIE-40GB (TP=4 used; GPU 6 occupied by other user)
- **RAM**: ~256 GB recommended
- **Disk**: ~50 GB (for nuScenes + model weights + outputs)

### Software stack

| Component | Version | Notes |
|---|---|---|
| Python (system) | 3.10 / 3.12 | `/usr/bin/python3` (has `nuscenes` devkit) |
| Python (qwen_pretrain env) | 3.12 | `/home/user/miniconda3/envs/qwen_pretrain/bin/python3` |
| Python (vllm env) | 3.12 | `/home/user/miniconda3/envs/vllm/bin/python3` |
| nuScenes devkit | latest | for projection + calibration |
| vLLM | 0.19.1 | inference engine |
| transformers | 4.46.3 | Qwen2-VL |
| pyquaternion | latest | rotation math |
| Pillow | latest | image I/O |
| matplotlib | ≥3.9 | viz |
| numpy | ≥1.24 | numerical |

### Model
- **Qwen2-VL-2B-Instruct** snapshot at:
  `/home/user/.cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c/`

### Trained LoRA adapter (~300 MB)
- Path: `<REPO>/LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/`
- Contains: `adapter_model.safetensors` + tokenizer + chat template
- Training loss curve: see `trainer_log.jsonl`

### nuScenes data
- Full v1.0-trainval at `<NUSCENES_ROOT>/`
- 28,130 train / 6,019 val samples, 8 map locations, 6 cameras per frame
- Pre-enriched val (4416 samples with system/conversations): `results/val_cot_motion_enriched.json`

---

## 🔁 Reproduce from scratch

### 1. Enrich val data with hints (1 min)
```bash
cd <REPO>
/usr/bin/python3 dev/enrich_val_with_hints.py
# Output: LLaMA-Factory/data/val_cot_motion_enriched.json (4416 samples)
```

### 2. Run inference (50 min on 5×A100)
```bash
cd <REPO>

# Use tmux/setsid for SSH resilience
nohup /tmp/run_infer_v8.sh &

# Contents of /tmp/run_infer_v8.sh:
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3,4,5,7 \
setsid /home/user/miniconda3/envs/vllm/bin/python3 -u dev/infer_a100_v8.py \
    --max_samples 500 \
    --batch_size 25 \
    --out results_a100_v8.jsonl \
    --metrics_out results_a100_v8.metrics.json \
    --viz_dir results_viz_v8 \
    >> /tmp/infer_v8_full500.log 2>&1 &

# Runtime: ~52 min for 500 samples
```

### 3. Generate all visualizations (15-30 min depending on which you run)

```bash
cd <REPO>

# A) Per-sample + combined batch (104 files)
/usr/bin/python3 dev/viz_cam_indiv.py
# Note: must use system python which has nuscenes

# B) All base figures (14 files)
# NOTE: must use system python — the qwen_pretrain env has no `nuscenes`, which
# every camera-overlay script needs for real calibration. See docs/PROJECTION_FIX.md
/usr/bin/python3 dev/viz_suite.py
/usr/bin/python3 dev/viz_paper_style.py
/usr/bin/python3 dev/viz_extended.py
/usr/bin/python3 dev/viz_poster.py
/usr/bin/python3 dev/viz_individual.py
/usr/bin/python3 dev/viz_more_qualitative.py  # 43 galleries
/usr/bin/python3 dev/viz_error_fix.py        # 5 fix figures
/usr/bin/python3 dev/viz_bev_v2.py            # BEV no overlap

# C) Videos (7 total, requires ffmpeg)
/usr/bin/python3 dev/make_video.py      # 2 base videos
/usr/bin/python3 dev/make_videos_v2.py  # 5 more videos
```

### 4. Generate fixed error analysis (5 figures)
```bash
/home/user/miniconda3/envs/qwen_pretrain/bin/python3 dev/viz_error_fix.py
```

### 5. (Optional) Re-train LoRA from scratch (~5h on 5×A100)
```bash
# NOTE: the yaml lives in configs/, not in LLaMA-Factory/ — pass the repo path.
# The launcher wires HF_HOME / offline flags / GPU list for you:
cd <REPO>
bash dev/train_full_sft_a100.sh 5

# Equivalent explicit form (the launcher does exactly this):
#   cd <REPO>/LLaMA-Factory
#   env PYTHONPATH=src \
#     HF_HOME=/home/user/.cache/huggingface \
#     HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
#     torchrun --standalone --nproc_per_node=5 src/train.py \
#     <REPO>/configs/sft_full_a100_fulldata.yaml
```

---

## 🔑 Key command-line args

| Arg | Default | Purpose |
|---|---|---|
| `--max_samples` | None | Cap number of val samples |
| `--batch_size` | 20 | JSONL flush frequency |
| `--start_offset / --end_offset` | 0/None | Slice val set |
| `--tp` | 4 | Tensor parallel size |
| `--max_model_len` | 16384 | Max sequence length |
| `--max_lora_rank` | 64 | LoRA rank (must match trained) |
| `--gpu_memory_utilization` | 0.85 | vLLM memory budget |
| `--temperature` | 0.0 | Greedy decoding |
| `--viz` | False | Enable viz (uses matplotlib) |

---

## 🐛 Common issues

| Issue | Cause | Fix |
|---|---|---|
| `RuntimeError: Engine core initialization failed` | GPU 6 occupied by other user | Use `CUDA_VISIBLE_DEVICES=3,4,5,7` (skip GPU 6) |
| Segfault at sample ~131 | setsid not used; SSH disconnect kills process | Use `setsid` + write to `/tmp/*.log` |
| `ModuleNotFoundError: No module named 'nuscenes'` | using qwen_pretrain env | Use `/usr/bin/python3` for viz scripts that need nuScenes |
| Predictions all `(0,0)` | Wrong hint format in prompt | Use enriched val data via `viz_cam_indiv.py` flow |
| Image trajectory off-screen | Wrong camera calibration | Check `cs_rot.T @ (p_ego - cs_trans)` formula |
| Wrong result comparison to paper | Using different metric definition | See METRICS_DETAIL.md |

---

## 📊 Reproducibility check

After running, your outputs should match within noise:
- `results/results_a100_v8.metrics.json` → `ade ≈ 0.75, fde ≈ 1.71`
- `results/results_a100_v8.jsonl` → 500 lines, each with id/predict/label/speed/goal

If significantly off, check:
1. Are you using the same LoRA adapter?
2. Are hints being included in prompt?
3. Is the chat template matching?

---

## 🧪 Smoke test (5 min)

To quickly verify the pipeline works:
```bash
cd <REPO>
/usr/bin/python3 dev/infer_a100_v8.py --max_samples 5 --out /tmp/test.jsonl --metrics_out /tmp/test.metrics.json
# Should complete in ~2 min, output 5 predictions
```
