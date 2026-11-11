# REPRODUCE.md — Full Walkthrough

> Step-by-step reproduction of every number in this repository.

---

## 0. Prerequisites

| Requirement | Version / spec |
|---|---|
| GPU | 5× A100-40GB (training) · 4× A100-40GB (inference) |
| Disk | ~50 GB (nuScenes + weights + outputs) |
| Python | 3.10+ |
| nuScenes | v1.0-trainval at `/path/to/nuScenes` (28,130 train / 6,019 val) |
| Base model | Qwen2-VL-2B-Instruct (Apache-2.0, not redistributed here) |

```bash
pip install -r requirements.txt
git submodule update --init --recursive     # LLaMA-Factory (Apache-2.0)
```

**Upstream-only inputs** (not redistributed — clone from
[`MIV-XJTU/FSDrive`](https://github.com/MIV-XJTU/FSDrive)):

| Path | Why |
|---|---|
| `create_data/` | upstream dataset helpers referenced by our builder |
| `tools/evaluation/` | the **official** `evaluation.py` our metric convention is aligned to |
| `MoVQGAN/` | the SBER MoVQGAN visual tokenizer (only needed for the full upstream pretraining stage) |

---

## 1. Build the training set

```bash
python dev/build_sft_trainval.py \
    --nuscenes-root /path/to/nuScenes \
    --out data/train_cot_motion.json
```

Produces **19,849** samples with per-sample ego-state hints:

```
Views: <image> ×6
Camera order: CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT
Current speed: 7.42 m/s
Vehicle: vx=7.31 m/s, vy=1.02 m/s, yaw_rate=0.01 rad/s
Closest lane heading: STRAIGHT (rel_yaw=+0.0 deg)
Mission Goal: FORWARD
Reply with ONLY the line: Trajectory:[(x1,y1),(x2,y2),...]
```

> ⚠️ Known upstream issue: `get_lane_heading()` reads `rec['log_token']`, which is
> `None` on a nuScenes *sample* record, so `Mission Goal` degenerates to `FORWARD`
> for every sample. See `docs/08-model-uses-text-not-vision.md` §"lane heading".

## 2. Train

```bash
bash dev/train_full_sft_a100.sh
```

| | |
|---|---|
| framework | LLaMA-Factory (submodule) + PyTorch DDP |
| adapter | LoRA r=64, α=128, on q/k/v/o + gate/up/down |
| frozen | vision tower, multi-modal projector |
| data | 19,849 samples, motion-rich filter (**3 s displacement >= 0.5 m**, not a speed threshold) |
| schedule | 3 epochs, 1,488 steps, lr 1e-4 cosine, warmup 5%, bf16 |
| wall clock | 4 h 38 m 14.78 s (5× A100) |
| final loss | **0.5419** (1.0194 → 0.5382 → 0.5152 → 0.5419) |

Output: `saves/qwen2_vl-2b/sft_full_a100_fulldata/adapter_model.safetensors` (~282 MiB)

## 3. Enrich the validation split

```bash
python dev/enrich_val_with_hints.py --out data/val_cot_motion_enriched.json
```

Reconstructs the same ego-state hints for the 4,416 val samples by looking up each
sample's nuScenes record. Without this step the model receives no ego-state
conditioning and collapses to a constant trajectory (62% identical outputs).

## 4. Infer

```bash
bash dev/run_infer_a100.sh
```

| | |
|---|---|
| engine | vLLM 0.19.1, TP=4, bf16, `max_model_len=16384` |
| LoRA | `max_lora_rank=64` |
| decoding | greedy (`temperature=0`), `max_tokens=128` |
| throughput | 0.16 samples/s (52 min for 500 samples) |
| output | `results_a100_v8.jsonl` — one line per sample |

Robustness features (both necessary in practice):
- **incremental JSONL flush** every 25 samples → a crash loses at most 25 samples
- **`setsid` detachment** → survives SSH disconnect

## 5. Evaluate

```bash
python dev/eval_official_convention.py \
    --results results_a100_v8.jsonl \
    --out results/a100_v8.metrics.json
```

Metric convention — **must** match upstream `tools/evaluation/evaluation.py`:

```
ST-P3 (cumulative average):
    L2(1s) = mean(value[0:2])
    L2(2s) = mean(value[0:4])
    L2(3s) = mean(value[0:6])
    Avg     = mean(L2(1s), L2(2s), L2(3s))

UniAD (single timestep):
    L2(1s) = value[1],  L2(2s) = value[3],  L2(3s) = value[5]
    Avg     = mean of the three
```

> ⚠️ Off-by-one alert: `value[1:4]` / `value[1:6]` **exclude** the t=0.5 s
> waypoint (the *smallest*-error one) and inflate ST-P3 Avg by ~0.10 m.
> See `docs/a100-sft/METRIC_CONVENTION_FIX.md`.

### 5b. Evaluate through the *official* pipeline (official GT + collision rate)

`dev/eval_official_convention.py` re-implements the convention and scores against
**our own reconstructed GT**. To get the numbers that are comparable to the paper,
run the upstream evaluator itself:

```bash
python dev/recompute_official_metrics.py
```

It rebuilds the token-order file, calls upstream `tools/match.py` and
`tools/evaluation/evaluation.py`, transposes our coordinate convention into the
official one (`official = (-lateral, forward)`), and writes
`results/official_metrics_local/metrics_official_convention.json`.

Requires the upstream `tools/` tree **and** the official GT pickles
(`tools/data/metrics/{gt_traj,gt_traj_mask,stp3_gt_seg,uniad_gt_seg}.pkl`; the two
`*_gt_seg.pkl` are ~3.1 GB and are **not** redistributed here — obtain them from the
upstream repository).

Expected output (official GT):

| | ST-P3 Avg | UniAD Avg | ST-P3 collision | UniAD collision |
|---|---|---|---|---|
| official GT (`gt_traj.pkl`) | **0.487** | **0.980** | 0.07% | 0.80% |
| our reconstructed label GT | 0.447 | 0.915 | — | — |

The two GTs are in the same frame and time-aligned (per-point difference 0.037 m
forward / 0.079 m lateral); the ~9% metric shift is a GT-source difference.
Quantify it yourself with:

```bash
python dev/diagnose_gt_equivalence.py
```

> ⚠️ Collision rate needs `scikit-image` and `pytorch_lightning`. If they are absent,
> the script falls back to an equivalent local implementation
> (`dev/_skimage_shim/`) — the **L2 numbers are unaffected** (they come from the
> official evaluator), the collision numbers are then approximations. Install both
> packages for exact parity.

## 6. Visualise

```bash
python dev/viz_cam_indiv.py --out_dir results_viz_cam_batch   # 104 per-sample + gallery
python dev/make_videos_v4.py  --out_dir results_videos       # 12 continuous videos
python dev/viz_error_fix.py   --out_dir results_viz_analysis # 5 error-attribution figures
```

All camera overlays use **real nuScenes calibration**:

```python
K @ (cs_rot.T @ (p_ego - cs_trans))
```

not a simplified pinhole model — see `docs/a100-sft/PROJECTION_FIX.md`.

## 7. Reproduce the vision ablation

```bash
python dev/debug_infer_local.py --index 7 --n 3 --corrupt none
python dev/debug_infer_local.py --index 7 --n 3 --corrupt black
python dev/debug_infer_local.py --index 7 --n 3 --corrupt noise
```

Expected: `--corrupt black` and `--corrupt noise` produce predictions close to
`none` (median shift ~3 cm over 50 samples), while removing the `Current speed`
hint makes the model collapse to a single constant trajectory.

For the decisive control -- swap in another real scene's six views -- use the
ablation battery:

```bash
python dev/ablation_vision.py --n 50 --min_speed 1.0
```

---

## Expected outputs

| Artefact | Check |
|---|---|
| `results/results_a100_v8.jsonl` | 500 lines; each has `id`, `predict`, `label`, `speed` |
| `results/results_a100_v8.metrics.json` | `ade ≈ 0.752`, `fde ≈ 1.707` (vs our reconstructed GT) |
| ST-P3 Avg — our label GT | ≈ 0.447 |
| UniAD Avg — our label GT | ≈ 0.915 |
| ST-P3 Avg — **official GT** | ≈ 0.487 |
| UniAD Avg — **official GT** | ≈ 0.980 |
| collision (ST-P3 / UniAD) | ≈ 0.07% / 0.80% |
| parse rate | 500/500 |

If numbers deviate materially, check in this order:
1. Are you using the same LoRA adapter?
2. Are the ego-state hints present in the prompt?
3. Is the chat template identical to the training one?
4. Is the ST-P3 slice `value[:(i+1)*2]` rather than `value[1:(i+1)*2]`?
5. Are you scoring against the official `gt_traj.pkl` (expect 0.487) or against our
   reconstructed label GT (expect 0.447)? The two must not be mixed.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Engine core initialization failed` | another user's job holds a GPU | `CUDA_VISIBLE_DEVICES=3,4,5,7` |
| segfault mid-run | SSH disconnect killed the process | launch under `setsid` |
| `No module named 'nuscenes'` | wrong interpreter | the viz scripts need the devkit; use the same env as the builder |
| all predictions `(0,0)` | hints missing from the prompt | run step 3 and point `--val_data` at the enriched file |
| trajectory drawn near the horizon | simplified pinhole in use | use the nuScenes calibration formula above |
| ST-P3 Avg ≈ 0.55 instead of 0.447 | off-by-one slice | see step 5 |
