# FSDrive Reproduction — nuScenes Trajectory Planning

> An independent reproduction of **FutureSightDrive** *(NeurIPS 2025 Spotlight)*,
> together with a systematic ablation of **what the published trajectory-planning
> metrics actually measure**.
>
> Upstream paper: *FutureSightDrive: Thinking Visually with Spatio-Temporal CoT for
> Autonomous Driving* — Zeng et al., Amap/Alibaba + Xi'an Jiaotong University + DAMO Academy.
> Upstream code: [`MIV-XJTU/FSDrive`](https://github.com/MIV-XJTU/FSDrive) · [arXiv:2505.17685](https://arxiv.org/abs/2505.17685) · [project page](https://miv-xjtu.github.io/FSDrive.github.io)

---

## TL;DR

We reproduced the full FSDrive pipeline — LoRA SFT of Qwen2-VL-2B on nuScenes,
vLLM inference, official ST-P3 / UniAD evaluation — and obtained trajectory errors
**at or below the published numbers**:

| Metric (500 nuScenes val samples) | This repo | Paper |
|---|---|---|
| ST-P3 Avg L2 | **0.447 m** | 0.530 m |
| UniAD Avg L2 | **0.915 m** | 0.960 m |
| UniAD L2 @ 1s | **0.262 m** | 0.400 m |
| ADE / FDE | 0.752 / 1.707 m | — |

**We then ablated *why*. The headline result: the reproduced model does not use the
camera images at all.** It is a text-conditioned `speed → trajectory` regressor.
Replace all six views with black or random noise and the predictions are unchanged;
remove the `Current speed` hint and ADE degrades 3.2×.

That means the published trajectory metrics, as reproduced here, are matched by an
**ego-kinematics baseline** — a materially different claim from end-to-end visual
planning. This repo exists to make that measurable, and to provide the tooling to
reproduce, extend, and correct the result.

![Reproduction results](docs/a100-sft/figures/summary_poster.png)

---

## Three findings

### 1. The pipeline reproduces, and the metric convention matters

Matching the official `tools/evaluation/evaluation.py` line-by-line surfaced an
off-by-one in our own first implementation: the ST-P3 cumulative average must
include the t=0.5 s waypoint (`value[:(i+1)*2].mean()`), not exclude it. Fixing this
moved our ST-P3 Avg from a *flattering* 0.549 down to the correct 0.447.

→ [`docs/a100-sft/METRIC_CONVENTION_FIX.md`](docs/a100-sft/METRIC_CONVENTION_FIX.md)

### 2. The reproduced model ignores vision

| Experiment | Result |
|---|---|
| Replace all 6 views with **black** | Predictions unchanged to 0.01–0.4 m |
| Replace all 6 views with **noise** | Predictions unchanged to 0.01–0.4 m |
| Change image resolution (`max_pixels` 262144 → 589824) | Predictions **bit-identical** |
| **Remove** the `Current speed` / `Vehicle` hints (images intact) | ADE 0.597 → **1.903** (3.2× worse) |

The model sources its information from the prompt, not the pixels.

![Camera overlay — green GT, red prediction](docs/a100-sft/figures/qual_gallery_best_median_worst.png)

→ [`docs/08-model-uses-text-not-vision.md`](docs/08-model-uses-text-not-vision.md)

### 3. The upstream data builder silently drops lane headings

`get_lane_heading()` reads `rec['log_token']`, which is `None` on a nuScenes
*sample* record (the field lives on *log*, reachable only via
`sample → scene_token → scene → log_token`). The exception is swallowed, so
**every training and validation sample ends up with `Mission Goal: FORWARD`** —
the model never sees a LEFT or RIGHT goal.

We did **not** fix this in the released checkpoints, so the reproduced model cannot
perform lane changes. It is the clearest single source of remaining headroom.

→ [`docs/a100-sft/RESULTS_ARCHIVE.md`](docs/a100-sft/RESULTS_ARCHIVE.md) §1.2

---

## What this repo is, and is not

**Is** — a complete, runnable reproduction with:
- the data pipeline (19,849 motion-rich nuScenes train samples, per-sample ego-state hints),
- the LoRA SFT recipe (rank 64, 3 epochs, 5×A100, 4 h 38 m, final loss 0.5419),
- a crash-resilient vLLM inference engine (TP=4, incremental JSONL flush, `setsid` detachment),
- the official dual-metric evaluation, re-derived and self-checked,
- 300+ figures and 12 videos generated with **real nuScenes calibration**,
- a three-layer error-attribution framework (axis / speed / failure-mode).

**Is not** — a claim of end-to-end visual planning. The released weights are an
ego-kinematics regressor (Finding 2). The comparison table above is a *reproduction
of the published numbers*, not a demonstration of visual reasoning.

**Caveats that must travel with any comparison** (details in
[`docs/a100-sft/PERFORMANCE_COMPARISON_REPORT.md`](docs/a100-sft/PERFORMANCE_COMPARISON_REPORT.md) §5):

1. GT equivalence against the official `gt_traj.pkl` is **unverified**.
2. **Collision rate was not computed** (paper reports 0.40). L2 being lower while
   collision is unknown leaves open the alternative explanation *"the model predicts
   shorter, hence safer"*. Our signed forward-error bias is ≈ 0 (−0.06 m), which
   argues against it but does not rule it out.
3. Coverage is 500 / 4,416 samples and 15 / 140 scenes; the subset's median speed
   (7.37 m/s) is faster than the full pool (6.33 m/s).
4. The comparison is **directional**, not a strict head-to-head benchmark.

---

## Quick start

```bash
# 0) dependencies
pip install -r requirements.txt
git submodule update --init --recursive      # LLaMA-Factory (Apache-2.0)

# 1) build the training set (needs nuScenes v1.0-trainval)
python dev/build_sft_trainval.py --config configs/sft_full_a100_fulldata.yaml

# 2) train (5× A100-40GB, ~4 h 38 m)
bash dev/train_full_sft_a100.sh

# 3) enrich the val split with the same ego-state hints used in training
python dev/enrich_val_with_hints.py

# 4) infer (500 samples, ~52 min on 4× A100)
bash dev/run_infer_a100.sh

# 5) evaluate with the official ST-P3 / UniAD convention
python dev/eval_official_convention.py

# 6) figures & videos
python dev/viz_cam_indiv.py            # per-sample camera overlays
python dev/make_videos_v4.py           # continuous CAM_FRONT videos
```

A 5-minute smoke test:

```bash
python dev/infer_a100_v8.py --max_samples 5 --out /tmp/test.jsonl --metrics_out /tmp/test.metrics.json
```

Full command reference, environment matrix and troubleshooting:
[`docs/a100-sft/REPRODUCIBILITY.md`](docs/a100-sft/REPRODUCIBILITY.md).

---

## Repository layout

```
fsdrive-reproduction/
├── README.md                     ← this file
├── REPRODUCE.md                  ← quickstart + full walkthrough
├── LICENSE                       ← MIT (our code)
├── NOTICE                        ← attribution & third-party terms
├── CITATION.cff                  ← citation metadata
├── requirements.txt
│
├── dev/                          ← all scripts are ours (see NOTICE)
│   ├── build_sft_trainval.py     ← training-set builder
│   ├── enrich_val_with_hints.py  ← val-side hint reconstruction
│   ├── infer_a100_v8.py          ← vLLM inference engine (crash-resilient)
│   ├── eval_official_convention.py
│   ├── debug_infer_local.py      ← vision-ablation harness
│   ├── viz_*.py                  ← 14 figure scripts
│   └── make_video*.py            ← video generation
│
├── configs/
│   └── sft_full_a100_fulldata.yaml
│
├── docs/
│   ├── a100-sft/                 ← 13 technical reports + 25 figures
│   ├── 07-local-debug-guide.md
│   └── 08-model-uses-text-not-vision.md   ← the vision ablation
│
└── results/a100-sft/
    ├── results_a100_v8.jsonl     ← 500 predictions
    └── results_a100_v8.metrics.json
```

---

## Error analysis

The released model is well characterised along three axes.

**Per-waypoint error** — grows monotonically with the horizon, as expected:

![Per-waypoint L2](docs/a100-sft/figures/metric_per_waypoint_ci.png)

**Axis decomposition** — forward error dominates lateral error by ~4×, and the ratio
decays from 8.5× (0.5 s) to 3.2× (3.0 s):

![Axis decomposition](docs/a100-sft/figures/analysis_axis_per_waypoint.png)

**Speed stratification** — the model is best where the ego-motion signal is
strongest, and degrades at low speed because `can_bus` is instantaneous and cannot
express a planned acceleration:

![Speed buckets](docs/a100-sft/figures/metric_speed_bucket.png)

| Speed (m/s) | n | ADE (m) | FDE (m) |
|---|---|---|---|
| [0, 2) | 39 | 1.10 | 2.81 |
| [2, 5) | 75 | 0.92 | 2.25 |
| [5, 10) | 299 | **0.69** | **1.59** |
| [10, 20) | 87 | 0.79 | **1.45** |

---

## Attribution

This repository is an **independent reproduction**. It contains only our own code,
documentation and results. It does **not** redistribute any upstream code.

| Component | Origin | Terms |
|---|---|---|
| `dev/`, `docs/`, `results/`, `configs/sft_full_a100_fulldata.yaml` | **ours** | MIT (this repo) |
| LLaMA-Factory | [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), via submodule | Apache-2.0 |
| `create_data/`, `tools/`, `MoVQGAN/` | [MIV-XJTU/FSDrive](https://github.com/MIV-XJTU/FSDrive) | **not redistributed** — see [`NOTICE`](NOTICE); clone the upstream repo to obtain them |
| Qwen2-VL-2B-Instruct | Qwen team | Apache-2.0 |
| nuScenes | Motional | non-commercial research licence |

The upstream project `MIV-XJTU/FSDrive` publishes **no licence**, so its code cannot
be redistributed by us; we therefore reference it rather than vendor it. Everything
needed to reproduce our results is either in this repo or obtainable from the
upstream repository.

---

## Citation

If you use the upstream method, please cite the original work:

```bibtex
@inproceedings{zeng2025futuresightdrive,
  title     = {FutureSightDrive: Thinking Visually with Spatio-Temporal CoT for Autonomous Driving},
  author    = {Zeng, Shuang and Chang, Xinyuan and Xie, Mengwei and Liu, Xinran and
               Bai, Yifan and Pan, Zheng and Xu, Mu and Wei, Xing and Guo, Ning},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

Please cite this reproduction if you build on the pipeline, the evaluation
convention, or the vision-ablation methodology.

---

## Citation of the data

nuScenes samples are redistributed under the terms of the
[Motional license agreement](https://www.nuscenes.org/terms-of-use).

---

## Status

| Item | State |
|---|---|
| Training pipeline | ✅ reproducible end-to-end |
| Inference engine | ✅ crash-resilient, 500/500 parsed |
| Evaluation (ST-P3 / UniAD) | ✅ aligned with official convention |
| Collision rate | ⬜ not implemented — see caveat 2 above |
| GT equivalence check vs `gt_traj.pkl` | ⬜ pending |
| Full 4,416-sample evaluation | ⬜ pending |
| Vision-dependent variant (conditional speed-drop training) | 🚧 planned |
