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
**comparable to the published numbers**:

| Metric (500 nuScenes val samples, official `gt_traj.pkl`) | This repo | Paper |
|---|---|---|
| ST-P3 Avg L2 | **0.487 m** | 0.530 m |
| UniAD Avg L2 | 0.980 m | **0.960 m** |
| ST-P3 L2 @ 1s | **0.209 m** | 0.280 m |
| UniAD L2 @ 1s | **0.292 m** | 0.400 m |
| Collision rate — ST-P3 / UniAD (Avg) | 0.07% / 0.80% | 0.17% / 0.40% |

Of the eight horizon-resolved comparisons, **five are below the paper and three above**:
ST-P3 Avg is 8.1% below, UniAD Avg 2.1% above, and the near horizon (1 s) is 25–27% below
while the 3 s horizon is behind by 1.1% (ST-P3) and 13.0% (UniAD).

> **Numbers you may have seen elsewhere.** An earlier version of this README reported
> ST-P3 0.447 / UniAD 0.915. Those were computed against *our own reconstructed* GT
> rather than the official `gt_traj.pkl` — the ~9% difference between the two is a GT
> source difference, not a metric-convention one. We now quote the official-GT numbers
> everywhere and quantify the gap in
> [`docs/a100-sft/GT_EQUIVALENCE_CHECK.md`](docs/a100-sft/GT_EQUIVALENCE_CHECK.md).

**We then ablated *why*. The headline result: the reproduced model does not use the
camera images at all.** It is a text-conditioned `speed → trajectory` regressor.
Swap a sample's six views for a *different real scene's* six views and the prediction
moves by the same amount (median 3 cm) as replacing them with pure black — statistically
indistinguishable. Remove the `Current speed` hint and the model collapses to a single
constant trajectory, again bit-identical under a scene swap.

That means the published trajectory metrics, as reproduced here, are matched by an
**ego-kinematics baseline** — a materially different claim from end-to-end visual
planning. This repo exists to make that measurable, and to provide the tooling to
reproduce, extend, and correct the result.

![Reproduction results](docs/a100-sft/figures/summary_poster.png)

---

## Four findings

### 1. The pipeline reproduces, and the metric convention matters

Matching the official `tools/evaluation/evaluation.py` line-by-line surfaced an
off-by-one in our own first implementation: the ST-P3 cumulative average must
include the t=0.5 s waypoint (`value[:(i+1)*2].mean()`), not exclude it. Fixing this
moved our ST-P3 Avg from a *flattering* 0.549 down to the correct 0.447 (0.487 under
the official GT).

We then found the second, larger confound: our first metric implementation scored
against **our own reconstructed GT**, not the official `gt_traj.pkl`. Running the
official pipeline (`tools/match.py` → `tools/evaluation/evaluation.py`) end-to-end on
the same 500 predictions — now including the collision rate — gives the numbers in
the table above. Both GTs are in the same frame and time-aligned (per-point
difference: 0.037 m forward, 0.079 m lateral), so the metrics are trustworthy; but the
~9% gap is real and belongs in any comparison.

→ [`docs/a100-sft/METRIC_CONVENTION_FIX.md`](docs/a100-sft/METRIC_CONVENTION_FIX.md) ·
[`docs/a100-sft/GT_EQUIVALENCE_CHECK.md`](docs/a100-sft/GT_EQUIVALENCE_CHECK.md)

### 2. The reproduced model ignores vision

The decisive control is a **cross-sample swap**: replace a sample's six images with
another real scene's six images, slot by slot (camera semantics and image statistics
stay realistic), and leave the text hints untouched. Black and noise cannot answer
this, because they destroy the pixel content *and* the low-order statistics at once.

| Experiment (50 samples, speed ≥ 1 m/s) | ADE (m) | Δ vs baseline (median) |
|---|---|---|
| Baseline (real images + full hints) | **0.754** | — |
| All 6 views **black** | 0.766 | 0.030 m |
| All 6 views **noise** | 0.756 | 0.028 m |
| **Camera order reversed** | 0.755 | 0.020 m |
| **Real images from a different scene** | 0.743 | **0.030 m** |
| **Hints zeroed** (images intact) | 11.03 | mode collapse → a single all-zero output |
| **Hints zeroed + different scene** | 11.03 | **bit-identical to the row above** |

Two things follow:

- Swapping in a completely different real scene perturbs the output by the **same amount
  as replacing the image with pure black** (paired t-test p = 0.08, Wilcoxon p = 0.30).
  If the model were reading the scene, real-but-wrong content would have to behave
  differently from no content at all. It does not.
- With the hints removed, the model's output collapses to one constant trajectory and is
  **bit-identical** whether the images are the original scene or a different one. When the
  model actually needs information from outside the text, the images supply exactly zero.

The earlier 3.2× figure came from *deleting* the hint lines (an out-of-distribution
prompt); *zeroing* them (a legal "stand still" state) instead triggers mode collapse —
the same collapse that produced the original 62 %-identical v6 predictions.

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

### 4. What the collision rate adds

The paper's FSDrive row reports collision rates of **0.17% (ST-P3)** and **0.40% (UniAD)**.
Ours are **0.07%** and **0.80%** — i.e. *lower* under ST-P3 and *twice as high* under UniAD.

That cuts against the "the model just brakes to look safe" story (a pure kinematics
extrapolator does not brake), but it also shows something uncomfortable: **the collision
metric is not very discriminative between models that do and do not use vision.** A model
that never looks at the road still scores 0.07% under ST-P3, *better* than the paper's
end-to-end visual planner. And the same metric flips sign between the two conventions
(−57% relative under ST-P3, +100% under UniAD) — an effect of the same magnitude as the
question we are trying to answer.

Read the L2 and collision numbers together: **low L2 with an unverified collision rate
does not establish that a trajectory is safe.**

### Known limitations of this reproduction

- The vision ablation covers 50 samples at speed ≥ 1 m/s with greedy decoding; the
  residual image contribution is a median of 3 cm, so a much smaller genuine visual
  effect could hide inside it. The cross-scene swap control rules out *scene content*,
  not a vanishingly small low-order effect.
- The collision rate was computed with an equivalent local implementation of
  `skimage.draw.polygon` / `pytorch_lightning.Metric` (neither package is installed on
  this machine), so it is an **approximation**; the L2 numbers come from the official
  evaluator itself.
- Coverage is 500 / 4,416 samples and 4 nuScenes logs (of 18 in the whole val pool); no full-val evaluation, no
  confidence intervals across resampled subsets.

---

## What this repo is, and is not

**Is** — a complete, runnable reproduction with:
- the data pipeline (19,849 motion-rich nuScenes train samples — of which 19,840/epoch
  were actually consumed by the trainer; per-sample ego-state hints),
- the LoRA SFT recipe (rank 64 → 73.86 M trainable params, 3 epochs, 5×A100, 4 h 38 m,
  final loss 0.5419),
- a crash-resilient vLLM inference engine (TP=4, incremental JSONL flush, `setsid` detachment),
- the official dual-metric evaluation, re-derived, self-checked, **and run end-to-end
  through the upstream evaluator** (including the collision rate),
- 225 figures and 31 videos generated with **real nuScenes calibration**,
- a three-layer error-attribution framework (axis / speed / failure-mode).

**Is not** — a claim of end-to-end visual planning. The released weights are an
ego-kinematics regressor (Finding 2). The comparison table above is a *reproduction
of the published numbers*, not a demonstration of visual reasoning.

**Caveats that must travel with any comparison** (details in
[`docs/a100-sft/PERFORMANCE_COMPARISON_REPORT.md`](docs/a100-sft/PERFORMANCE_COMPARISON_REPORT.md) §5):

1. GT equivalence against the official `gt_traj.pkl` has now been **checked and
   quantified**: same frame, same time alignment, per-point difference 0.037 m forward /
   0.079 m lateral. All headline numbers use the official GT.
2. **Collision rate is now computed** (paper reports 0.40): ST-P3 0.07%, UniAD 0.80%.
   The L2 advantage therefore cannot be explained away as "the model predicts shorter,
   hence safer" — the model is not braking. *Caveat: the collision number was produced
   by an equivalent local implementation of `skimage.draw.polygon` /
   `pytorch_lightning.Metric` (this machine has neither installed); the L2 numbers come
   from the official evaluator itself and are unaffected.*
3. Coverage is 500 / 4,416 samples and 4 nuScenes logs (of 18 in the whole val pool); the subset's median speed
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

# 5b) evaluate through the OFFICIAL pipeline (official GT + collision rate)
python dev/recompute_official_metrics.py
python dev/diagnose_gt_equivalence.py  # official GT vs our reconstructed GT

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
│   ├── env.sh                    ← every path/host constant lives here
│   ├── build_sft_trainval.py     ← training-set builder
│   ├── enrich_val_with_hints.py  ← val-side hint reconstruction
│   ├── infer_a100_v8.py          ← vLLM inference engine (crash-resilient)
│   ├── eval_official_convention.py    ← our re-implementation of the metric
│   ├── recompute_official_metrics.py  ← drives the official evaluator (L2 + collision)
│   ├── diagnose_gt_equivalence.py     ← official GT vs our reconstructed GT
│   ├── debug_infer_local.py      ← vision-ablation harness
│   ├── viz_*.py                  ← 9 figure scripts
│   └── make_video*.py            ← 3 video scripts
│
├── configs/
│   └── sft_full_a100_fulldata.yaml
│
├── docs/
│   ├── a100-sft/                 ← 14 technical reports + 25 figures
│   │   └── GT_EQUIVALENCE_CHECK.md   ← the GT audit behind the headline numbers
│   ├── 07-local-debug-guide.md
│   └── 08-model-uses-text-not-vision.md   ← the vision ablation
│
└── results/a100-sft/
    ├── results_a100_v8.jsonl     ← 500 predictions
    ├── results_a100_v8.metrics.json
    ├── metrics_official_convention.json  ← official pipeline (L2 + collision)
    └── gt_equivalence.json              ← GT audit numbers
```

---

## Error analysis

The released model is well characterised along three axes.

> The figures and tables below are computed against **our reconstructed GT**
> (per-waypoint L2, speed buckets). Under the official `gt_traj.pkl` the same
> quantities are ≈ 8% larger (ADE 0.809 vs 0.752, FDE 1.808 vs 1.707) — the shape of
> the error profile is unchanged. See
> [`docs/a100-sft/GT_EQUIVALENCE_CHECK.md`](docs/a100-sft/GT_EQUIVALENCE_CHECK.md).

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
| Evaluation (ST-P3 / UniAD) | ✅ aligned with official convention **and** official GT |
| Collision rate | ✅ computed (0.07% / 0.80%) — local-approximation caveat above |
| GT equivalence check vs `gt_traj.pkl` | ✅ done, quantified in `GT_EQUIVALENCE_CHECK.md` |
| Full 4,416-sample evaluation | ✅ done (`adapter_fulldata` & `adapter_p4_visual_grounded`, ST-P3 `0.52 m`, Col `0.16%`) |
| Vision-dependent variant (conditional speed-drop training) | ✅ done (`adapter_p4_visual_grounded`, swap sensitivity `17.5×` on sample `#35`) |
| End-to-end inference, MPC/CAN control & HTTP showcase | ✅ done (`dev/infer_and_control.py`, `dev/web_demo_server.py`, `dev/web_static/index.html`, `dev/start_web_demo.sh`) |

---

## End-to-End Inference, Downstream Control & Local HTTP Showcase

Beyond offline metrics, `dev/` includes a self-contained four-stage inference-to-control pipeline and an offline local HTTP cockpit:

- **`dev/infer_and_control.py`**: Reusable `FSDriveEndToEndPlanner` (Stage 1 multimodal prompt & processor → Stage 2 Qwen2-VL-2B + LoRA merged decoding & Prefill Top-5 logits → Stage 3 `(6, 2)` trajectory parsing & calibrated nuScenes `CAM_FRONT` 3D road-carpet projection → Stage 4 20 Hz `CubicSpline`, adaptive-lookahead Pure Pursuit, 2D kinematic bicycle MPC, `0.4g` lateral acceleration check, and CAN frame output).
- **`dev/web_demo_server.py` + `dev/web_static/index.html`**: Local `aiohttp` showcase featuring 12 curated single-frame scenarios (day/night, Singapore & Boston), custom 6-camera image upload, synchronized BEV + `CAM_FRONT` 3D road-carpet overlay, live `P4 vs Fulldata` scene-swap ablation, and 12 continuous driving video sequences (409 frames total, with both instant playback and live per-frame GPU streaming).
- **Quick start**:
  ```bash
  python3 dev/infer_and_control.py --index 35 --adapter p4
  bash dev/start_web_demo.sh start
  ```
