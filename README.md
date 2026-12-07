# FSDrive End-to-End VLA Planning, Chassis Control & Interactive Showcase Platform

> An independent reproduction and full-stack engineering extension of **FutureSightDrive** *(NeurIPS 2025 Spotlight)* — unifying **6-camera VLA planning**, **visual-grounding ablation & repair**, **calibrated `CAM_FRONT` 3D road-carpet projection**, **2D bicycle MPC + CAN chassis control**, and an **offline interactive HTTP driving cockpit (12 single-frame scenarios + 12 continuous driving videos / 409 frames)**.
>
> Upstream paper: *FutureSightDrive: Thinking Visually with Spatio-Temporal CoT for Autonomous Driving* — Zeng et al., Amap/Alibaba + Xi'an Jiaotong University + DAMO Academy.  
> Upstream code: [`MIV-XJTU/FSDrive`](https://github.com/MIV-XJTU/FSDrive) · [arXiv:2505.17685](https://arxiv.org/abs/2505.17685) · [project page](https://miv-xjtu.github.io/FSDrive.github.io)

<p align="center">
  <img src="docs/a100-sft/figures/demo_continuous_vla_driving.gif" alt="FSDrive Continuous VLA Driving Demo (Day Left Curve + Night S-Curve)" width="96%" />
  <br/>
  <em>▲ Live continuous inference demo (<code>adapter_p4_visual_grounded</code>): Singapore One-North daytime left curve &amp; Holland Village low-light night S-curve — calibrated <code>CAM_FRONT</code> 1.8 m 3D road carpet + synchronized BEV + 2D bicycle MPC &amp; real-time steering/CAN telemetry (100% <code>0.4g</code> safety envelope pass).</em>
</p>

---

## 🖥️ Live Platform Screenshots (Zero-CDN Local HTTP Cockpit)

### 1. DriveScape Studio Single-Frame Cockpit (12 Curated Scenarios + 6-Cam Upload + UN R79 / ISO 15622 Compliance Panel + 22-Term Hover Glossary)

![DriveScape Studio Single-Frame Cockpit: 6-Cam Surround, BEV + Calibrated 3D Road Corridor, Confidence & Coordinates, Chassis Control/CAN & UN R79/ISO 15622 Physical Envelope Checks](docs/a100-sft/figures/platform_single_cockpit.png)

### 2. 12 Continuous Driving Video Sequences (409 Frames · Day & Night Multi-City Playback + Live GPU Streaming)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/a100-sft/figures/platform_continuous_video_day.png" alt="Daytime Continuous Video Inference" />
      <br/><sub><b>Daytime Continuous Sequence (<code>seq_01</code> Singapore One-North · 34 frames)</b><br/>Calibrated 3D road carpet + BEV + steering cockpit + 6-cam strip + clickable telemetry chart</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/a100-sft/figures/platform_continuous_video_night.png" alt="Nighttime Low-Light Continuous Video Inference" />
      <br/><sub><b>Nighttime Low-Light Sequence (<code>seq_10</code> Holland Village · 34 frames)</b><br/>100% <code>0.4g</code> safety pass rate with smooth trajectory tracking under low-light glare</sub>
    </td>
  </tr>
</table>

---

## 🚀 Flagship Deliverable: Interactive End-to-End VLA & Control Platform

Beyond reproducing and auditing the offline benchmark, this repository ships a **production-style, zero-CDN local HTTP driving cockpit** (`aiohttp` + HTML5 Canvas) that closes the full loop from raw 6-camera perception to safety-checked chassis CAN frames on a single GPU:

```mermaid
flowchart LR
    A["Stage 1 · Multimodal Input<br/>6-Cam Surround + Ego Kinematics"] --> B["Stage 2 · VLA Inference<br/>Qwen2-VL-2B + 73.86M LoRA<br/>Prefill Top-5 Logits + 69-tok Decode"]
    B --> C["Stage 3 · Trajectory & 3D Projection<br/>(6,2) Ego Waypoints + BEV<br/>Calibrated CAM_FRONT 3D Road Carpet"]
    C --> D["Stage 4 · Downstream Chassis Control<br/>20Hz CubicSpline + Pure Pursuit<br/>2D Bicycle MPC + 0.4g Safety → CAN"]
    D --> E["HTTP Driving Cockpit (Port 8791)<br/>12 Curated Cases · 12 Videos (409 frames)<br/>Live GPU Streaming · Custom 6-Cam Upload"]
```

### Core Platform Modules

| Module | Files | Highlights |
|---|---|---|
| **1. Unified 4-Stage Planner, Controller & ISO/UN Audit** | [`dev/infer_and_control.py`](dev/infer_and_control.py) | Reusable `FSDriveEndToEndPlanner` with hot-swappable adapters + `compute_compliance_audit()` **6-item objective physical dynamics & comfort audit** anchored to `UN R79 / ISO 11270 / ISO 15622` (zero subjective scoring, transparent open-loop boundary disclaimer); outputs `(6,2)` waypoints, Pure Pursuit, kinematic MPC (`3.3 mm` tracking residual), and CAN frames |
| **2. Calibrated `CAM_FRONT` 3D Road-Corridor Projection** | [`dev/infer_and_control.py`](dev/infer_and_control.py)<br>[`dev/web_static/index.html`](dev/web_static/index.html) | Uses true per-sample camera intrinsics `K` and extrinsics `R/t` across all 4,416 val frames to project a perspective-accurate **1.8 m vehicle-width glowing road corridor**, smoothed planning path, MPC execution curve, lookahead target, and timed waypoint markers (`0.5s–3.0s`) side-by-side with BEV |
| **3. Streamlined DriveScape Studio UI + 22-Term Hover Glossary** | [`dev/web_demo_server.py`](dev/web_demo_server.py)<br>[`dev/web_static/index.html`](dev/web_static/index.html) | Clean commercial-ready UI (`DriveScape Studio`) with intuitive surface labels backed by a **22-entry frosted-glass hover glossary** for full mathematical & regulatory specs; includes 12 curated scenarios, custom 6-camera upload, counterfactual speed editing, and a collapsible `Advanced Diagnostics & SOTIF Degradation` drawer |
| **4. 12 Continuous Driving Video Sequences (409 Frames)** | [`dev/web_demo_server.py`](dev/web_demo_server.py)<br>[`dev/web_static/index.html`](dev/web_static/index.html) | 12 continuous 2 Hz driving sequences (33–35 frames / ~17 s each, including 3 night sequences) with synchronized 3D road-corridor playback, BEV radar, animated steering/throttle/brake cockpit, **per-frame UN R79 / ISO 15622 compliance strip**, 6-camera strip, clickable telemetry chart, and **live per-frame GPU streaming inference** |

### Selected Continuous Driving Video Results (12 Sequences Total)

| Sequence | Driving Maneuver | Region & Lighting | Frames | P4 Mean ADE | `0.4g` Safety Pass |
|---|---|---|---:|---:|---:|
| `seq_01` | Singapore One-North continuous left curve (incl. `#35`) | Singapore · Day | 34 | `0.811 m` | **100.0%** |
| `seq_04` | Boston Seaport urban right turn | Boston · Day | 33 | `1.123 m` | **100.0%** |
| `seq_06` | Boston arterial steady cruise (`9.4–10.4 m/s`) | Boston · Day | 34 | **`0.382 m`** | **100.0%** |
| `seq_08` | Queenstown expressway benchmark (`11.6–13.0 m/s`) | Singapore · Day | 34 | **`0.248 m`** | **100.0%** |
| `seq_10` | Holland Village low-light S-curve | Singapore · Night | 34 | `0.940 m` | **100.0%** |
| `seq_12` | Holland Village night high-speed cruise (`9.9–12.4 m/s`) | Singapore · Night | 35 | **`0.498 m`** | **100.0%** |

### One-Command Launch & REST API

```bash
# Start the local HTTP driving cockpit (loads adapter_p4_visual_grounded on port 8791)
bash dev/start_web_demo.sh start
bash dev/start_web_demo.sh status

# Run single-sample end-to-end inference + 3D projection + MPC/CAN control via CLI
python3 dev/infer_and_control.py --index 35 --adapter p4
```

Key endpoints: `GET /` (cockpit UI), `GET /api/health`, `GET /api/samples` (12 presets), `GET /api/videos` (12 sequences), `GET /api/video/{video_id}?adapter=p4`, `POST /api/infer` (JSON or 6-camera multipart upload), `POST /api/compare_grounding`.

---

## TL;DR — Reproduction & Vision-Ablation Study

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
| End-to-end inference, MPC/CAN control & HTTP showcase | ✅ done — see [Flagship Deliverable](#-flagship-deliverable-interactive-end-to-end-vla--control-platform) at top |
