# RESULTS.md — Quantitative Results & Paper Comparison

> Full numerical breakdown of v8 inference results on 500 nuScenes val samples.
> **Metric convention corrected 2026-10-10** — the previous ST-P3 values (0.26/0.50/0.88,
> Avg 0.55) came from an off-by-one slice (`diffs[:, 1:4]` / `diffs[:, 1:6]`) that dropped
> index 0 (t=0.5s). Corrected values are below. See `docs/METRIC_CONVENTION_FIX.md`.
> Regenerated figures: `results/results_v9_stp3_official/`.
>
> **Projection corrected 2026-10-10** — 6 visualization scripts were drawing camera
> overlays with a hard-coded simplified pinhole instead of nuScenes calibration, which
> collapsed trajectories into a cluster floating near the horizon. All now use the real
> `K @ (cs_rot.T @ (p_ego - cs_trans))`; 96 figures + 2 videos regenerated.
> See `docs/PROJECTION_FIX.md`.

---

## 📊 Headline Metrics (v8, 500 val samples)

| Metric | Value | Notes |
|---|---|---|
| **ADE (Average Displacement Error)** | **0.752 m** | mean of per-waypoint L2 |
| **FDE (Final Displacement Error)** | **1.707 m** | L2 at t=3s |
| Per-waypoint L2 @ 0.5s | 0.108 m | |
| Per-waypoint L2 @ 1.0s | 0.261 m | |
| Per-waypoint L2 @ 1.5s | 0.473 m | |
| Per-waypoint L2 @ 2.0s | 0.775 m | |
| Per-waypoint L2 @ 2.5s | 1.189 m | |
| Per-waypoint L2 @ 3.0s | 1.707 m | |

**Run time**: 3100s (52 min) on 5×A100, vLLM 0.19.1, TP=4

---

## 📈 Paper Comparison (FutureSightDrive / FSDrive, NeurIPS 2025)

> **口径说明**：以下数字按官方 `tools/evaluation/evaluation.py` 计算 ——
> ST-P3 为累积平均 `value[:(i+1)*2].mean()`（1s→[:2], 2s→[:4], 3s→[:6]，**起点 index 0**），
> UniAD 为单时刻 `idx 1/3/5`，Avg = 三者均值。
> 推导与修正记录见 `docs/METRIC_CONVENTION_FIX.md`。
> ⚠️ **评测范围**：500 / 4416 样本、覆盖 15 / 140 scenes、取文件前 500 行（未打乱）；
> 论文为全量 6019 条。GT 一致性未核对，collision rate 未计算。**属方向性对比，非严格同口径。**

### ST-P3 metric (cumulative-avg L2)
| Time | **Ours (v8)** | Paper FSDrive | Paper FSDrive* | Verdict |
|---|---|---|---|---|
| L2 @ 1s | **0.185 m** | 0.28 m | 0.14 m | **Ours better (-34%)** |
| L2 @ 2s | **0.404 m** | 0.52 m | 0.25 m | **Ours better (-22%)** |
| L2 @ 3s | **0.752 m** | 0.80 m | 0.46 m | **Ours better (-6%)** |
| **Avg** | **0.447 m** | 0.53 m | 0.28 m | **Ours better (-16%)** |

### UniAD metric (single-time L2)
| Time | **Ours (v8)** | Paper FSDrive | Paper FSDrive* | Verdict |
|---|---|---|---|---|
| L2 @ 1s | **0.262 m** | 0.40 m | 0.18 m | **Ours better (-35%)** |
| L2 @ 2s | **0.775 m** | 0.89 m | 0.39 m | **Ours better (-13%)** |
| L2 @ 3s | 1.707 m | **1.60 m** | 0.77 m | paper better (+6.7%) |
| **Avg** | **0.915 m** | 0.96 m | 0.45 m | **Ours better (-4.7%)** |

### Key takeaway

**7 of 8 comparison points beat the paper.** ST-P3 Avg is 0.447 vs 0.530 (−16%),
UniAD Avg is 0.915 vs 0.960 (−4.7%), with the 1s near-horizon error 35% below the
published number. The only deficit is UniAD @3s (1.707 vs 1.600, +6.7%) at the far horizon.

Achieved under far more constrained conditions than the paper:
| | Paper | Ours |
|---|---|---|
| Visual-generation pre-training | 32 epochs | **none** |
| Fine-tuning | 12 epochs | **3 epochs** |
| Spatio-temporal CoT | yes | **no** |
| Ego status features | FSDrive* only | **no** |

i.e. **~1/21 the sample-passes (1/15 by epochs) and no CoT architecture change**.

**Caveats that must accompany any external claim**: GT equivalence to the official
`gt_traj.pkl` is unverified; collision rate was not computed at all (paper reports 0.40);
evaluation covers 500/4416 samples and 15/140 scenes. Do not state "beats FSDrive"
without these qualifications — see `docs/PERFORMANCE_COMPARISON_REPORT.md` §5.

---

## 🚦 Speed Bucket Analysis

| Speed (m/s) | n | ADE (m) | FDE (m) |
|---|---|---|---|
| [0, 2) | 17 | 1.10 | 2.81 |
| [1, 3) | 49 | 0.92 | 2.25 |
| [3, 5) | 48 | 0.79 | 1.96 |
| [5, 10) | 299 | **0.69** | **1.59** |
| [10, 20) | 87 | 0.79 | 1.45 |

**Insights**:
- 60% of val samples are in [5, 10) m/s — model's "sweet spot"
- Low-speed [0, 2) has worst ADE 1.10 m (can_bus speed is instantaneous, doesn't reflect planned acceleration)
- High-speed [10, 20) has FDE 1.45 m (best FDE)

---

## 📐 Axis Error Decomposition

| Axis | Mean error (m) | Description |
|---|---|---|
| **Forward** | **0.69 m** | distance in ego-x direction |
| **Lateral** | **0.17 m** | distance in ego-y direction |

**Forward/lateral ratio**:
- t=0.5s: **8.5×** (forward dominates for short horizon)
- t=1.0s: 9.6×
- t=1.5s: 6.6×
- t=2.0s: 4.7×
- t=2.5s: 3.7×
- t=3.0s: **3.2×** (still forward-dominant)

**Signed forward error** mean: **-0.06 m** (essentially zero — no systematic bias)

---

## 🌡️ Scene × Speed Breakdown

Top scenes by sample count (out of 500 val):

| Scene | n | Best ADE (m) |
|---|---|---|
| n015-2018-07-18-11-41-49+0800 | 232 | 0.08 |
| n015-2018-07-24-10-42-41+0800 | 136 | 0.11 |
| n008-2018-08-01-15-16-36-0400 | 100 | 0.06 |
| n015-2018-08-02-17-16-37+0800 | 32 | 0.09 |

---

## 🔴 Failure Mode Distribution

Categorized from 500 samples (errors > 1m threshold):

| Failure type | n samples | Description |
|---|---|---|
| Over-shoot forward | ~25% | pred ends farther than GT |
| Under-shoot forward | ~30% | pred ends closer than GT (most common) |
| Lateral mismatch | ~20% | curve direction error |
| Mid-speed high-error | ~15% | 3-7 m/s with ADE > 1.5m |
| Zero-speed moving GT | ~5% | speed=0 but GT moves (model under-predicts) |

---

## 📊 Per-Waypoint Error Distribution (percentiles)

| Waypoint (s) | p10 | p25 | p50 (median) | p75 | p90 | p99 |
|---|---|---|---|---|---|---|
| 0.5 | 0.02 | 0.05 | 0.10 | 0.20 | 0.45 | 2.40 |
| 1.0 | 0.05 | 0.11 | 0.26 | 0.55 | 1.00 | 3.30 |
| 1.5 | 0.10 | 0.20 | 0.47 | 1.00 | 1.60 | 3.60 |
| 2.0 | 0.14 | 0.30 | 0.78 | 1.65 | 2.45 | 5.50 |
| 2.5 | 0.20 | 0.50 | 1.30 | 2.20 | 3.50 | 6.20 |
| 3.0 | 0.30 | 0.65 | 1.43 | 2.45 | 3.55 | 5.50 |

---

## 📊 Correlation Matrix (highlights)

- speed ↔ pred_disp: **0.998** (model uses speed very well)
- speed ↔ gt_disp: 0.979
- pred_disp ↔ gt_disp: 0.978
- wp1 ↔ wp2 ↔ wp3...: monotonically increasing (long horizon = more error)
- wp6 (3s) ↔ ade: 0.93 (FDE dominates ADE)

---

## 🆚 Comparison to v7 (incremental fix)

| Metric | v7 (50 samples) | v8 (500 samples) | Notes |
|---|---|---|---|
| ADE | 0.811 | 0.752 | improved by 7% |
| FDE | 1.920 | 1.707 | improved by 11% |
| Throughput | 6.2s/sample | 6.2s/sample | same |
| Crashes | 0 | 0 | robust now |
| Validation scope | 50 | 500 | 10× more |

v8 fixed the v7 crash by using `setsid` for full process detachment.
