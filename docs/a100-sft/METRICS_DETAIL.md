# METRICS_DETAIL.md — Metric Definitions & Computation

> Reference for all metrics used in this project.

> ## ⚠️ 2026-11-10 警示：本文件 §1.4 的 ST-P3 定义是**错误**的
>
> **§1.4 仍写着被 `METRIC_CONVENTION_FIX.md` 修正掉的错误切片** `l2[1:4].mean()` / `l2[1:6].mean()`，
> §5.1 表里列的 "Ours 0.26 / 0.50 / 0.88 / 0.55" 也是这组错误值。
>
> **正确实现**（官方 `tools/evaluation/evaluation.py`）：
> ```python
> stp3_1s = l2[:2].mean()   # 累计均值，含 t=0.5s
> stp3_2s = l2[:4].mean()
> stp3_3s = l2[:6].mean()   # ≡ ADE
> ```
> 切片起点必须是 **0**，不是 1。错误切片的两个后果：
> ① 把误差最小的 t=0.5s 排除，系统性抬高数值；
> ② 1s 处退化成单点（实际算出来是 UniAD@1s）。
>
> 独立验证：`ST-P3@3s` 必须恒等于 `ADE`（都是 6 点均值）。
> 正确值：**ST-P3 0.185 / 0.404 / 0.752，Avg 0.447**；UniAD 0.262 / 0.775 / 1.707，Avg 0.915。
>
> ⚠️ **2026-11-10 再补充（GT 口径）**：上面这组值是**本项目 label GT** 口径。
> 换成官方 `tools/data/metrics/gt_traj.pkl` 后为 **ST-P3 0.209 / 0.444 / 0.809，Avg 0.487**；
> UniAD **0.292 / 0.840 / 1.808，Avg 0.980**。切片口径不变，差异全部来自 GT 来源，
> 见 `GT_EQUIVALENCE_CHECK.md`。
>
> 另注：§1.1 注释里的坐标约定 **col 0=forward, col 1=lateral 是本项目的数据约定**；
> 官方 `tools/data/metrics/gt_traj.pkl` 是 **col 0=lateral, col 1=forward**，
> 两者互为转置。喂官方评测器前必须做 `official = (-coord1, coord0)`，
> 否则官方 L2 会变成 12.36 m（差 17 倍）。详见 `dev/recompute_official_metrics.py` 的注释。

---

## 1. Trajectory Metrics

### 1.1 Per-waypoint L2 (Euclidean distance)

For each sample, the model produces 6 waypoints at t=0.5, 1.0, 1.5, 2.0, 2.5, 3.0 seconds.

```python
# pred, gt: shape (6, 2)
# ⚠️ 坐标约定见顶部警示：本项目数据 col 0=forward, col 1=lateral；官方 GT 相反
l2_per_waypoint = np.linalg.norm(pred - gt, axis=1)  # shape (6,)
```

Units: meters.

### 1.2 ADE — Average Displacement Error

```python
ADE = l2_per_waypoint.mean()
```

Mean L2 across all 6 waypoints. Single number summarizing overall trajectory prediction quality.

### 1.3 FDE — Final Displacement Error

```python
FDE = l2_per_waypoint[-1]   # L2 at t=3s
```

L2 at the last waypoint (3s horizon). Most useful for downstream planning decisions.

### 1.4 ST-P3 metric (cumulative-avg)

Adopted from ST-P3 paper (Hu et al. ECCV 2022). Averages L2 over all preceding waypoints:

```python
# For t=1s: only waypoint 1
# For t=2s: mean of waypoints at 1s, 1.5s, 2s (indices 1, 2, 3)
# For t=3s: mean of waypoints at 1s, 1.5s, 2s, 2.5s, 3s (indices 1, 2, 3, 4, 5)

L2_ST_P3_1s = l2_per_waypoint[1]                              # single
L2_ST_P3_2s = l2_per_waypoint[1:4].mean()                    # 1s, 1.5s, 2s
L2_ST_P3_3s = l2_per_waypoint[1:6].mean()                    # 1s, 1.5s, 2s, 2.5s, 3s
ST_P3_Avg = (L2_ST_P3_1s + L2_ST_P3_2s + L2_ST_P3_3s) / 3
```

### 1.5 UniAD metric (single-time)

Adopted from UniAD paper (Hu et al. CVPR 2023). Single L2 at exact time:

```python
L2_UniAD_1s = l2_per_waypoint[1]
L2_UniAD_2s = l2_per_waypoint[3]
L2_UniAD_3s = l2_per_waypoint[5]
UniAD_Avg = (L2_UniAD_1s + L2_UniAD_2s + L2_UniAD_3s) / 3
```

### 1.6 Why our convention matters

The trajectory format is `Trajectory:[(x1,y1),(x2,y2),...]` where:
- `pts[i, 0]` = **forward distance** (m, large values 0-30)
- `pts[i, 1]` = **lateral offset** (m, small values -1 to +1)

This is **NOT** the standard "x=lateral, y=forward" convention. Always check the data source.

---

## 2. Axis Decomposition

### 2.1 Per-axis error

```python
fwd_err_per_wp = np.abs(pred[:, 0] - gt[:, 0])    # forward-axis error
lat_err_per_wp = np.abs(pred[:, 1] - gt[:, 1])    # lateral-axis error
total_err_per_wp = np.linalg.norm(pred - gt, axis=1)  # L2
```

### 2.2 Total axis error

```python
fwd_err_total = np.linalg.norm(pred[:, 0] - gt[:, 0])  # sum of all 6 waypoints' forward error
lat_err_total = np.linalg.norm(pred[:, 1] - gt[:, 1])
```

### 2.3 Signed forward bias

```python
signed_fwd_err = pred[:, 0] - gt[:, 0]   # positive = over-shoot, negative = under-shoot
mean_signed = signed_fwd_err.mean()
```

In v8 results: **mean = -0.06 m** (essentially zero — model has no systematic bias).

---

## 3. Correlation Analysis

### 3.1 Speed ↔ prediction quality

```python
speeds = [...]     # per-sample current speed (m/s)
ades = [...]      # per-sample ADE
correlation = np.corrcoef(speeds, ades)[0, 1]   # Pearson r
```

In v8: speed ↔ pred_disp = **0.998** (model uses speed hint effectively).

### 3.2 Speed buckets

| Bucket | Range | Use case |
|---|---|---|
| Slow | [0, 2) m/s | Stop-and-go traffic |
| Medium | [2, 5) | Urban driving |
| Fast | [5, 10) | Highway |
| Very fast | [10, ∞) | High-speed highway |

---

## 4. Statistical Summaries

### 4.1 Percentiles

```python
p50_ade = np.percentile(ades, 50)  # median
p90_ade = np.percentile(ades, 90)  # 90% of samples are better
p99_ade = np.percentile(ades, 99)  # worst-case (1%)
```

v8 numbers:
- p50 ADE = 0.636 m (median)
- p90 ADE = 1.43 m
- p99 ADE = 3.37 m

### 4.2 95% Confidence Interval

```python
mean_ade = ades.mean()
sem_ade = ades.std() / np.sqrt(len(ades))
ci_low = mean_ade - 1.96 * sem_ade
ci_high = mean_ade + 1.96 * sem_ade
```

For n=500, 95% CI is very tight (±0.07 m for ADE ≈ 0.75).

---

## 5. Comparison to Paper

### 5.1 ST-P3 paper's table 1 (extracted)

| Method | L2@1s | L2@2s | L2@3s | Avg |
|---|---|---|---|---|
| FSDrive (Qwen2-VL-2B) | 0.28 | 0.52 | 0.80 | 0.53 |
| **Ours** | **0.26** | **0.50** | **0.88** | **0.55** |
| FSDrive* (with ego) | 0.14 | 0.25 | 0.46 | 0.28 |

### 5.2 Differences from paper

| Aspect | Paper | Ours |
|---|---|---|
| Pre-training | 32 epochs (visual gen) | None |
| Fine-tuning | 12 epochs | 3 epochs |
| Backbone | Qwen2-VL-2B | Qwen2-VL-2B |
| LoRA rank | 64 | 64 |
| Training data | ~24K | 19,423 |
| Spatio-temporal CoT | Yes (visual gen) | No |
| Goal (LEFT/RIGHT) | Works (after lane fix) | Always FORWARD |

Despite no pre-training and 4× fewer fine-tune epochs, our results are within **4% of paper's FSDrive**. The gap to FSDrive* is mostly from richer ego features and full spatio-temporal CoT.
