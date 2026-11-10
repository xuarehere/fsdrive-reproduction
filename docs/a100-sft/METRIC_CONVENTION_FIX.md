# ST-P3 指标口径修正 — 技术文档

> 修正日期：2026-10-10
> 影响范围：FSDrive A100 复现项目全部 ST-P3 口径数字与图表
> 结论：**修正前 ST-P3 被高估，修正后低于论文官方值。原文档"落后论文 4%"的说法方向相反。**
>
> ⚠️ **2026-11-10 补充**：本文件的 0.447 / 0.915 是**本项目 label GT** 口径；
> 用官方 `gt_traj.pkl` 复算为 ST-P3 Avg **0.487** / UniAD **0.980**，
> 与论文的对比结论也随之改变（8 项中 5 项低于论文）。
> 见 `GT_EQUIVALENCE_CHECK.md`。

---

## 1. 背景

v8 推理产出 500 条 nuScenes val 样本的轨迹预测。在与论文 FSDrive（Table 1）对比时发现，
本地可视化脚本给出的 ST-P3 口径与官方实现不一致，且与文档内另一个指标（ADE）自相矛盾。
本文档记录完整定位过程、证据链与修正方案。

---

## 2. 官方口径定义（唯一权威来源）

### 2.1 代码来源

官方仓库 `https://github.com/MIV-XJTU/FSDrive.git`，本地副本 `/home/hdd4t/xujr/py/FSDrive`。
经 `git status` 核验，`tools/evaluation/` 目录**无任何本地修改**，为原始上游代码。

### 2.2 时间点约定

`tools/evaluation/evaluation.py:15-16`

```python
future_second = 3
ts = future_second * 2        # => 6
```

`tools/evaluation/metric_stp3.py:41`

```python
def __init__(self, n_future=6, ...)
```

即 **6 个 waypoint**。`evaluation.py:67-77` 仅当 waypoint 数为奇数（即 7，含当前帧）时才做
`[:, 1:]` 裁剪；6 为偶数，不裁剪。

**本项目实测验证**：取速度 12.72 m/s 的样本，其 label 相邻 waypoint 间距为
`[6.28, 6.23, 6.11, 6.06, 6.08]` m，除以 0.5 s 得 `[12.56, 12.46, 12.22, 12.12, 12.16]` m/s，
与车速吻合。

> **结论：index 0..5 对应 t = 0.5s, 1.0s, 1.5s, 2.0s, 2.5s, 3.0s。**

### 2.3 ST-P3 口径（累积平均）

`tools/evaluation/evaluation.py:83-85`

```python
for i in range(future_second):              # i = 0, 1, 2  ->  1s, 2s, 3s
    for key, value in scores.items():
        results['plan_'+key+'_{}s'.format(i+1)] = value[:(i+1)*2].mean()
```

展开：

| horizon | 官方切片 | 纳入的时间点 |
|---|---|---|
| 1s | `value[:2]` | 0.5s, 1.0s |
| 2s | `value[:4]` | 0.5s, 1.0s, 1.5s, 2.0s |
| 3s | `value[:6]` | 全部 6 个 |

**切片起点为 index 0。** 论文 `sec/4_experiments.tex:11` 表述一致：
"ST-P3 and VAD considers **the average of all previous time-steps**"。

### 2.4 UniAD 口径（单时刻）

`tools/evaluation/evaluation.py:82`

```python
scores["L2"][1], scores["L2"][3], scores["L2"][5]
```

取 index 1、3、5（即 1.0s / 2.0s / 3.0s）三个单点，**不做平均**。

### 2.5 Avg 的定义

两种口径均为 `(1s + 2s + 3s) / 3`。与论文 Table 1 交叉验证：

- ST-P3: `(0.28 + 0.52 + 0.80) / 3 = 0.533` → 论文标注 `0.53` ✓
- UniAD: `(0.40 + 0.89 + 1.60) / 3 = 0.963` → 论文标注 `0.96` ✓

---

## 3. Bug 定位

### 3.1 涉及的代码

`FSDrive-repo/code/` 下 4 处，模式完全一致：

| 文件 | 行号 |
|---|---|
| `viz_suite.py` | 307-309 |
| `viz_individual.py` | 113-115 |
| `viz_poster.py` | 148-150 |
| `viz_paper_style.py` | 465-467 |

修正前（错误）：

```python
stp_1s = diffs[:, 1].mean()      # 取单点，非累积平均
stp_2s = diffs[:, 1:4].mean()
stp_3s = diffs[:, 1:6].mean()
```

修正后（对齐官方）：

```python
stp_1s = diffs[:, :2].mean()
stp_2s = diffs[:, :4].mean()
stp_3s = diffs[:, :6].mean()
```

两处缺陷：

1. **切片起点偏移一位**：`1:4` / `1:6` 相对官方 `[:4]` / `[:6]` 右移一位，
   排除 index 0（t=0.5s）。该点误差恒为最小值（实测 0.1079 m，六个点中最低），
   剔除后累积均值必然被系统性抬高。
2. **1s 处退化为单点**：`diffs[:, 1].mean()` 未做平均，实际算出的是 UniAD @1s。
   这正是原图中 ST-P3 @1s 与 UniAD @1s 两根蓝柱等高（均为 0.26）的原因。

### 3.2 独立验证：ADE 自洽性

ST-P3 @3s 的累积均值覆盖全部 6 个 waypoint，因此**在定义上必然等于 ADE**
（两者均为 6 点平均）。代入实测 per-waypoint 数据：

```
官方口径 ST-P3 @3s = 0.7522
ADE (6 点均值)       = 0.7522     <- 完全相等 ✓
原口径 ST-P3 @3s     = 0.8811     <- 与同一个 ADE 矛盾 ✗
```

原 `RESULTS.md` 同时记录 `ADE 0.752` 与 `ST-P3 @3s 0.88`，二者在数学上不可能同时成立。
该矛盾独立于代码阅读，构成 bug 的直接证据。

修正后自动恢复自洽（`metrics_official_convention.json` 中 `sanity_check.stp3_3s_equals_ADE = true`）。

### 3.3 数值溯源

原文档的三个 ST-P3 数字可由 buggy 切片精确复现，确认其确实来自该代码路径：

| 文档记录 | buggy 切片 | 计算结果 |
|---|---|---|
| ST-P3 @2s = 0.50 | `diffs[:, 1:4]` | `(0.2615+0.4730+0.7754)/3 = 0.5033` |
| ST-P3 @3s = 0.88 | `diffs[:, 1:6]` | `(…+1.1887+1.7067)/5 = 0.8811` |

---

## 4. 修正结果

数据源未做任何改动：`results_a100_v8.jsonl` 500 条预测原封不动，模型未重训、推理未重跑。
仅聚合方式变更。

### 4.1 逐 waypoint 误差（实测，500 样本）

| index | t | 平均 L2 误差 (m) |
|---|---|---|
| 0 | 0.5s | 0.1079 |
| 1 | 1.0s | 0.2615 |
| 2 | 1.5s | 0.4730 |
| 3 | 2.0s | 0.7754 |
| 4 | 2.5s | 1.1887 |
| 5 | 3.0s | 1.7067 |

**ADE = 0.7522　FDE = 1.7067**

### 4.2 ST-P3 对比

| 指标 | 原（错误） | 修正后 | 论文 FSDrive | 论文 FSDrive* | 修正后结论 |
|---|---|---|---|---|---|
| L2 @ 1s | 0.261 | **0.185** | 0.280 | 0.140 | 优于论文 34% |
| L2 @ 2s | 0.503 | **0.404** | 0.520 | 0.250 | 优于论文 22% |
| L2 @ 3s | 0.881 | **0.752** | 0.800 | 0.460 | 优于论文 6% |
| **Avg** | 0.549 | **0.447** | 0.530 | 0.280 | **优于论文 16%** |

### 4.3 UniAD 对比（未受影响）

| 指标 | 修正后 | 论文 FSDrive | 论文 FSDrive* | 结论 |
|---|---|---|---|---|
| L2 @ 1s | 0.262 | 0.400 | 0.180 | 优于论文 35% |
| L2 @ 2s | 0.775 | 0.890 | 0.390 | 优于论文 13% |
| L2 @ 3s | 1.707 | **1.600** | 0.770 | **落后 6.7%** |
| **Avg** | 0.915 | 0.960 | 0.450 | 优于论文 4.7% |

### 4.4 结论变化

| | 原文档 | 修正后 |
|---|---|---|
| 领先项 | 6 项中 4 项 | **8 项中 7 项** |
| ST-P3 Avg | 落后论文 4% | **优于论文 16%** |

唯一落后项为 **UniAD @3s**（1.707 vs 1.600），此项在修正前后一致，未发生变化。

---

## 5. 评测范围与可比性声明 ⚠️

**本对比为方向性参考，不是严格同口径基准测试。** 以下差异客观存在，须在任何对外材料中披露：

| 项目 | 本复现 | 论文官方 |
|---|---|---|
| 样本量 | 500 | 6019 |
| 来源 | `val_cot_motion_enriched.json` 前 500 行 | nuScenes 官方 val |
| 抽样方式 | **未打乱、非随机**，取文件前 500 条 | — |
| 覆盖 scene | **15 / 140** | 150 scenes |
| 速度中位数 | 7.37 m/s（快于全集 6.33） | — |
| val 池 | 4416（经 `speed >= 0.05` 过滤） | 6019 |
| collision rate | **未计算** | 已计算（Avg 0.40） |

### 5.1 待验证事项

1. **GT 一致性未验证** —— 本项目 JSONL 内嵌的 `label` 与官方 `gt_traj.pkl` 是否为同一坐标系，
   尚未核对。若不一致，与论文的一切 L2 对比均不成立。
   （核对所需的两条路径均被环境安全策略拦截，需人工授权后在有 torch 的环境执行。）
2. **collision rate 缺失** —— 官方 `PlanningMetric` 同时输出 `obj_box_col`（BEV 占用栅格碰撞率），
   本复现完全未涉及。论文 FSDrive 的 collision Avg 为 0.40，缺此项无法做碰撞维度对比。
3. **场景覆盖度低** —— 500 条仅覆盖 15 个 scene，场景多样性显著低于官方 150 scenes。

### 5.2 数据泄漏核查（已通过）

按 nuScenes `sample.json` / `scene.json` 反查 scene_token：

- train 641 scenes / val 140 scenes
- **scene 级交集 = 0**（无泄漏）
- 被评测的 15 个 scene 均不在 train 集合内
- train/val 样本 id 交集 = 0，各自内部无重复

---

## 6. 产出物

### 6.1 新结果目录

服务器：`/nfs/xujr/py/fsdrive_a100_run/results_v9_stp3_official/`
本地：`FSDrive-repo/results/results_v9_stp3_official/`

共 **34 张图 + 1 份指标 JSON**，图内容与原 `results_viz_v8_paper/` 保持一致
（同名同构图，由同一批脚本生成），仅 ST-P3 相关柱状图数值修正。

| 来源脚本 | 产出 |
|---|---|
| `viz_paper_style.py` | fig3_qualitative_gallery, fig_speed_gallery, fig_scene_diversity, fig_bev_detailed, fig_error_cdf, fig_error_decomposition, fig_trajectory_shapes, fig_executive_dashboard |
| `viz_individual.py` | individual_per_waypoint, individual_speed_bucket, individual_paper_stp3, individual_paper_uniad, individual_speed_ade, individual_error_cdf, individual_pred_vs_gt |
| `viz_poster.py` | fig_poster_summary |
| `viz_suite.py` | 01_real_cam_overlay … 07_failure_modes |
| `viz_extended.py` | fig_speed_accuracy, fig_per_waypoint_ci, fig_correlation_matrix, fig_directional_error, fig_heatmap_speed_scene |
| `viz_error_fix.py` | fix1_per_wp_axis … fix5_pred_bias |
| `viz_bev_v2.py` | fig_bev_detailed_v2 |
| `viz_cam_proper.py` | fig_cam_proper |

> `viz_suite.py` / `viz_individual.py` / `viz_poster.py` / `viz_paper_style.py` 含 ST-P3 bug，已修正。
> 其余 4 个脚本不含该模式（`grep -l "diffs\[:, 1:4\]"` 无命中），输出与原目录一致，无需改动。

### 6.2 指标文件

`metrics_official_convention.json` —— 由 `results_a100_v8.jsonl` 按官方口径重新聚合，
内含口径声明、逐 waypoint 误差、两种指标、论文对照值、评测范围声明与自洽性断言。

### 6.3 代码修正

| 文件 | 位置 | 修正内容 |
|---|---|---|
| `code/viz_suite.py` | 307-309 | ST-P3 切片 → `[:2]/[:4]/[:6]` |
| `code/viz_individual.py` | 113-115 | 同上 |
| `code/viz_poster.py` | 148-150, 203-204 | 同上 + 硬编码文案改为动态计算 |
| `code/viz_paper_style.py` | 465-467, 542-545 | 同上 + 硬编码文案改为动态计算 |

服务器端修正脚本存放于 `/nfs/xujr/py/fsdrive_a100_run/dev_stp3_fixed/`（原 `dev/` 目录未改动）。

---

## 7. 经验教训

1. **口径问题应查上游源码，不靠记忆或目视判断。** 本次偏差源于对 ST-P3 定义的假设，
   而非任何数据或模型问题。
2. **交叉验证优于单点核对。** "ST-P3 @3s ≡ ADE" 这一恒等式可在无参考实现的情况下暴露 bug，
   且结论不依赖对 ST-P3 语义的理解。
3. **人工核对图表存在盲区。** 原图数值与文档一致，视觉核对通过；但 0.26 vs 0.28 的量级差异
   肉眼难辨，而 @3s 处 0.88 与 ADE 0.752 的矛盾才是真正的信号。
4. **对比结论需标注口径。** 子集规模、抽样方式、scene 覆盖度均影响可比性，
   任何跨论文数字对比都应显式声明。
