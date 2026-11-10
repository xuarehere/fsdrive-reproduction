# 成果归档 — RESULTS_ARCHIVE

> 归档日期：2026-10-12
> 归档范围：FSDrive (NeurIPS 2025 Spotlight) 复现项目的全部可交付物
> 权威口径：`docs/PERFORMANCE_COMPARISON_REPORT.md`
> 全部图表位于 `docs/figures/`，本文件内嵌引用
>
> ⚠️ **2026-11-10 归档后补记**：GT 一致性已核对、collision rate 已补算，
> 与论文直接可比的口径改为 **官方 GT：ST-P3 Avg 0.487 / UniAD Avg 0.980**
> （本归档内的 0.447 / 0.915 为本项目 label GT 口径）。
> 见 `docs/a100-sft/GT_EQUIVALENCE_CHECK.md`。

---

## 0. 一图总览

![成果总览](figures/summary_poster.png)

> 上图为项目成果汇总：左上三张为最佳/中位/最差 ADE 的真实相机轨迹叠加，
> 中排为逐 waypoint 误差、速度分桶、论文对比，下排为速度-误差散点与误差累积分布，
> 底部文字块为核心指标与速度分桶结论。

---

## 0.1 归档索引

| 编号 | 类别 | 内容 | 位置 |
|---|---|---|---|
| A | 模型权重 | LoRA adapter (295 MB) | 107: `LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/` |
| B | 训练配置 | SFT yaml + 训练日志 | `configs/`，107: `/tmp/sft_full5gpu_20260921_215644.log` |
| C | 推理产出 | 500 条预测 + 指标 | `results/` |
| D | 评测报告 | 11 份技术文档 | `docs/` |
| E | 可视化 | 300 张图 + 12 段视频 | `docs/figures/`（25 张精选）、107 全量 |
| F | 代码 | 19 个脚本 / 5,687 行 | `code/` |
| G | 版本库 | 私有 GitHub 仓库 | `github.com/xuarehere/FSDrive-A100-SFT-Results` |

---

## A. 模型权重

| 项 | 值 |
|---|---|
| 格式 | LoRA adapter (PEFT safetensors) |
| 体积 | 295,488,936 B ≈ 282 MiB |
| rank / alpha | 64 / 128 |
| target_modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| 冻结项 | vision_tower, multi_modal_projector |
| 训练 loss | 1.0194 (step 10) → 0.5419 (final) |

**位置**：`/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/`
**未入 Git**（体积超限）。复现需重新训练，命令见 `REPRODUCIBILITY.md` §5。

---

## B. 训练配置与日志

| 项 | 值 |
|---|---|
| 配置 | `configs/sft_full_a100_fulldata.yaml` (955 B) |
| 框架 | LLaMA-Factory + PyTorch DDP |
| 硬件 | 5 × A100-PCIE-40GB |
| 数据 | 19,849 train (nuScenes, speed ≥ 0.05 m/s) |
| 轮次 / 步数 | 3 epochs / 1,488 steps |
| 墙钟时间 | 4h 38m 14.78s (16,694.79 s) |
| 吞吐 | 3.567 samples/s |
| 日志 | `/tmp/sft_full5gpu_20260921_215644.log` (283 KB) |

**收敛形态**：前 100 步快速下降（1.019 → 0.538），500 步后进入平台期，无发散或过拟合征兆。

---

## C. 推理产出

### C.1 主结果文件

| 文件 | 内容 | 规格 |
|---|---|---|
| `results/results_a100_v8.jsonl` | 500 条预测 | 158,641 B，每行含 id / predict / label / speed / goal / rel_yaw |
| `results/results_a100_v8.metrics.json` | 官方口径指标 | 24,592 B，含 per-sample ADE/FDE 序列 |
| `results/val_cot_motion_enriched.json` | 增强后 val 池 | 9,120,001 B，4,416 条含完整 hint |

### C.2 核心指标

| 指标 | 值 |
|---|---|
| ADE (6 点均值) | **0.752 m** |
| FDE (t=3.0s) | **1.707 m** |
| 解析成功率 | 500/500 = 100% |
| 推理墙钟 | 3,100.1 s (0.16 samples/s) |

### C.3 逐 waypoint 误差

![逐 waypoint 误差（95% CI）](figures/metric_per_waypoint_ci.png)

| t | 0.5s | 1.0s | 1.5s | 2.0s | 2.5s | 3.0s |
|---|---|---|---|---|---|---|
| L2 (m) | 0.108 | 0.262 | 0.473 | 0.775 | 1.189 | 1.707 |

误差随预测时域单调递增（左图），符合端到端规划任务预期形态。
中图为累积均值（ST-P3 口径），右图为分位数分布 —— 长时域尾部更厚，说明误差集中在远端。

### C.4 中间版本（保留供追溯）

| 版本 | 文件 | 状态 |
|---|---|---|
| v6 | `results_a100_full.jsonl` (107) | 62% mode collapse，已废弃 |
| v7 | `results_a100_v7_test50.jsonl` (107) | 修复后 50 样本验证，ADE 0.811 |
| v8 | `results_a100_v8.jsonl` | **正式版 500 样本，当前权威** |

---

## D. 技术文档（11 份）

| 文档 | 内容 |
|---|---|
| `README.md` | 项目总览、TL;DR、目录说明 |
| `RESULTS.md` | 量化结果 + 论文对照 + 口径说明 |
| `REPRODUCIBILITY.md` | 复现命令、环境、常见问题 |
| `NEXT_STEPS.md` | 7 个改进方向，按 ROI 排序 |
| `docs/METHODOLOGY.md` | 训练/推理/评估全流程 |
| `docs/METRICS_DETAIL.md` | 指标定义与计算公式 |
| `docs/FAILURE_ANALYSIS.md` | 失败模式分类与 outlier 调查 |
| `docs/VISUALIZATION_CATALOG.md` | 全部图表索引 |
| `docs/PERFORMANCE_COMPARISON_REPORT.md` | **性能对比权威报告** |
| `docs/CONTRIBUTION_ANALYSIS.md` | **贡献与亮点分析** |
| `docs/METRIC_CONVENTION_FIX.md` | ST-P3 口径 off-by-one 修正记录 |
| `docs/PROJECTION_FIX.md` | 简化 pinhole → nuScenes 真实标定修正记录 |

### D.1 三份"修正记录"文档的意义

本项目在自查阶段发现并修正了两处会**虚高或扭曲**结论的错误，均独立成文：

| 文档 | 问题 | 影响 | 性质 |
|---|---|---|---|
| `METRIC_CONVENTION_FIX.md` | ST-P3 用 `diffs[:, 1:4]` 排除 index 0 (t=0.5s，误差最小点) | ST-P3 Avg 由 0.549 虚高至实际 0.447 | 提高准确性，**非**性能改进 |
| `PROJECTION_FIX.md` | 6 个可视化脚本硬编码简化 pinhole，忽略 nuScenes K 与外参 | 相机叠加轨迹坍缩地平线附近，96 图 + 2 视频重生成 | 可视化正确性 |

---

## E. 可视化产出

### E.1 总量

| 位置 | PNG | MP4 |
|---|---|---|
| `results_viz_v8_full/` | 7 | — |
| `results_viz_v8_paper/` | 29 | — |
| `results_viz_v8_more/` | 43 | — |
| `results_viz_cam_batch/` | 114 | — |
| `results_focused_viz/` | 72 | — |
| `results_videos_continuous_v4/` | — | 12 |
| `results_v9_stp3_official/`（仓库内） | 35 | — |
| `docs/figures/`（精选内嵌） | 25 | — |
| **合计** | **325** | **12** |

### E.2 定性成果 — 真实相机轨迹叠加

模型在真实 nuScenes 前视图像上的轨迹预测（绿=GT，红=Pred）。所有图使用 nuScenes 真实标定投影。

**最佳 / 中位 / 最差三档对比**

![最佳/中位/最差 ADE 定性对比](figures/qual_gallery_best_median_worst.png)

三行分别对应 ADE 最低、中位、最高各 4 个样本。可见：
- **最佳行**：轨迹几乎完全重合，说明高速直线场景模型已高度拟合
- **中位行**：有小幅偏移，Pred 普遍略短于 GT（under-shoot）
- **最差行**：低速与复杂路口场景偏差显著，个别样本（右下）Pred 几乎停在原地

**真实相机叠加（8 样本最佳）**

![真实相机轨迹叠加](figures/qual_real_cam_overlay.png)

**6 摄像头环视**

![6 摄像头环视](figures/qual_6camera_surround.png)

**按速度分档**

![按速度分档的定性结果](figures/qual_by_speed.png)

**按场景分档（6 个不同 nuScenes 场景）**

![按场景分档](figures/qual_by_scene.png)

**轨迹形态分类（24 个 BEV，按速度桶 × ADE 分位）**

![轨迹形态分类](figures/qual_trajectory_shapes.png)

### E.3 指标类图表

**论文对比 — ST-P3 口径**

![ST-P3 口径论文对比](figures/metric_vs_paper_stp3.png)

**论文对比 — UniAD 口径**

![UniAD 口径论文对比](figures/metric_vs_paper_uniad.png)

**误差累积分布（含 p25/p50/p75/p90）**

![误差累积分布](figures/metric_error_cdf.png)

**速度分桶 ADE/FDE**

![速度分桶](figures/metric_speed_bucket.png)

**速度 vs ADE 散点**

![速度 vs ADE](figures/metric_speed_vs_ade.png)

**Pred vs GT 3s 位移（含 ADE 着色）**

![Pred vs GT 位移](figures/metric_pred_vs_gt_disp.png)

### E.4 误差归因图表

**逐 waypoint 的前向/侧向分解**

![逐 waypoint 轴分解](figures/analysis_axis_per_waypoint.png)

左图前向误差 0.5→3.0s 从 0.10 增至 1.52 m；中图侧向从 0.01 增至 0.48 m；
**右图比值从 8.5× 递减至 3.2×**，说明近端前向误差主导，远端两者趋于接近。

**速度桶 × 轴误差分解**

![速度桶轴分解](figures/analysis_axis_by_speed.png)

低速桶（[0,2)）前向误差 3.39 m 为各桶最高 —— 静止起步场景模型无法预判加速度。

**Outlier 调查（top-10 最差样本 + 相关性）**

![Outlier 调查](figures/analysis_outliers.png)

左上表格显示 top-10 最差样本前向误差集中在 5.6–8.9 m；
左下有符号前向误差分布近似高斯、均值 −0.06 m → **无系统性方向偏置**；
右下显示前向 FDE 与 GT 位移幅度正相关 → 远距离场景误差绝对值天然更大。

**速度-误差标度关系**

![速度与误差标度](figures/analysis_speed_error_scaling.png)

**预测偏差方向（是否存在系统性过冲/欠冲）**

![预测偏差方向](figures/analysis_prediction_bias.png)

前向相关系数 0.978、侧向 0.927，散点紧贴 y=x 对角线 → **预测无系统偏差**。

**场景 × 速度热图**

![场景速度热图](figures/analysis_heatmap_scene_speed.png)

**13 指标相关矩阵**

![相关矩阵](figures/analysis_correlation_matrix.png)

**误差方向角分布**

![误差方向角分布](figures/analysis_error_direction.png)

**失败模式（top-8 最差 ADE / top-8 最差 FDE）**

![失败模式](figures/analysis_failure_modes.png)

### E.5 汇总图表

![执行摘要 Dashboard](figures/summary_dashboard.png)

![BEV 轨迹与误差分解](figures/summary_bev_detail.png)

### E.6 视频清单（12 段，全部 CAM_FRONT 单摄像头）

| 文件 | 内容 | 时长 |
|---|---|---|
| `01_scene_progression.mp4` | 单场景 30 连续帧 | 30 s |
| `02_scene_tour.mp4` | 6 场景 × 5 帧 | 30 s |
| `03_speed_progression.mp4` | 速度 0→12 m/s 递增 | 30 s |
| `04_curve_progression.mp4` | 直线→急转，弯曲率递增 | 30 s |
| `05_error_progression.mp4` | ADE best→worst | 30 s |
| `06_best_ade_tour.mp4` | top-30 最佳 | 30 s |
| `07_worst_ade_tour.mp4` | top-30 最差 | 30 s |
| `08_failure_showcase.mp4` | 5 类失败模式 | 30 s |
| `09_bev_trail_cam_front.mp4` | CAM_FRONT + BEV 历史轨迹 trail | 15 s |
| `10_multi_scene_tour.mp4` | 10 场景各 3 帧 | 30 s |
| `11_long_drive_60s.mp4` | 60 帧长视频 | 60 s |
| `12_highway_drive.mp4` | 高速场景 >8 m/s | 30 s |

**位置**：`/nfs/xujr/py/fsdrive_a100_run/results_videos_continuous_v4/`

### E.7 可视化关键技术（4 项）

1. **真实标定投影** — 用 nuScenes `calibrated_sensor` 的 K 与 `cs_rot.T @ (p_ego - cs_trans)`
   替代简化 pinhole，修正上游投影错误。
2. **分辨率缩放** — nuScenes 原生 1600×900 → 渲染 1280×720 需 `sx=sy=0.8`；
   未缩放时轨迹整体错位、视觉上"消失"。
3. **帧间清理** — matplotlib `FuncAnimation` 需每帧 `ax.clear()`，否则 artist 累积
   导致轨迹叠加成蜘蛛网。
4. **纯色轨迹** — 去白色描边（`#00dd00` GT / `#ff2222` Pred），符合论文与 `vis_traj_v4` 风格。

---

## F. 代码资产

| 文件 | 行数 | 职责 |
|---|---|---|
| `code/viz_paper_style.py` | 674 | 8 张论文风格图 |
| `code/make_videos_v2.py` | 526 | 5 段视频 |
| `code/viz_suite.py` | 485 | 7 张基础图 |
| `code/make_video.py` | 327 | 2 段基础视频 |
| `code/viz_error_fix.py` | 324 | 5 张误差归因图 |
| `code/viz_more_qualitative.py` | 334 | 43 张多类型墙 |
| `code/viz_poster.py` | 305 | 海报式汇总 |
| `code/infer_focused.py` | 310 | 24 样本聚焦推理 + 逐样本三视图 |
| `code/viz_extended.py` | 281 | 5 张扩展分析 |
| `code/viz_cam_indiv.py` | 286 | 10 类 × (单样本 + 合并) |
| `code/viz_individual.py` | 261 | 7 张独立单图 |
| `code/viz_cam_batch.py` | 250 | 10 类合并画廊 |
| `code/infer_a100_v8.py` | 244 | 推理引擎（TP=4、增量落盘、setsid 全脱离） |
| `code/viz_cam_proper.py` | 226 | 真实标定投影 v4 |
| `code/viz_cam_v5.py` | 200 | 真实标定投影 v5（裁剪路面） |
| `code/viz_cam_v6.py` | 194 | 真实标定投影 v6（vis_traj_v4 风格） |
| `code/enrich_val_with_hints.py` | 160 | val 数据 hint 重建（mode collapse 修复） |
| `code/viz_bev_v2.py` | 164 | BEV 无遮挡版 |
| `code/viz_bev_fixed.py` | 136 | BEV 早期修正版 |
| **合计** | **5,687** | 19 个文件 |

`sync_to_github.sh` 另含硬编码 pinhole 回归守卫（`grep -l 'v_alpha = 220.0'` 即拒绝同步）。

---

## G. 版本库

| 项 | 值 |
|---|---|
| 仓库 | `github.com/xuarehere/FSDrive-A100-SFT-Results`（private） |
| commit 数 | 10 |
| 关键 commit | `5f93443` 投影修正 · `23bf349` v9 官方口径重生成 · `d27e119` 绘图边界修正 |
| 同步 | `sync_to_github.sh`（PAT 用后即清，零泄露） |

---

## H. 归档完整性检查

| 检查项 | 状态 |
|---|---|
| 权重可定位 | ✅ 107 NFS 路径 |
| 训练配置入仓 | ✅ `configs/` |
| 推理产出入仓 | ✅ `results/` |
| 全部图表有索引 | ✅ `VISUALIZATION_CATALOG.md` + 本文 §E |
| 精选图表内嵌文档 | ✅ `docs/figures/` 25 张 |
| 全部视频有清单 | ✅ 本文 §E.6 |
| 代码有职责说明 | ✅ 本文 §F |
| 复现命令完整 | ✅ `REPRODUCIBILITY.md` |
| 修正记录留痕 | ✅ 3 份独立文档 |
| 指标口径可追溯 | ✅ `METRIC_CONVENTION_FIX.md` |
| 可比性限制已披露 | ✅ `PERFORMANCE_COMPARISON_REPORT.md` §5 |

**已知缺口**（非归档遗漏，是工作本身未完成）：

- LoRA 权重未入 Git（282 MiB 超限）
- 300 张图中仅 35 张入仓（其余在 107，本地可访问）
- collision rate 未计算（论文报 0.40）
- GT 与官方 `gt_traj.pkl` 一致性未核对
