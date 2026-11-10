# A100 SFT 复现成果 — 索引

> 本目录是 FSDrive (NeurIPS 2025 Spotlight) 在 5×A100 集群上的**完整复现成果**。
> 上游项目 readme 见仓库根目录 [`README.md`](../../README.md)。

---

## 🔍 一句话

在 5×A100 完成 Qwen2-VL-2B 的 LoRA SFT 全流程（19,849 样本 / 3 epoch / loss 0.5419），
自研 vLLM 推理引擎并修复 62% mode collapse；500 val 样本按官方口径、**用官方 `gt_traj.pkl`** 评测，
**ST-P3 Avg L2 0.487 m**（论文 0.530，−8.1%）、**UniAD Avg L2 0.980 m**（论文 0.960，+2.1%），
碰撞率 ST-P3 0.07% / UniAD 0.80%。8 项对比中 5 项低于论文、3 项高于。

> ⚠️ 2026-11-10 更新：本目录早期文档里的 0.447 / 0.915 是**用本项目重建的 label GT**
> 算出的（同一批预测、同一套口径，GT 来源不同导致 ≈9% 差异）。对外一律用官方 GT 的
> 0.487 / 0.980，核对过程见 [`GT_EQUIVALENCE_CHECK.md`](GT_EQUIVALENCE_CHECK.md)。

![成果汇总](figures/summary_poster.png)

---

## 📑 文档地图

| 文档 | 内容 | 图 |
|---|---|---|
| [`RESULTS.md`](RESULTS.md) | 量化结果 + 论文双口径对照 | 3 |
| [`CONTRIBUTION_ANALYSIS.md`](CONTRIBUTION_ANALYSIS.md) | **贡献在哪 / 亮点 / 为什么优于或劣于官方** | 20 |
| [`RESULTS_ARCHIVE.md`](RESULTS_ARCHIVE.md) | **成果归档**（权重/训练/推理/图表/代码/版本） | 25 |
| [`PERFORMANCE_COMPARISON_REPORT.md`](PERFORMANCE_COMPARISON_REPORT.md) | 性能对比权威报告 + 可比性限制披露 | — |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | 复现命令、环境、常见问题 | — |
| [`METHODOLOGY.md`](METHODOLOGY.md) | 训练/推理/评估全流程 | — |
| [`METRICS_DETAIL.md`](METRICS_DETAIL.md) | 指标定义与计算公式 | — |
| [`METRIC_CONVENTION_FIX.md`](METRIC_CONVENTION_FIX.md) | ST-P3 口径 off-by-one 修正记录 | — |
| [`GT_EQUIVALENCE_CHECK.md`](GT_EQUIVALENCE_CHECK.md) | **官方 GT vs 本项目 label GT 核对 + 碰撞率实测** | — |
| [`PROJECTION_FIX.md`](PROJECTION_FIX.md) | 简化 pinhole → nuScenes 真实标定修正记录 | — |
| [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md) | 失败模式分类与 outlier 调查 | — |
| [`VISUALIZATION_CATALOG.md`](VISUALIZATION_CATALOG.md) | 全部图表索引 | — |
| [`CLAUDE_PROGRESS.md`](CLAUDE_PROGRESS.md) | 原始对话进展存档 | — |

---

## 🎬 核心图表

**定性 — 真实 nuScenes 前视相机，绿=GT，红=Pred；上/中/下 = 最佳/中位/最差 ADE**

![定性结果](figures/qual_gallery_best_median_worst.png)

**论文对比 — ST-P3 口径（累积平均）**

![ST-P3 对比](figures/metric_vs_paper_stp3.png)

**论文对比 — UniAD 口径（单时刻）**

![UniAD 对比](figures/metric_vs_paper_uniad.png)

**逐 waypoint 误差（95% CI）**

![逐 waypoint 误差](figures/metric_per_waypoint_ci.png)

**误差轴分解（前向 vs 侧向）**

![轴分解](figures/analysis_axis_per_waypoint.png)

**速度分桶**

![速度分桶](figures/metric_speed_bucket.png)

---

## 🗂 产出位置

| 类型 | 路径 |
|---|---|
| 代码（唯一副本） | 仓库根 `dev/` |
| 训练配置 | 仓库根 `configs/sft_full_a100_fulldata.yaml` |
| 推理结果 | 仓库根 `results/a100-sft/` |
| 精选图（25） | 本目录 `figures/` |
| 全量图（325） | A100: `/nfs/xujr/py/fsdrive_a100_run/results_viz_*/` |
| 视频（12） | A100: `/nfs/xujr/py/fsdrive_a100_run/results_videos_continuous_v4/` |
| LoRA 权重 | A100: `LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/` |

---

## ⚠️ 对外表述限制

对比结论为**方向性**，非严格同口径基准。引用时须同时标注：

1. GT 与官方 `gt_traj.pkl` 的一致性 —— ✅ 已核对（2026-11-10），同坐标系同时间对齐，
   逐点差异 0.037 m 前向 / 0.079 m 横向；**必须用官方 GT 的数字**
2. collision rate —— ✅ 已补算：ST-P3 0.07% / UniAD 0.80%（论文报 0.40）；
   本机近似值（未装 scikit-image / pytorch_lightning），L2 不受影响
3. 评测覆盖 500/4416 样本、15/140 scenes，子集速度分布偏快（7.37 vs 6.33 m/s 中位数）
4. 不宜宣称"全面超越 FSDrive"（官方 GT 下 ST-P3 Avg 低 8.1%，UniAD Avg 高 2.1%）

详见 [`PERFORMANCE_COMPARISON_REPORT.md`](PERFORMANCE_COMPARISON_REPORT.md) §5 与
[`GT_EQUIVALENCE_CHECK.md`](GT_EQUIVALENCE_CHECK.md)。
