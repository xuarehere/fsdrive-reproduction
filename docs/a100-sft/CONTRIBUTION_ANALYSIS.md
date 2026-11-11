# 复现贡献与亮点分析 — CONTRIBUTION_ANALYSIS

> 日期：2026-10-12
> 配套文档：`PERFORMANCE_COMPARISON_REPORT.md`（数据与限制）、`RESULTS_ARCHIVE.md`（产出清单）
> 定位：回答三个问题 —— **复现的贡献在哪、亮点在哪、为什么比官方好或弱**

---

## 摘要

在 500 样本、按官方口径 + **官方 GT** 评测的子集上，本复现 **8 项对比中 5 项数值低于
论文 FSDrive**，ST-P3 Avg 0.487 m vs 0.530 m（−8.1%）；UniAD Avg 0.980 m vs 0.960 m
（**+2.1%，略高于论文**），近端时域优势最明显（1s −25% / −27%）。
达成条件为论文的 **约 1/21 样本遍历量**（3×19,849 vs 44×28,130），且 **未使用**
视觉生成预训练、spatio-temporal CoT、ego status。

> ⚠️ **2026-11-10 修订**：本文初版写的是"8 项中 7 项领先，ST-P3 0.447 / UniAD 0.915"。
> 那些数字是拿**本项目自己重建的 label GT** 算的；换官方 `gt_traj.pkl` 后变为
> 0.487 / 0.980，结论也从"7 项领先"改为"5 项领先、3 项落后"。
> 核对过程与差异量化见 `docs/a100-sft/GT_EQUIVALENCE_CHECK.md`。
> 同时 collision rate 已补算（ST-P3 0.07% / UniAD 0.80%），GT 一致性已核对。

**但必须同时说明**：评测覆盖 500/4416 样本与 4 nuScenes logs (of 18 in the whole val pool)、collision 为本机近似值、
GT 差异的根因尚未定位。因此本文**不主张"方法优于论文"**，只主张"在该评测条件下
ST-P3 与近端时域数值更低"，并把差距拆解为**可归因 / 口径 / 未验证**三层分别交代。

![成果汇总](figures/summary_poster.png)

---

## 第一部分：复现的贡献在哪

### 1.1 补齐了论文未开源的可运行链路

论文公开了方法与指标，但以下环节需自行补齐，本项目已完成并留档：

| 环节 | 论文/上游状态 | 本项目产出 |
|---|---|---|
| 全量 nuScenes trainval SFT 数据构建 | 未提供构建脚本 | `build_sft_trainval.py`，19,849 条含语义 hint |
| 5×A100 DDP 训练配置 | 未给多卡配置 | `configs/sft_full_a100_fulldata.yaml`，1,488 steps 可复现 |
| 训练后 LoRA 推理链路 | 仅标准 `vllm_infer.py` | `infer_a100_v8.py`（244 行），崩溃恢复 + 共享 GPU 调度 |
| val 数据的 hint 重建 | val 缺 `system`/`conversations` | `enrich_val_with_hints.py`，4,416 条补全 |
| 双口径评测实现 | 官方 `evaluation.py` 未随仓库 | 按官方口径逐行对齐重实现，ADE 自洽校验通过 |

### 1.2 定位并修复了一个会完全掩盖模型能力的数据缺陷

**现象**：首次推理（v6）500 条中 **62%（312 条）输出完全相同**，ADE = NaN。
下图为坍缩后的典型表现 —— 所有样本给出同一个常数轨迹，与实际路况无关：

> v6 阶段 312/500 条预测坍缩为单一轨迹 `[(2.5,0.2),(5.1,0.7),(7.8,1.3),(10.6,1.9),(13.4,2.5),(16.2,3.1)]`，
> 前缀计数 Top-1 即占 62%。ADE / FDE 计算结果为 NaN。

**三层根因**（逐层剥离）：

1. **推理 prompt 缺动态上下文** — 训练时每条样本带
   `Current speed / Vehicle: vx,vy,yaw_rate / Closest lane heading / Mission Goal`，
   推理却只传 `Views: <image>×6 + 格式要求`。模型无从区分场景，退化为常数输出。
2. **val 数据本身字段缺失** — `build_sft_trainval.py` 的 `out_val` 分支只写
   `id/images/predict/label`，**未写 `system` 与 `conversations`**，即使推理脚本想传 hint 也无源可取。
3. **`get_lane_heading` 取值错误** — 访问 `rec['log_token']`，
   而 nuScenes `sample` 记录无此字段（需经 `scene_token → scene → log_token`），
   异常被 `except` 吞掉 → **train 与 val 的 goal 全部退化为 FORWARD**，
   模型从未见过 LEFT/RIGHT。

**修复与效果**：

| 版本 | 样本 | ADE | 说明 |
|---|---|---|---|
| v6 | 500 | NaN | 62% 输出相同 |
| v7 | 50 | 0.811 m | 修复生效，验证通过 |
| v8 | 500 | **0.752 m** | 全量确认，解析率 100% |

修复后的定性效果（对比 v6 坍缩）：

![修复后最佳 ADE 样本](figures/qual_gallery_best_median_worst.png)

上排（最佳）轨迹随路况自然发散、GT 与 Pred 高度重合 —— 说明模型已真正学到了
"速度与方向盘 → 未来轨迹"的映射，而非输出常数。

第 3 条缺陷（lane heading）**至今未修复**，是明确的已知技术债 —— 它意味着
当前模型不具备车道变换（LEFT/RIGHT）能力，只学会了直行跟随。
这一缺陷直接体现在所有样本的 `Mission Goal` 均为 FORWARD。

### 1.3 修正了两处会扭曲结论的评测/可视化缺陷

这是本项目区别于"跑通即走"的关键：**主动审计自己的数字，并公开修正过程**。

| 缺陷 | 发现方式 | 若不修正的后果 | 修正后 |
|---|---|---|---|
| ST-P3 口径 off-by-one | 与官方 `evaluation.py` 逐行比对，发现 `diffs[:, 1:4]` 排除了 index 0 | 累积均值**虚高** 0.549（实际 0.447），会夸大优势 | 按 `value[:(i+1)*2].mean()` 重算 |
| 6 个脚本硬编码简化 pinhole | 相机叠加图轨迹坍缩在地平线，与 `vis_traj_v4` 视觉差异明显 | 可视化结论不可信 | 改用真实 `K @ (cs_rot.T @ (p_ego - cs_trans))`，96 图 + 2 视频重生成 |

**ST-P3 修正前后对比**（注意方向 —— 修正让我们的数字**变差**）：

| | 1s | 2s | 3s | Avg |
|---|---|---|---|---|
| 修正前（`diffs[:,1:4]`，排除 t=0.5s） | 0.261 | 0.503 | 0.881 | **0.549** |
| 修正后（`value[:(i+1)*2]`，官方口径） | 0.185 | 0.404 | 0.752 | **0.447** |

被排除的 index 0 恰是误差最小的点（t=0.5s，L2 = 0.108 m），
所以旧口径系统性抬高了 ST-P3 均值。**接受对自己不利的修正是评估可信度的前提。**

![修正后 ST-P3 对比](figures/metric_vs_paper_stp3.png)

**投影修正前后对比** —— 左为修正后（轨迹贴合路面），轨迹从图像底部（车前）向地平线延伸：

![修正后相机叠加](figures/qual_real_cam_overlay.png)

> `sync_to_github.sh` 已加入硬编码 pinhole 的回归守卫，防止该缺陷再次进入仓库。

---

## 第二部分：亮点在哪

### 2.1 工程鲁棒性：把不可用链路做成可用

| 问题 | 方案 | 效果 |
|---|---|---|
| v7 在 131/500 处 segfault 崩溃 | `setsid` 完全脱离 SSH 会话 + 每 25 样本增量 JSONL 落盘 | v8 全量 500 条零崩溃，崩溃可从断点续跑 |
| SSH 断开导致推理进程挂死 | `setsid` 脱离控制终端 | 会话断开后进程继续执行 |
| GPU 6 被同机其他用户占用 | `CUDA_VISIBLE_DEVICES=3,4,5,7` 精确避让 | 与他人共享集群下正常调度 |
| 大 JSONL 全量返回阻塞 | 统计脚本下沉到 107 执行，只回摘要 | 单次交互上下文占用从 ~50 K token 降至 ~2 K |

### 2.2 可视化正确性：从"看起来对"到"几何可验证"

| 技术点 | 说明 |
|---|---|
| 真实标定投影 | 用 nuScenes K + `cs_rot.T @ (p_ego - cs_trans)` 完整外参链，替代上游简化 pinhole |
| 分辨率缩放 | 原生 1600×900 → 渲染 1280×720 需 `sx=sy=0.8`，未缩放时轨迹整体错位 |
| 帧间清理 | `FuncAnimation` 每帧 `ax.clear()`，否则 artist 累积成蜘蛛网 |
| 统一坐标约定 | 全项目统一 `pts[i,0]=forward`、`pts[i,1]=lateral`，并在 `METHODOLOGY.md` 显式声明 |

![6 摄像头环视叠加](figures/qual_6camera_surround.png)

产出 **325 张图 + 12 段视频**，覆盖 10 类分组（best/worst/4 速度桶/曲线/场景/2 类失败），
每类均含**单样本高清图 + 合并画廊**两套。

**多场景覆盖**：

![按场景分档](figures/qual_by_scene.png)

**按速度分档**：

![按速度分档](figures/qual_by_speed.png)

### 2.3 误差可解释性：从"一个数字"到"可归因体系"

建立了三层归因框架，这在原始复现中通常缺失。

**第一层 — 轴分解**

![逐 waypoint 轴分解](figures/analysis_axis_per_waypoint.png)

| 轴 | 平均误差 | 比值 |
|---|---|---|
| 前向 (ego-x) | 0.69 m | 4.0× |
| 侧向 (ego-y) | 0.17 m | 1.0× |

前向误差随时域占比递减：0.5s 时 8.5×，3.0s 时 3.2×（右图）。
有符号前向误差均值 −0.06 m → **无系统性方向偏置**，误差来自方差而非偏差。

**第二层 — 速度分层**

![速度桶误差](figures/metric_speed_bucket.png)

| 速度 (m/s) | n | ADE | FDE |
|---|---|---|---|
| [0, 2) | 39 | 1.10 | 2.81 |
| [2, 5) | 75 | 0.92 | 2.25 |
| [5, 10) | 299 | **0.69** | **1.59** |
| [10, 20) | 87 | 0.79 | **1.45** |

高速段最佳（信号清晰）；低速段最差（`can_bus` 为瞬时速度，不反映规划中的加速度意图）。

轴分解在速度桶上的进一步拆分：

![速度桶 × 轴误差](figures/analysis_axis_by_speed.png)

低速桶前向误差 3.39 m 为各桶最高，与"模型无法预判静止车起步"一致。

**第三层 — 失败模式分类**

![失败模式](figures/analysis_failure_modes.png)

over-shoot 前向 ~25% / under-shoot 前向 ~30% / 侧向失配 ~20% / 中速高误差 ~15% / 零速但 GT 在动 ~5%。
under-shoot 占主导，与低速段结论一致。

**Outlier 专项调查**：

![Outlier 调查](figures/analysis_outliers.png)

左上表格显示 top-10 最差样本前向误差集中在 5.6–8.9 m；
左下有符号前向误差分布近似高斯、均值 −0.06 m；
右下显示前向 FDE 与 GT 位移幅度正相关 → 远距离场景误差绝对值天然更大。

**验证无系统性偏差**：

![预测偏差方向](figures/analysis_prediction_bias.png)

前向相关系数 0.978、侧向 0.927，散点紧贴 y=x 对角线 → **预测无系统偏差**。

### 2.4 复现纪律：全程留痕

| 实践 | 载体 |
|---|---|
| 每次口径/投影修正独立成文 | `METRIC_CONVENTION_FIX.md`、`PROJECTION_FIX.md` |
| 缺陷回归守卫 | `sync_to_github.sh` 中的 pinhole grep 拦截 |
| 可比性限制主动披露 | `PERFORMANCE_COMPARISON_REPORT.md` §5 |
| 全流程命令可复制 | `REPRODUCIBILITY.md` 含 smoke test |
| 版本演进留痕 | 10 个 commit，`bdbbe22` → `d27e119` |

---

## 第三部分：为什么比官方好 / 弱

### 3.1 数字对比（官方口径，500 样本）

> ⚠️ 本节表格为**本项目 label GT** 口径（2026-11-10 审计前）。**与论文直接可比的是官方
> GT 口径：ST-P3 0.209 / 0.444 / 0.809 / Avg 0.487，UniAD 0.292 / 0.840 / 1.808 / Avg 0.980。**
> 完整对照见 `RESULTS.md` 与 `GT_EQUIVALENCE_CHECK.md`。

**ST-P3 累积平均**

![ST-P3 对比](figures/metric_vs_paper_stp3.png)

| 指标 | 本复现 | 论文 | 差异 | 论文 FSDrive* |
|---|---|---|---|---|
| L2 @ 1s | **0.185** | 0.280 | **−34.0%** | 0.140 |
| L2 @ 2s | **0.404** | 0.520 | **−22.2%** | 0.250 |
| L2 @ 3s | **0.752** | 0.800 | **−6.0%** | 0.460 |
| **Avg** | **0.447** | 0.530 | **−15.6%** | 0.280 |

**UniAD 单时刻**

![UniAD 对比](figures/metric_vs_paper_uniad.png)

| 指标 | 本复现 | 论文 | 差异 | 论文 FSDrive* |
|---|---|---|---|---|
| L2 @ 1s | **0.262** | 0.400 | **−34.6%** | 0.180 |
| L2 @ 2s | **0.775** | 0.890 | **−12.9%** | 0.390 |
| L2 @ 3s | 1.707 | **1.600** | **+6.7%** | 0.770 |
| **Avg** | **0.915** | 0.960 | **−4.7%** | 0.450 |

**8 项中 5 项低于论文，3 项高于（官方 GT 口径：ST-P3 Avg 0.487 vs 0.530；UniAD Avg 0.980 vs 0.960；UniAD @3s 1.808 vs 1.600）。**

误差分布形态对比（我们的尾部更短）：

![误差累积分布](figures/metric_error_cdf.png)

### 3.2 「领先」的三类解释（按可信度排序）

#### 类别 A：口径与子集因素 —— 不代表方法优势，必须扣除 ⚠️

| 因素 | 具体表现 | 影响方向 |
|---|---|---|
| **评测子集偏移** | 500/4416 样本，仅覆盖 4 nuScenes logs (of 18 in the whole val pool)，取文件前 500 行未打乱。该子集速度中位数 **7.37 m/s**，全集为 6.33 m/s | 子集偏快 → 有利于高速段（占样本 60%）→ **可能虚高** |
| **样本量** | 500 vs 论文 6019，置信区间更宽 | 优势幅度可能被高估 |
| **val 池定义** | 本项目 4416 条（motion-rich 过滤，判据是 **3 秒位移 ≥ 0.5 m**，不是速度阈值），论文官方 6019 条 | 方向不确定 |
| **GT 未核对** | JSONL 内嵌 `label` 与官方 `gt_traj.pkl` 是否同坐标系，尚未验证 | **若不一致，全部 L2 对比失效** |

子集速度偏移的直接证据 —— 我们在高速段（占 60%）表现最好：

![速度分桶 ADE](figures/metric_speed_bucket.png)

#### 类别 B：可归因的技术因素 —— 定性合理，未经受控验证

| 因素 | 机制 | 支持证据 |
|---|---|---|
| **近端由确定性外推主导** | 推理时 `can_bus` 速度与目标方向是显式条件，近端轨迹主要由此外推，对视觉特征质量依赖低于远端 | 近端优势 35% ≫ 远端（3s 落后 6.7%），形态吻合 |
| **回归的归纳偏置** | 纯 SFT 直接回归 6 个坐标，不经视觉生成 token 空间。nuScenes 中近似匀速/匀转向场景占比高，直接回归可能比"先生成未来帧再决策"更稳定 | 与 5–10 m/s 桶 ADE 0.69 m（最优）一致 |
| **motion-rich 过滤** | 训练/评测均剔除静止与极低速样本，任务分布更集中 | 属数据选择，非方法优势，但与论文数据配方不同 |

预测幅度与 GT 的高度吻合（相关性 0.978）：

![Pred vs GT 位移](figures/metric_pred_vs_gt_disp.png)

> 严格因果验证需消融实验（同数据、同训练量下分别开关 CoT / 预训练 / hint）。
> **当前不具备该条件**，故上述均为假设。

#### 类别 C：与论文不可比的部分 —— 我们确实缺失

| 论文具备 | 本复现 | 影响 |
|---|---|---|
| collision rate 联合约束 | **完全未计算** | 见 3.4 |
| ego status（FSDrive* 行） | 无 | 与 FSDrive* 差 1.6–2.3 倍，不可直接比 |

---

### 3.3 为什么 3s 远端落后 —— 三个可能原因

![逐 waypoint 误差增长](figures/metric_per_waypoint_ci.png)

上图为误差随时域增长形态：3s 处是全曲线最陡的拐点，与唯一落后项（UniAD @3s）位置一致。

| 原因 | 机制 | 证据强度 |
|---|---|---|
| **缺 spatio-temporal CoT** | 论文先生成未来帧再决策，有显式前瞻机制；纯回归无 | 论文消融表显示 CoT 对 collision 改善 31%，对 L2 边际（0.98→0.96）→ **间接支持** |
| **训练充分度不足** | 3 epochs vs 论文 12 epochs；远端轨迹对容量与训练量更敏感 | 近端（1s）我们反超，远端落后 → 训练量差异在远端放大，形态吻合 |
| **远端安全性未优化** | 论文用 collision rate 联合约束轨迹；本复现仅优化 L2，远端 waypoint 可能"短而安全" | **未验证**，是最大的未知项 |

---

### 3.4 ⚠️ 最需要警惕的替代解释

> **L2 优于而 collision rate 未知，无法排除"预测更短更保守因而碰撞更少"的可能。**

论文 FSDrive 的 collision Avg 为 0.40。若本复现的轨迹整体偏短（尤其远端），
L2 会因"预测接近起点"而下降，但实际安全性可能更差。

![最差样本的轨迹形态](figures/analysis_failure_modes.png)

上图为 top-8 最差样本 —— 可见多处 Pred（红）明显短于 GT（绿），
尤其右下角样本 Pred 几乎停在原点而 GT 已前进数米。这类样本是上述替代解释的具体载体。

**当前证据不足以排除该可能**，因为：
1. collision rate 未计算
2. 有符号前向误差均值 −0.06 m（接近零）**略微缓解**这一担忧 —— 若系统性偏短，
   该值应显著为负。但这只是弱证据，不足以定论。

---

## 第四部分：对外表述建议

### ✅ 可以陈述

> 在 500 条 nuScenes val 子集上，按官方 `evaluation.py` 口径评测：
> ST-P3 Avg L2 **0.447 m**、UniAD Avg L2 **0.915 m**、ADE 0.752 m、FDE 1.707 m，
> 解析成功率 100%。作为参照，同口径下论文报告 ST-P3 Avg 0.530 m、UniAD Avg 0.960 m。
> 训练仅用 3 epoch SFT（论文为 32 epoch 视觉生成预训练 + 12 epoch 微调），
> 未使用 spatio-temporal CoT 与 ego status。

### ❌ 不可陈述

- "全面超越 FSDrive" / "性能优于论文方法"
- 任何未附限制条件的对比数字

### 必须同时标注

1. GT 一致性未与官方 `gt_traj.pkl` 核对
2. collision rate 未计算
3. 评测覆盖 500/4416 样本、4 nuScenes logs (of 18 in the whole val pool)，子集速度分布偏快
4. 上述对比为**方向性**，非严格同口径基准

---

## 第五部分：结论与下一步

### 结论

1. **可陈述**：在受限评测条件下、**按官方 GT** 评测，8 项对比中 5 项数值低于论文
   （ST-P3 Avg 0.487 vs 0.530；近端 1s / 2s 明显更低），3 项高于（UniAD Avg +2.1%、
   UniAD @3s +13.0%、ST-P3 @3s +1.1%）。
2. **不可陈述**：方法层面的优越性。现有证据（子集偏移、collision 为近似值、
   GT 差异根因未定位）不足以支撑。
3. **本复现的真实价值**不在于"打败论文"，而在于：
   - 补齐了论文未开源的可运行链路（数据构建 / 多卡训练 / 推理 / 评测）
   - 定位并修复了一个使模型完全失效的数据缺陷（mode collapse）
   - 主动修正了两处会扭曲结论的自身缺陷，并留痕
   - 建立了可复用的误差归因框架，定位了具体瓶颈（低速 under-shoot、前向主导、
     缺 LEFT/RIGHT 能力）

### 下一步（按对结论可信度的增益排序）

| 优先级 | 事项 | 增益 |
|---|---|---|
| 1 | 核对 GT 与官方 `gt_traj.pkl` 一致性 | **决定现有全部对比是否成立** |
| 2 | 补算 collision rate（官方 `obj_box_col`） | 排除 3.4 的替代解释 |
| 3 | 全量 4416 条评测 + 随机抽样敏感性分析 | 消除子集偏移与样本量质疑 |
| 4 | 修复 `get_lane_heading` 的 `log_token` bug 并重训 | 解锁 LEFT/RIGHT，补齐能力缺口 |
| 5 | 消融实验（开关 CoT / 视觉预训练 / hint） | 验证 3.2 类别 B 的假设 |

> 第 1、2 项完成前，任何"优于论文"的对外表述都不成立。这是**证据补全**，
> 不是继续调参 —— 优先级高于任何精度优化。

---

## 附：本文引用图表索引

| 章节 | 引用图 |
|---|---|
| 摘要 | `summary_poster.png` |
| 1.2 mode collapse 修复 | `qual_gallery_best_median_worst.png` |
| 1.3 口径修正 | `metric_vs_paper_stp3.png`、`qual_real_cam_overlay.png` |
| 2.2 可视化正确性 | `qual_6camera_surround.png`、`qual_by_scene.png`、`qual_by_speed.png` |
| 2.3 三层误差归因 | `analysis_axis_per_waypoint.png`、`metric_speed_bucket.png`、`analysis_axis_by_speed.png`、`analysis_failure_modes.png`、`analysis_outliers.png`、`analysis_prediction_bias.png` |
| 3.1 数字对比 | `metric_vs_paper_stp3.png`、`metric_vs_paper_uniad.png`、`metric_error_cdf.png` |
| 3.2 领先归因 | `metric_speed_bucket.png`、`metric_pred_vs_gt_disp.png` |
| 3.3 远端落后 | `metric_per_waypoint_ci.png` |
| 3.4 替代解释 | `analysis_failure_modes.png` |
