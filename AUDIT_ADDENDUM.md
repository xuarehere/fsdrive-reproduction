# AUDIT ADDENDUM — 2026-11-10

> 本文件是 `public_release/README.md` 的**增量补充**，记录 2026-11-10 一轮深度审计新增的事实。
> 三条新证据都会影响 README 现有表述，合并时以本文件为准。
>
> 复现脚本：`dev/recompute_official_metrics.py`（+ `dev/_skimage_shim/`）
> 结果落盘：`results/official_metrics_local/metrics_official_convention.json`
>
> **状态（2026-11-10 晚）**：新增 1 / 2 / 3 / 4 已合并进 `README.md`（headline 表格改用
> 官方 GT 的 0.487 / 0.980、collision 行补齐、训练条数与参数量口径收紧、
> shuffle 对照写入 known limitations）。新增 1 中"差异来自两位小数取整"的解释**已被证伪**，
> 改为 GT 来源差异（见下方更正框与 `docs/a100-sft/GT_EQUIVALENCE_CHECK.md`）。

---

## 新增 1 · 官方评测器现在能真正跑起来了（README "official evaluation" 表述需要精确化）

之前 README 说的 "official ST-P3 / UniAD evaluation" 指的是**我们自己按官方口径复算**，
因为**官方 `tools/evaluation/evaluation.py` 直接跑会得到 L2 = 12.36 m**（差 17 倍）。

### 根因：坐标系约定错配

| | 第 1 列 | 第 2 列 |
|---|---|---|
| 本项目数据（`dev/build_sft_trainval.py:129`） | **前向** | 横向 |
| 官方 `tools/data/metrics/gt_traj.pkl` | 横向 | **前向** |

两套约定互为转置。**L2 对同时转置的两者不变**，所以自报的 ADE/FDE 一直自洽；
但 **collision 依赖 ego box 朝向**，不转置必然算错。

实测证据：token `b10f0cd…` 官方 GT 第 2 列 = 0.158 / 0.445 / 1.097，
与本项目 label 第 1 列 = 0.15 / 0.42 / 1.05 一一对应。

喂官方评测器前必须做 `official = (-coord1, coord0)`。

### 修正后的官方评测器输出（500 条 val 子集）

| 口径 | 本仓库（官方评测器 + 官方 GT） | 本仓库（自算口径 + 本项目 label GT） | 论文 FSDrive(2B) |
|---|---|---|---|
| ST-P3 L2 Avg | **0.487 m** | 0.447 m | 0.53 m |
| UniAD L2 Avg | **0.980 m** | 0.915 m | 0.96 m |
| ST-P3 Collision Avg | **0.07 %** | — | 0.17 % |
| UniAD Collision Avg | **0.80 %** | — | 0.40 % |

> ⚠️ **本节原先把 0.447 / 0.98 的差异归因于"官方 GT 精度高于本地 label 的两位小数取整"——
> 这个解释是错的。** 两位小数取整的上界是 ±0.005 m/点，而实测两套 GT 的逐点差异是
> 前向平均 0.037 m、横向平均 0.079 m（最大 0.886 m），比取整误差大一个量级；
> 前向尺度比 0.9988，也不是尺度差。真实成因是**两套 GT 的未来位姿来源不同**
> （官方 `gt_traj.pkl` 来自上游 nuScenes ego pose 缓存；本项目 label 由 can_bus / ego pose
> 重新积分），差异集中在时间锚点与插值方式。核对脚本与完整数据：
> [`docs/a100-sft/GT_EQUIVALENCE_CHECK.md`](../docs/a100-sft/GT_EQUIVALENCE_CHECK.md)、
> `dev/diagnose_gt_equivalence.py`。
>
> README 表格已按"与论文可比"原则统一采用官方 GT 一列（0.487 / 0.980），并注明另一口径。

---

## 新增 2 · Collision rate 已经算出来了（README 第 99–100 行、263 行需要更新）

README 现在写着 "Collision rate was not computed (paper reports 0.40)" —— **这一条已经过时**。

- **UniAD 口径 Collision Avg = 0.80%**，论文 0.40% → **我们是论文的 2 倍**
- **ST-P3 口径 Collision Avg = 0.07%**，论文 0.17%

### 这组数字怎么解读（建议在 README 里直接说清楚）

**它恰好支持 README 的核心论点，而不是削弱它**：

> 论文报告 FSDrive 的 ST-P3 碰撞率只有 0.17%，而我们这套"不看图、只做 speed→trajectory 回归"的模型
> 打到 0.07%（比论文更低）。这说明**论文口径下的碰撞率本身就不太能区分"有没有用视觉"**——
> 一个纯运动学外推在 3 秒开环窗口里本来就很少撞。
> 反过来，UniAD 口径下我们是论文的 2 倍（0.80% vs 0.40%），说明**口径本身对结论的影响，
> 和模型有没有用视觉是同一量级的影响**。

换句话说，collision 补上之后，README 里"指标衡量了什么"这条主线反而更完整：
**L2 低 + 碰撞未知 → L2 低但碰撞高 2× → 说明单看 L2 无法判断轨迹是否安全**。

### 实现说明（诚实边界）

- collision 依赖 `skimage.draw.polygon` 的像素边界规则。本机/远程环境装不了 scikit-image，
  因此本轮用的是**自写的等价实现**（`dev/_skimage_shim/`，含语义自测）。
- **L2 由官方 `evaluation.py` 计算，严格**；collision 标注为「本机近似」。
- 装上 `scikit-image` 后重跑 `dev/recompute_official_metrics.py` 即可严格对齐。

---

## 新增 3 · 训练数字的精确表述（README 第 84 行 / REPRODUCE.md 第 41、68 行）

README 写 "19,849 motion-rich nuScenes train samples" —— 需要区分两个数：

| 数 | 值 | 含义 |
|---|---|---|
| 数据集条数 | 19,849 | `train_cot_motion` 里 motion-rich 过滤（3 秒位移 ≥ 0.5 m）后的样本总数 |
| **实际训练消费** | **19,840** | 496 step/epoch × 有效 batch 40 = 19,840/epoch（1488 步 ÷ 3 epoch，实测） |

差 9 条。**具体原因未核实**（构建脚本里确有 `except: continue` 会静默丢弃缺视觉 token 的样本，
但远程训练用的那份数据文件本机没有副本，无法直接验证就是它）。
**建议表述**："19,849 条训练样本，实际训练消费 19,840 条/epoch（1488 步 ÷ 3 epoch × 有效 batch 40）"，
并在 REPRODUCE.md 里注明两者的差值来源待查。

其余数字经产物核实**无误**，README/REPRODUCE 现在的写法可以保留：
- `final loss 0.5419` ✅（`models/adapter_fulldata/train_results.json`）
- `4 h 38 m` ✅（`train_runtime = 16694.8 s`）
- `loss 轨迹 1.0194 → 0.5382 → 0.5152 → 0.5419` ✅（`trainer_log.jsonl`）
- `rank 64 / 3 epochs / 5×A100` ✅（adapter 自带的 HF model card）

### 附带修正：LoRA 可训参数量

README/REPRODUCE 若引用了"9M (0.4%)"，需要改 —— 那是**错的**。
读 `adapter_model.safetensors` 的 JSON 头逐 tensor 求和：

| 模块 | 参数量 |
|---|---|
| gate_proj / up_proj / down_proj | 各 18,808,832 |
| q_proj / o_proj | 各 5,505,024 |
| k_proj / v_proj | 各 3,211,264 |
| **合计** | **73,859,072（73.86 M，占 2.1B 的 3.5%）** |

k/v 只有 q/o 的一半，因为 Qwen2-VL-2B 用 **GQA（2 组 KV head）**。
文档里的 9M 是按"只挂 2 个模块"估的，**低估了 8.2 倍**。

---

## 新增 4 · 一条尚未被消融排除的可能路径（诚实起见记一笔）

README 目前把"模型不用视觉"讲得比较确定。补充一条边界：

`docs/08` 的消融是**只改像素**（black / noise / 分辨率）。脚本里还实现了
`--corrupt shuffle`（把 6 张图换成**别的场景**的图），但**没有跑出结果**。

> 这个对照能区分两种情况：
> - 输出不变 → 模型确实完全忽略图像内容（当前结论）；
> - 输出改变 → 模型其实在读图像的**低阶统计量**（亮度、场景布局、纹理复杂度），
>   而不是语义。当前"换全黑/噪声输出不变"其实已经强烈指向"连低阶统计都没用"，
>   但 shuffle 对照可以把这条论证彻底闭合。

**建议**：把它作为 "known limitation / next experiment" 写进 README，
而不是留白——主动写出未做的对照，比被人问出来强。

---

## 附：本轮新增的可复现资产

| 资产 | 路径 |
|---|---|
| 官方评测器复算脚本（含坐标转置 + token 对齐校验） | `dev/recompute_official_metrics.py` |
| `skimage.draw.polygon` / `pytorch_lightning.Metric` 的本地等价实现 | `dev/_skimage_shim/` |
| 官方口径指标落盘 | `results/official_metrics_local/metrics_official_convention.json` |
| GT 等价性核对脚本 + 报告（本轮新增） | `dev/diagnose_gt_equivalence.py`、`docs/a100-sft/GT_EQUIVALENCE_CHECK.md` |
| 完整审计报告（21 处冲突定案） | *内部文档，不随本仓库发布* |
| 项目拆解图谱 / 简历条目 / 面试问答库 | *内部文档，不随本仓库发布* |
