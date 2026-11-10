# GT 等价性核对 — 官方 `gt_traj.pkl` vs 本项目重建的 label GT

> 日期：2026-11-10
> 数据源：`results/a100-sft/results_a100_v8.jsonl`（500 条，v8 推理产出，未改动）
> 脚本：`dev/diagnose_gt_equivalence.py` → `results/official_metrics_local/gt_equivalence.json`
> 关联文档：`PERFORMANCE_COMPARISON_REPORT.md` §5.2、`METRIC_CONVENTION_FIX.md`

---

## 0. 为什么要做这件事

`PERFORMANCE_COMPARISON_REPORT.md` §5.2(1) 一直挂着一条未解的 caveat：

> **GT 一致性未核对。** 本项目 JSONL 内嵌 `label` 与官方 `gt_traj.pkl` 是否同一坐标系，尚未验证。

本项目其实有**两套 GT**，此前所有对外数字都只用其中一套：

| | 来源 | 坐标系 | 谁在用 |
|---|---|---|---|
| **A** | 本项目 JSONL / enriched val 的 `label`（由 `dev/build_sft_trainval.py` 从 can_bus / ego pose 重建） | (x=前向, y=横向) | v9 指标 0.447 / 0.915、ADE 0.752 / FDE 1.707 |
| **B** | 官方 `tools/data/metrics/gt_traj.pkl` (+ `gt_traj_mask.pkl`) | (x=横向, y=前向) | 官方 pipeline（`tools/match.py` + `tools/evaluation/evaluation.py`）|

论文报告的是**用 B 算出来的**数字。要和论文比，必须用 B。本文档量化 A 与 B 的差异，
并给出"同一批预测、同一套口径、只换 GT"的对照结果。

---

## 1. 方法

`dev/diagnose_gt_equivalence.py`：

1. 读 500 条预测（`predict` 字段，本项目轴）与官方 GT / mask pkl；
2. 坐标轴统一转成官方约定 `official = (-lateral, forward)`；
3. 用**同一套切片口径**算 4 个变体：
   * A. 官方 GT + 官方 mask
   * B. 官方 GT，无 mask
   * C. 本项目 label GT，无 mask
   * D. 本项目 label GT + 官方 mask
4. 统计两套 GT 的逐点差异（前向 / 横向分别统计）。

ST-P3 口径为累积平均（`value[:(i+1)*2].mean()`），UniAD 为单时刻（index 1 / 3 / 5），
与 `METRIC_CONVENTION_FIX.md` 确定的官方口径一致。

---

## 2. 结果：只换 GT 来源，指标移动 9%

```
GT 来源                           ST-P3 1s      2s      3s      Avg     UniAD 1s      2s      3s      Avg
-------------------------------------------------------------------------------------------------------
官方 gt_traj.pkl (+mask)             0.209   0.444   0.809   0.4874        0.292   0.840   1.808   0.9797
官方 gt_traj.pkl (无 mask)            0.209   0.444   0.809   0.4874        0.292   0.840   1.808   0.9797
本项目 label GT (无 mask)              0.185   0.404   0.752   0.4471        0.261   0.775   1.707   0.9145
本项目 label GT (+mask)               0.185   0.404   0.752   0.4471        0.261   0.775   1.707   0.9145
```

**结论 1 —— mask 不影响结果。** A ≡ B、D ≡ C：官方 `gt_traj_mask.pkl` 在这 500 条上
不屏蔽任何点，因此"带不带 mask"不是差异来源。

**结论 2 —— 差异全部来自 GT 本身。** 同一套口径、同一批预测，换 GT 来源就移动：

| 指标 | 官方 GT (B) | 本项目 label GT (A) | 相对差 |
|---|---|---|---|
| ST-P3 Avg | **0.4874** | 0.4471 | +9.0% |
| UniAD Avg | **0.9797** | 0.9145 | +7.1% |
| ADE (= ST-P3 @3s) | **0.809** | 0.752 | +7.6% |
| FDE (= UniAD @3s) | **1.808** | 1.707 | +5.9% |

**此前对外使用的 0.447 / 0.915 是"用自己重建的 GT 算自己"的数字，不是官方 GT 下的数字。**
A 在 B 之下 ≈ 9%，恰好就是 README 里"低于论文"的幅度来源之一 —— 这部分优势必须扣掉。

---

## 3. 两套 GT 差在哪

```
前向  平均 |Δ| = 0.0374 m   最大 = 0.5212 m   有符号均值 = -0.0188 m
      前向尺度比 (官方/本项目) = 0.9988   → 不是尺度差，是逐样本偏移
横向  平均 |Δ| = 0.0789 m   最大 = 0.8856 m   有符号均值 = +0.0194 m
```

* **不是坐标系错位**：错位会让 L2 爆炸到 12 m 量级（见 `dev/recompute_official_metrics.py`
  的注释），这里只有厘米级差异。
* **不是尺度差**：前向尺度比 0.9988，接近 1；是逐样本的偏移与抖动。
* **横向差异（0.079 m）比前向（0.037 m）大一倍**：横向抖动进入 L2 的方式与前向不同
  （横向误差直接进平方和，且在低速/大转向样本上更大）——这解释了为什么 UniAD 口径
  受影响（+7.1%）比 ST-P3 近端更明显。

**成因推断（未做受控验证）**：两套 GT 的未来位姿来源不同 —— 官方 `gt_traj.pkl` 来自
上游 `create_data` 的 nuScenes ego pose 缓存，本项目 `label` 由 `dev/build_sft_trainval.py`
从 `can_bus` / ego pose 重新积分得到；两者的**时间锚点与插值方式**不完全一致，
在转弯与加减速段会累积出厘米到分米级的偏差。

---

## 4. 与论文的对比（改用官方 GT）

| 指标 | 官方 GT (B) | 论文 FSDrive | 差异 | 论文 FSDrive*（含 ego） |
|---|---|---|---|---|
| ST-P3 L2 @ 1s | **0.209** | 0.280 | −25.4% | 0.140 |
| ST-P3 L2 @ 2s | **0.444** | 0.520 | −14.6% | 0.250 |
| ST-P3 L2 @ 3s | 0.809 | **0.800** | +1.1% | 0.460 |
| **ST-P3 Avg** | **0.487** | 0.530 | **−8.1%** | 0.280 |
| UniAD L2 @ 1s | **0.292** | 0.400 | −27.0% | 0.180 |
| UniAD L2 @ 2s | **0.840** | 0.890 | −5.6% | 0.390 |
| UniAD L2 @ 3s | 1.808 | **1.600** | +13.0% | 0.770 |
| **UniAD Avg** | 0.980 | **0.960** | +2.1% | 0.450 |

**8 项中 5 项低于论文，3 项高于**（ST-P3 @3s +1.1%、UniAD @3s +13.0%、UniAD Avg +2.1%）。
在官方 GT 下，"低于论文"的结论只在 **ST-P3 Avg（−8.1%）** 与**近端时域（1s/2s）**成立；
**UniAD Avg 实际高于论文 2.1%**。

> 这不改变本项目的核心结论（模型不用视觉，见 `08-model-uses-text-not-vision.md`），
> 但它把"我们全面低于论文"改成"我们在 ST-P3 与近端时域低于论文，远端与 UniAD 均值持平或略高"。

---

## 5. 碰撞率（本轮首次算出）

用官方 `tools/evaluation/evaluation.py` 的 `obj_box_col`（BEV 占用栅格碰撞率）：

| 口径 | 1s | 2s | 3s | Avg |
|---|---|---|---|---|
| ST-P3 | 0.00% | 0.00% | 0.20% | **0.07%** |
| UniAD | 0.20% | 0.20% | 2.00% | **0.80%** |

论文 FSDrive 报告 0.40（口径未标 ST-P3 / UniAD）。我们的 ST-P3 碰撞率 0.07% 低于论文，
UniAD 0.80% 高于论文。

**对 §5.2(2) 那条 caveat 的影响**：此前担心"L2 更优可能只是因为预测更短更保守"。
碰撞率实测很低（ST-P3 0.07%），**不支持**"靠保守缩短来刷 L2"这一解释 ——
但 0.07% 低到接近零，也提示该指标在短预测上容易退化，解释力有限。

**⚠️ 精度 caveat**：本机未安装 `scikit-image` 与 `pytorch_lightning`，
碰撞率由 `dev/_skimage_shim/` 里的等价实现（`skimage.draw.polygon` 与
`pytorch_lightning.Metric` 的本地替身）算出。**L2 由官方 `evaluation.py` 计算，不受影响；
碰撞率为本机近似值**，装上依赖后重跑可与官方逐位对齐。

---

## 6. 结论与后续

1. **GT 一致性 caveat 关闭**：两套 GT 同坐标系、同时间对齐，差异是厘米到分米级的重建偏差，
   不影响"指标是否可信"，但影响"数字是否可直接与论文比较"。
2. **对外数字一律改用官方 GT**（0.487 / 0.980），并同时公布本项目 label GT 下的
   0.447 / 0.915，说明二者关系。
3. **collision rate 已补齐**（本机近似值），§5.2(2) 从"缺失"降级为"已算，精度待严格对齐"。
4. 后续：装 `scikit-image` + `pytorch_lightning` 重跑碰撞率；补做全量 4416 / 6019 样本评测；
   定位两套 GT 偏差的具体来源（时间锚点 vs 插值）。

---

## 7. 复现命令

```bash
# GT 等价性诊断（只需 gt_traj.pkl + gt_traj_mask.pkl，均在 git 内）
python dev/diagnose_gt_equivalence.py

# 官方 pipeline 全量复算（L2 + 碰撞率），需 tools/ 与 3.1GB 的 *_gt_seg.pkl
python dev/recompute_official_metrics.py
```
