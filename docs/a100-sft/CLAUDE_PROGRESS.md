# FSDrive A100 SFT — 项目进展（107 侧）

> **最后更新：2026-11-11**
> **本文 = 状态**（现在是什么）。**怎么做** 见 `dev/WORKFLOW.md`。**数字的取证与冲突清单** 见 `TASK_STATE.md` 与
> `dev/00-learn/11-career/02-事实与数字总账.md`。
> ⚠️ 三个文件角色不重叠，改动时只改对应的那一份。

---

## 0. 一句话现状

模型只训过**一轮**（2026-09-21 完成，19,840 样本 / LoRA r64 / loss 0.5419 / 1488 步 / 4h38m14s）。
之后所有工作都是**同一批 500 条预测**的重新统计（v9）+ 论文级图表产出 + 官方评测器复算。
**没有新的训练，没有新的推理。**

---

## 1. 已完成的工作

| # | 事项 | 状态 | 证据 |
|---|---|---|---|
| 1 | LoRA SFT 全流程（5×A100 DDP） | ✅ | `LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/` |
| 2 | mode collapse 定位与修复（62% → 解析率 100%） | ✅ | `dev/00-learn/04-inference-eval/03-mode-collapse根因.md` |
| 3 | 500 条全量推理（v8，崩溃韧性） | ✅ | `results_a100_v8.jsonl` + `.metrics.json` |
| 4 | 论文口径指标复算（v9，ST-P3 / UniAD） | ✅ | `results_v9_stp3_official/metrics_official_convention.json` |
| 5 | **官方评测器跑通 + collision rate**（本机首次） | ✅ | `results/official_metrics_local/metrics_official_convention.json` |
| 6 | **GT 等价性核对**（解释 0.447 vs 0.487） | ✅ | `results/official_metrics_local/gt_equivalence.json` |
| 7 | 坐标系约定错配修正 | ✅ | `dev/recompute_official_metrics.py` |
| 8 | 视觉消融（跨场景换图对照，证明模型不用图像） | ✅ | `docs/08-model-uses-text-not-vision.md`、`results/ablation_vision.json` |
| 9 | 论文级图表 225 张 + 视频 31 段 | ✅ | `dev/00-learn/04-inference-eval/06-图表视频产出清单.md` |
| 10 | 183 本机调试环境（与 A100 v8 一致性已验证） | ✅ | `docs/07-local-debug-guide.md` |
| 11 | **工作流治理**：单一真源 / 唯一同步脚本 / lint 守卫 | ✅ | `dev/WORKFLOW.md`、`tools/lint_paths.sh` |
| 12 | **全 val 4,416 条本机推理**（进行中，2026-11-11 起） | 🚧 | `results/local-full-val/`、`logs/infer_local_full.log` |

---

## 2. Checkpoint 与产物清单

| 东西 | 位置（107） | 大小 | 备注 |
|---|---|---|---|
| **LoRA adapter（已发布的那份）** | `LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/` | 282 MB | r=64 α=128，73,859,072 可训参数 |
| 训练集 | `LLaMA-Factory/data/train_cot_motion.json` | — | 19,840 条 |
| val（原始，无 hint） | `LLaMA-Factory/data/val_cot_motion_single.json` | — | 4,416 条 |
| val（enriched，推理输入） | `data/val_cot_motion_enriched.json` | 8.7 MB | 4,416 条 |
| 推理结果 | `results_a100_v8.jsonl` + `.metrics.json` | — | 500 条 |
| 官方口径指标 | `results_v9_stp3_official/`、`results_viz_v8_paper/` | — | label GT 口径 |
| 图表 / 视频 | `results_v9_stp3_official/`(35)、`results_viz_v8_paper/`(29)、`results_viz_v8_more/`(43)、`results_viz_cam_batch/`(30)、`results_focused_viz/`(73)、`results_videos_continuous_v4/`(12) | — | 合计 256 个文件 |
| 其它 checkpoint（**不要用**） | `saves/qwen2_vl-2b/sft_full_a100/`、`sft_lora_a40/`、`sft_lora_long/` | — | 早期实验，已归档 |

> **官方 GT（3.1 GB `tools/data/metrics/*.pkl`）只在 183**，NFS 已 99% 满，**绝不能拷到 107**。

---

## 3. 推理与评测结果

**对外口径用"官方 GT"那一组**（与论文可比）；label GT 那一组是内部诊断。

| 口径 | ST-P3 Avg | UniAD Avg | ST-P3 Collision | UniAD Collision |
|---|---|---|---|---|
| **官方 GT（与论文可比）** | **0.487 m** | **0.980 m** | 0.07 % | 0.80 % |
| 本项目 label GT（内部诊断） | 0.447 m | 0.915 m | — | — |
| 论文 FSDrive 2B | 0.53 m | 0.96 m | 0.17 % | 0.40 % |
| 论文 FSDrive\*（带 GT ego status） | 0.28 m | 0.45 m | 0.10 % | 0.16 % |

- 逐项对比论文：**5 项低于、3 项高于**（ST-P3@3s +1.1%、UniAD@3s +13.0%、UniAD Avg +2.1% 为劣）。
- ⚠️ **不可宣称超过论文**：500/4416 样本、仅覆盖 4 个 nuScenes log、模型不使用视觉、
  LoRA 3 epoch vs 论文 Full SFT + 32ep 视觉预训练。

---

## 4. 当前发现（结论性）

1. **模型不使用视觉** —— 跨场景换图（换成另一个真实场景的六路图）与换成纯黑的扰动幅度
   **统计上不可区分**（中位 3 cm，p=0.08）；抽掉 speed hint 则模型坍缩成唯一输出，
   且换图与否逐位相同。
   当前产物本质是「speed → trajectory」的文本回归器，属于 **ego 运动学基线**，不是视觉规划指标。
2. **GT 来源会移动 9% 的结论** —— 同一批预测、同一套聚合口径，只换 GT 源就 0.447 → 0.487。
   成因是未来位姿的积分/插值方式不同，不是取整误差（已证伪）。
3. **指标口径差一位会虚高 ~0.10 m** —— ST-P3 必须用累计均值 `[:2]/[:4]/[:6]`，
   用 `value[1:4]` 会漏掉 t=0.5 s 这个误差最小的点。
4. **lane heading 从未生效** —— `get_lane_heading` 读的 `rec['log_token']` 是 `None`，
   训练/验证的 goal 全是 FORWARD，模型不会区分 LEFT/RIGHT。

---

## 5. 已排除 / 不要再试的方向

| 方向 | 结论 | 依据 |
|---|---|---|
| 换采样参数（temperature/top_p/top_k） | 无效 —— 当前是贪心解码 `temperature=0.0, top_p=1.0, top_k=-1, max_tokens=128`，旧文档写的 0.1/0.1/10/2048 是过期信息 | `dev/infer_a100_v8.py` |
| 换 `max_pixels` 提升分辨率 | 对输出**完全无影响**（模型不看图） | 消融实测 |
| 重训以修 lane heading | **只修数据不够**：不改变"模型不看图"这个根本问题，且成本 ~5 h / 5×A100 | `docs/08-*.md` §4.3 |
| 在 107 上跑官方评测 | **跑不了**：官方 GT 3.1 GB 只在 183，且 NFS 99% 满 | `dev/WORKFLOW.md` §5 |
| 直接 `git checkout/restore/reset --hard/clean/stash` 修共享工作树 | **禁止**：会静默吃掉 VSCode 里未提交的改动 | `dev/WORKFLOW.md` §6.2 |
| 把 `LLaMA-Factory/data/train_cot_motion.json` 从 183 同步到 107 | **禁止**：183 跟踪的副本只有 262 条，会覆盖 107 的 19,840 条 | `tools/sync_to_107.sh` 排除项 |
| 把官方 GT pkl 推到 107 | **禁止**：3.1 GB，NFS 只剩 104 G | 同上 |

---

## 6. 当前问题（未解决）

| # | 问题 | 影响 |
|---|---|---|
| P1 | 模型不使用视觉 → 与论文不在同一赛道 | 论文可比性只能靠 L2 数值说明，不能靠方法 |
| P2 | 评测只覆盖 500/4416 条、4 个 nuScenes log | 结论受子集偏差限制 |
| P3 | 训练目标无视觉 token、spatio-temporal CoT 未被训练 | 无法复现论文的方法本身 |
| P4 | 两个 GitHub 仓（私有 FSDrive / 公开 fsdrive-reproduction）**尚未推送** | 作品集还没上线 |
| P5 | 107 上跑的还是旧代码（`tools/sync_to_107.sh` 被权限拦截，未执行） | 107 与 183 代码不同步 |

---

## 7. 下一步

| 优先级 | 动作 | 成本 | 谁执行 |
|---|---|---|---|
| ★1 | 全 val 4,416 条重测（**已在跑**，本机 transformers ~4 s/条） | ~4.9 h | Claude（本机，进行中） |
| ★2 | 全量预测出来后跑官方口径 + collision（`recompute_official_metrics.py --pred results/local-full-val/preds.jsonl --n 0`） | 10 min | Claude（183） |
| ★3 | `./tools/sync_to_107.sh` —— 把新工作流脚本同步到 107 | 1 min | **用户**（自动模式被拦） |
| ★4 | `./tools/release_public.sh` + `python tools/push_github.py` —— 发布两个仓 | 2 min | **用户**（需要 PAT 在 git 凭据库里） |
| ★5 | **条件化 speed-drop 重训**：30–50% 样本屏蔽 speed hint，强迫模型用图像 | ~5 h（5×A100） | Claude（107，需先同步） |
| ★6 | LoRA adapter 上传 HuggingFace Hub（`xuarehere/fsdrive-qwen2vl-lora`） | 10 min | 用户授权后 |
| 7 | 按 `docs/08-*.md` §4.3 补视觉监督 | 待定 | — |

> **★5 的坑（已在消融里踩到）**：把 hint **置零**会让模型坍缩成常数输出（唯一预测数 = 1）。
> 训练时应做**随机遮蔽/扰动**而不是全置零，并监控"预测多样性"，否则直接学出常数模型。

---

## 8. 文件 / 脚本索引（**当前**）

| 路径 | 用途 |
|---|---|
| `dev/env.sh` | 所有路径与主机的唯一定义处（机器自适应） |
| `dev/train_full_sft_a100.sh` | 训练入口（LoRA r64 / 3 ep / 19,840） |
| `dev/run_infer_a100.sh` | 推理入口（自动挑空闲卡 + 写 `run_meta.json`） |
| `dev/infer_a100_v8.py` | 推理实现（增量落盘，崩溃只损失 25 条） |
| `dev/enrich_val_with_hints.py` | 重建带 hint 的 val（推理输入） |
| `dev/build_sft_trainval.py` | 训练/验证集构建（**含 lane heading bug**，已知） |
| `dev/eval_official_convention.py` | ST-P3 / UniAD 口径自算 |
| `dev/recompute_official_metrics.py` | **官方评测器 + collision**（只在 183 跑） |
| `dev/diagnose_gt_equivalence.py` | GT 等价性核对（只在 183 跑） |
| `dev/debug_infer_local.py` | 本机单样本调试 + `--corrupt` 消融 |
| `dev/ablation_vision.py` | **视觉消融电池**（含跨场景换图对照，7 个条件一次跑完） |
| `dev/infer_local_batch.py` | **本机全量推理**（transformers，增量落盘，不占公共算力） |
| `tools/sync_to_107.sh` | **唯一的** 183→107 代码同步 + 版本戳 |
| `tools/fetch_results_107.sh` | 107→183 结果回收（`--tag` 支持） |
| `tools/remote_107.sh` | 远程 GPU 运维（`gpus/pick/run/tmux/rev/logs/exec`） |
| `tools/lint_paths.sh` | 9 条历史坑位回归检查 |
| `dev/_superseded/` | 12 个退役脚本隔离区（`git mv` + 清单） |

> 完整"任务 → 脚本"对照表见 `dev/WORKFLOW.md` §3。

---

## 9. 命令速查（改版：以脚本为准，不再手写卡号）

```bash
# —— 在 183（代码真源）——
source dev/env.sh                                  # 拿到全部路径变量
./tools/lint_paths.sh                              # 改完先跑，防回归
./tools/sync_to_107.sh                             # 同步代码到 107（带 .git_rev 戳）
./tools/remote_107.sh pick 4                       # 看 107 哪几张卡空闲
./tools/remote_107.sh tmux infer "TAG=v9 bash dev/run_infer_a100.sh"
./tools/remote_107.sh logs infer                   # 看日志
./tools/fetch_results_107.sh --tag v9              # 结果拉回 183
python dev/recompute_official_metrics.py          # 官方口径 + collision（183 专属）

# —— 在 107（GPU 盒）——
source dev/env.sh
TAG=v9 MAX_SAMPLES=500 bash dev/run_infer_a100.sh  # 自动挑卡、setsid 脱离、写 run_meta.json
tail -f logs/train_*_infer.log
```

> ⚠️ 不要再手写 `CUDA_VISIBLE_DEVICES=3,4,5,7` —— 107 是共享机器，拓扑来回变
> （实测 2026-11-10：0-2 为 A40 46G，3-7 为 A100 40G，8 张全部有 ≥30 G 空闲）。
> 一律用 `tools/remote_107.sh pick N` 或 `run_infer_a100.sh` 的自动探测。

---

## 10. 183 的 Claude Code 设置（2026-09-23 调整，已生效）

原设置导致单会话膨胀到 533k tokens，已改为：

| 项 | 值 |
|---|---|
| `autoCompact` | `true` |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | `1000000` |
| `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | `80` |
| `CLAUDE_CODE_AUTO_COMPACT_WINDOW` | `600000` |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | `128000` |
| `effortLevel` | `xhigh`（保留） |
| `CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS` | `true`（保留） |
