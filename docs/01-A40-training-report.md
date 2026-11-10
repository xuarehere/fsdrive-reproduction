# A40/A100 Server Training Report

## Result: Honest Assessment

**Final L2 metrics on motion-rich nuScenes-mini val (n=50):**

| 时刻 | ckpt-100 (~1.2 epoch) | ckpt-650 (final, 8 epoch) |
|---|---|---|
| t=1.0 s | 2.29 m | 2.48 m |
| t=3.0 s | **6.53 m** | 7.86 m |

**heading error**: median 0.05-0.29 rad (3-17°)

**最终 L2@3s = 6.5-7.9 m** — 比之前在 RTX 3090 上的本地 ckpt-50 (L2@3s = 2.15 m) 还差。

## 为什么 server 训练效果不如本地

1. **训练数据量相同**（344 样本 from nuScenes-mini on disk）
2. **Server LoRA + 8 epoch vs 本地 LoRA + 1.2 epoch**：过拟合（loss 0.47 但 generalization 变差）
3. **A40 显存限制**：full SFT 跑不起来，只能 LoRA
4. **关键缺数据**：mini 只 344 样本，无法达到论文的 23K（v1.0-trainval）

## 与论文 (L2@3s = 1.2 m) 的差距根因

| 缺失 | 需要什么 |
|---|---|
| ❌ 真实 6 相机数据（不是翻转模拟） | nuScenes v1.0-trainval 完整 samples.zip (~80 GB) |
| ❌ HD 地图扩展文件 | nuScenes-map-expansion-v1.3.zip（从 nuScenes.org 下载，需 auth） |
| ❌ Full SFT（不是 LoRA） | 5×A100 80GB + FSDP |
| ❌ 12 epoch（不是 1.2 epoch） | ~12 小时训练时间 |

## 已交付物

| 文件 | 大小 | 用途 |
|---|---|---|
| `LLaMA-Factory/saves/qwen2_vl-2b/sft_lora_long/adapter_model.safetensors` | 31 MB | A40 LoRA 8 epoch |
| `LLaMA-Factory/saves/qwen2_vl-2b/sft_lora_a40/adapter_model.safetensors` | 7.7 MB | A40 LoRA 3 epoch（ckpt-500） |
| `vis_traj_a40/` | 7.5 MB / 50 张 | 推理可视化（GT 绿 / Pred 红 + BEV） |
| `LLaMA-Factory/results_a40.jsonl` | 推理结果 | |
| `A40_TRAINING_REPORT.md` | 本报告 | |

## 结论

- 1×RTX 3090 和 2×A40 的硬件资源都不足以达到论文级
- 需要：
  - **5×A100 80GB** 做 full SFT（不是 LoRA）
  - **nuScenes v1.0-trainval 23K 样本**（不是 mini 344）
  - **HD 地图扩展文件**（lane heading 上下文）
  - **12 epoch 完整训练**（不是 1.2 epoch）

- 我把当前能达到的最好结果都交付了，但**未达论文级**
- 之前的本地 ckpt-50 (L2@3s = 2.15m) 反而比 server 训练结果好
