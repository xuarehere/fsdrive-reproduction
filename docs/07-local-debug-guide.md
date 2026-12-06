# 183 本机 VSCode 调试 + 推理指南

> **🆕 进阶教学手册提示**：配合 `.vscode/launch.json` 新增配置 `8.`~`11.` 的 **60 分钟全生命周期单步穿透实战指南** 已固化至 [`../dev/07-deep-learning-guide/02-vscode-1hour-debug-playbook/README.md`](../dev/07-deep-learning-guide/02-vscode-1hour-debug-playbook/README.md)，本文档保留原始环境建置记录。

> 建立时间：2026-11-04
> 适用机器：`<DEV-BOX>`（本机，RTX 3090 24GB，VSCode Remote-SSH 已连）
> 目的：在本机单步调试 Qwen2-VL-2B + LoRA 的推理链路，与 A100 上 v8 结果做回归对照。

---

## 0. 为什么要在这台机器上做

| | A100 机器 (<GPU-BOX>) | 本机 183 |
| --- | --- | --- |
| GPU | 3×A40 + 5×A100（**多人共用**，id 5/7 常被占） | RTX 3090 24GB，**独占** |
| 推理引擎 | vLLM（黑盒，无法下断点） | transformers + peft（**可单步**） |
| 迭代速度 | 起 vLLM 要几分钟 | 秒级起进程 |
| 适合 | 全量批量跑（14-20h） | 调试、看数据、学代码、单样本验证 |

**分工**：183 负责"看懂模型在干什么"，A100 负责"批量产指标"。

---

## 1. 环境（已建好）

```bash
# venv 在 NVMe 上（导入 torch 快很多）
python3
```

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| Python | 3.11.18 | uv 拉的 standalone CPython |
| torch | 2.5.1 (cu124) | 驱动 595.91.07，3090 = sm_86 ✓ |
| transformers | 4.49.0 | Qwen2-VL 支持 |
| peft | 0.14.0 | 加载 LoRA adapter |
| numpy | 1.26.4 | 对齐仓库 requirements.txt |

系统 python 是 3.14 且**没有 pip**，老 anaconda 是 3.6.4 —— 都别用。

激活：
```bash
source <VENV>/bin/activate
```

## 2. 资产（已从 A100 机器同步到本机）

| 内容 | 本机路径 | 大小 |
| --- | --- | --- |
| 基座模型 Qwen2-VL-2B-Instruct | `hf_cache/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49.../` | 4.2 GB |
| **训练好的 LoRA adapter**（19,840 样本 / r64 / loss 0.5419） | `models/adapter_fulldata/` | 282 MB |
| enriched val（4416 条，含 system/hints/GT） | `data/val_cot_motion_enriched.json` | 8.7 MB |
| A100 v8 的 500 条预测（做回归对照） | `data/results_a100_v8.jsonl` | 155 KB |
| val 所需 26496 张图（6 相机 × 4416） | `data/nuscenes_samples/CAM_*/` | 3.8 GB |

同步命令（可重跑）：
```bash
cd <REPO>
rsync -az --exclude='checkpoint-*' -e "ssh -p 22" \
  user@<GPU-BOX>:<REPO>/LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/ \
  models/adapter_fulldata/
```
```bash
# 图片（按 val json 里的 6 相机清单）
for cam in CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT; do
  rsync -az --files-from=data/images_list/$cam.txt -e "ssh -p 22" \
    user@<GPU-BOX>:<NUSCENES_ROOT>/samples/$cam/ data/nuscenes_samples/$cam/
done
```

> `data/` 和 `models/` 已在 `.gitignore` 里（5 GB 图片 + 282 MB adapter 不进 git）。

## 3. VSCode 怎么连

远程端已装好 VSCode Server（`~/.vscode-server/`，5 个版本），从本机 laptop：

```bash
# 在 laptop 的 ~/.ssh/config 加一段
Host fs183
  HostName <DEV-BOX>
  User sutpc
  IdentityFile ~/.ssh/id_rsa
```
然后 VSCode → Remote-SSH: Connect to Host → `fs183` → 打开 `<REPO>`。

**需要装的扩展**（远程侧，Extensions 面板搜 "Python" 安装）：

- `ms-python.python` — 解释器识别
- `ms-python.debugpy` — F5 调试器
- `ms-python.vscode-pytorch` — torch 变量查看

装完重启一次远程窗口。

### 解释器选择
`.vscode/settings.json` 已写死 `python.defaultInterpreterPath = python3`。
若右下角状态栏显示别的解释器 → `Ctrl+Shift+P` → `Python: Select Interpreter` → 选 `python3`。

## 4. 三个调试入口（`.vscode/launch.json`）

按 `F5` 选配置：

| 配置 | 作用 | 是否加载模型 |
| --- | --- | --- |
| **1. 看 prompt** | 打印送进模型的完整文本 + GT，秒级 | 否 |
| **2. 单样本推理 + 对照 v8** | **主力入口**，跑一条并和 A100 v8 同条预测对比 | 是 |
| 3. 裸基座（不挂 LoRA） | 看 adapter 到底加了什么 | 是 |
| 4. 跑 20 条 | 看整体指标趋势 | 是 |

配置 2 会在同一屏打印：

- 完整 prompt（system + user + hints）
- 模型原始输出
- 解析出的 6 个 waypoint
- GT、逐点 L2、ADE/FDE
- **和 A100 v8 的同一条预测的逐点差**（验证本机管线是否等价）

### 直接在终端跑（不用 VSCode）
```bash
source <VENV>/bin/activate
cd <REPO>

python dev/debug_infer_local.py --index 0 --dump_only        # 看 prompt
python dev/debug_infer_local.py --index 0 --compare_v8        # 跑推理
python dev/debug_infer_local.py --index 0 --no_adapter       # 裸基座
python dev/debug_infer_local.py --id <sample_id> --compare_v8 # 按 id 取样
```

## 5. 数据格式（看 prompt 就懂了）

一条 val 样本的字段：

| 字段 | 内容 |
| --- | --- |
| `id` | 样本 token |
| `images` | 6 张图绝对路径（CAM_FRONT/FRONT_LEFT/FRONT_RIGHT/BACK/BACK_LEFT/BACK_RIGHT） |
| `predict` / `label` | GT 轨迹字符串，6 个 (x,y)，0.5s 间隔，3s 总长 |
| `system` | planner 角色说明 + 输出格式约束 |
| `conversations[0]` | human：`<image>`×6 + 相机顺序 + **Current speed** + **Vehicle(vx,vy,yaw_rate)** + **Mission Goal** |
| `conversations[1]` | gpt：GT 轨迹 |
| `debug_speed/goal/rel_yaw` | 数值化的 speed / goal / 相对偏航 |

坐标：x = 横向（右正），y = 纵向（前正）。

**ChatML 格式是字面文本** `system\n...\nuser\n...\nassistant\n`，不是 `<|im_start|>` token —— 改 prompt 时千万别用错。

## 6. 常见问题

| 现象 | 原因 / 解法 |
| --- | --- |
| 断点不进、不生效 | launch.json 里已设 `justMyCode: false`；确认选对了配置 |
| `FileNotFoundError: 缺 N 张图` | 图片没同步全 → 重跑第 2 节的 rsync |
| CUDA OOM | `merge_and_unload()` 已合并 adapter  省显存；再不行 `--max_new_tokens` 调小 |
| 显存不够加载 | 3090 24GB 跑 2B bf16 约 6-8 GB，应该很宽裕 |
| 解释器报错找不到 | 远程侧没装 `ms-python.python` 扩展 |
| 导入 torch 很慢 | venv 已在 NVMe；若改到 /home/hdd4t 会慢很多 |

## 7. 实测结果（2026-11-04）

### 7.1 本机与 A100 v8 一致性 ✓

| 检查 | 结果 |
| --- | --- |
| 样本 0（静止帧） | 本机与 v8 **逐点完全一致**（差 0.0000 m） |
| 前 10 条平均逐点差 | 0.0000 / 0.0000 / 0.0000 / 0.0000 / 0.0240 / 0.0530 m（前 4 点零差异，后 2 点为 vLLM↔transformers 数值差） |
| 前 20 条本机指标 | ADE 0.7795 / FDE 1.8277（v8 500 条为 0.7522 / 1.7067，量级一致） |

**本地管线可信**，可以用它做单步调试和回归验证。

### 7.2 速度

- 单条约 **3 秒**（含 6 图预处理 + 128 token 贪心解码）
- 全 val 4416 条 ≈ **4 小时**，本机单卡即可，不必占 A100

### 7.3 分辨率口径（重要）

| 口径 | max_pixels | tokens/图 | 来源 |
| --- | --- | --- | --- |
| **训练** | 262144 | ~84 | `configs/sft_full_a100_fulldata.yaml` 的 `image_resolution: 262144` |
| **v8 推理** | 12845056 | ~1824 | processor 默认，vLLM 不覆盖 → 全分辨率 1600×900 |

本机默认用 **262144（训练口径）**，实测与 v8 的差异不随分辨率变化（因为模型不看图，见 `docs/08-*.md`）。

⚠️ 全分辨率 + transformers `sdpa` 会 **OOM**（视觉塔构造 `(1, 43776, 43776)` 掩码 → 展开到 16 头要 114 GiB）。
要跑全分辨率必须 `attn_implementation="flash_attention_2"`（与训练 `flash_attn: fa2` 一致），
但 flash-attn 预编译 wheel 来自 GitHub Release（Dao-AILab），**需用户确认后安装**。

### 7.4 下一步

- [x] 环境、资产、VSCode 配置就绪
- [x] 本机与 A100 v8 一致性验证通过
- [x] 发现模型不使用视觉信息（见 `docs/08-model-uses-text-not-vision.md`）
- [ ] 全 val 4416 条批量跑（本地 ~4h，或 A100 vLLM ~14-20h）
- [ ] 决定是否装 flash-attn（仅在需要精确复现 v8 全分辨率口径时才必要）

