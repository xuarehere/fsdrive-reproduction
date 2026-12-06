"""FSDrive 全生命周期源码拆机单步调试脚本 (183 本机 RTX 3090 教学专用)。

与 dev/debug_infer_local.py 的关系：
  - 复用其 PROMPT_TEMPLATE / parse_traj / remap_images / build_prompt / load_v8_map，零重复造轮子；
  - 专为 VSCode 单步断点教学设计，提供三个独立生命周期阶段：
      1) --stage input      : 纯 CPU (~1s)，剖析 nuScenes 输入、坐标三重约定与 Processor 张量化；
      2) --stage infer      : GPU 单卡 (~6.2GB)，剖析 Qwen2-VL GQA、73.86M LoRA 合并与首 Token Logits；
      3) --stage compare_p4 : GPU 单卡，同场对照 adapter_fulldata vs adapter_p4_visual_grounded 的视觉接地能力。

用法示例：
  python dev/debug_lifecycle_teardown.py --stage input --index 35
  python dev/debug_lifecycle_teardown.py --stage infer --index 35
  python dev/debug_lifecycle_teardown.py --stage compare_p4 --index 35
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from PIL import Image

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from debug_infer_local import (  # noqa: E402
    LOCAL_ADAPTER,
    LOCAL_IMAGE_ROOT,
    LOCAL_MODEL,
    LOCAL_V8,
    LOCAL_VAL,
    REPO_ROOT,
    build_prompt,
    load_v8_map,
    parse_traj,
    remap_images,
)

LOCAL_ADAPTER_P4 = os.path.join(REPO_ROOT, "models", "adapter_p4_visual_grounded")
LOCAL_P4_PREDS = os.path.join(REPO_ROOT, "results", "val_p4_grounded_4416", "preds.jsonl")


def select_sample(val, index=35, sample_id=None):
    """按 sample_id 或下标选取样本。"""
    if sample_id:
        for i, item in enumerate(val):
            if item["id"] == sample_id:
                return i, item
        raise ValueError(f"未找到 id={sample_id}")
    if index < 0 or index >= len(val):
        raise IndexError(f"index={index} 越界，有效范围 [0, {len(val) - 1}]")
    return index, val[index]


def load_rgb_images(item, image_root, swap_item=None):
    """读取 6 路环视图像；若提供 swap_item 则替换为对方场景图像。"""
    target = swap_item if swap_item is not None else item
    paths = remap_images(target["images"], image_root)
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"缺少图像文件: {missing[0]}")
    return paths, [Image.open(p).convert("RGB") for p in paths]


def drop_kinematic_hints(item):
    """生成去除速度与车辆状态 Hint 的对抗样本（不修改原样本字典）。"""
    copied = json.loads(json.dumps(item))
    text = copied["conversations"][0]["value"]
    text = re.sub(r"^Current speed:.*$\n?", "", text, flags=re.M)
    text = re.sub(r"^Vehicle:.*$\n?", "", text, flags=re.M)
    copied["conversations"][0]["value"] = text
    return copied


def inspect_input_stage(item, idx, args):
    """阶段一：输入数据构造、坐标系陷阱验证与 Processor 张量化（纯 CPU，0 显存）。"""
    print("=" * 80)
    print(f"[STAGE 1 · INPUT TEARDOWN] sample index={idx}, id={item['id']}")
    print("  [目标 Goal]    消灭经纬度漂移与静帧污染，产出车体局部系多模态标准张量")
    print("  [输入 Input]   6路 1600x900 JPG + 全局速度(vx,vy) + 局部真值坐标")
    print("  [处理 Process] 四元数旋转投影检验 -> ChatML拼接 -> AutoProcessor缩放切块")
    print("  [输出 Output]  input_ids (1, L) + pixel_values (7488, 1176) + 1872 视觉槽位")
    print("=" * 80)

    user_text = item["conversations"][0]["value"]
    m_v = re.search(r"Vehicle:\s*vx=([-\d.]+)\s*m/s,\s*vy=([-\d.]+)\s*m/s,\s*yaw_rate=([-\d.]+)", user_text)
    vx, vy, yaw_rate = (float(m_v.group(1)), float(m_v.group(2)), float(m_v.group(3))) if m_v else (0.0, 0.0, 0.0)  # 实际速度：通过二维向量的模长公式（勾股定理）
    speed_from_vec = math.hypot(vx, vy) #  vx, vy 两者各自的平方后，求根号。    关键结论：输入的 vx, vy 是地球全局坐标系，而 yaw_rate=+0.13 表示车头正在向左拐；
    gt_traj = parse_traj(item.get("label")) # 

    # BREAKPOINT-PHASE-1A: 悬停查看 user_text, vx/vy(全局系) 与 gt_traj(局部系 (forward, left))
    print(f"[1.1 动力学检验] debug_speed={item.get('debug_speed'):.4f} m/s | "
          f"hypot(vx={vx:.2f}, vy={vy:.2f})={speed_from_vec:.2f} m/s | yaw_rate={yaw_rate:+.2f} rad/s")
    print("[1.2 坐标系核验] Prompt字面写 (x=right, y=forward)，但 build_sft_trainval.py 实算输出为 (coord0=forward, coord1=left):")
    if gt_traj is not None:
        official_traj = np.stack([-gt_traj[:, 1], gt_traj[:, 0]], axis=1)
        print(f"     样本标签前3点 (forward, left)  : {np.round(gt_traj[:3], 2).tolist()}")
        print(f"     官方评测轴   (-left, forward)  : {np.round(official_traj[:3], 2).tolist()}")

    img_paths, images = load_rgb_images(item, args.image_root)
    prompt_text = build_prompt(item)

    # BREAKPOINT-PHASE-1B: 悬停查看 prompt_text 中的 6 个 <|image_pad|> 与 ChatML 字面模板
    print(f"\n[1.3 图像规模] 共 {len(images)} 路环视相机，原始尺寸={images[0].size}")
    print("[1.4 ChatML Prompt 预览]\n" + "-" * 40 + "\n" + prompt_text + "\n" + "-" * 40)

    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model)
    processor.image_processor.max_pixels = args.max_pixels
    processor.image_processor.min_pixels = args.min_pixels

    inputs = processor(text=[prompt_text], images=images, return_tensors="pt")
    input_ids = inputs["input_ids"]
    image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    n_img_tokens_in_text = int((input_ids == image_token_id).sum().item())
    grid_thw = inputs["image_grid_thw"]
    expected_merged_tokens = int(((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]) // 4).sum().item())

    # BREAKPOINT-PHASE-1C: 检查 input_ids, pixel_values, image_grid_thw 张量形状与视觉 token 数量对齐
    print("\n[1.5 Processor 张量化结果 (max_pixels=%d)]" % args.max_pixels)
    print(f"     input_ids.shape      = {tuple(input_ids.shape)} (总序列长度={input_ids.shape[1]})")
    print(f"     pixel_values.shape   = {tuple(inputs['pixel_values'].shape)} (patch展平向量)")
    print(f"     image_grid_thw       = {grid_thw.tolist()} (每图 [t, h_patch, w_patch])")
    print(f"     <|image_pad|> (id={image_token_id}) 出现次数 = {n_img_tokens_in_text}, "
          f"2x2合并后应占视觉token数 = {expected_merged_tokens}")
    assert n_img_tokens_in_text == expected_merged_tokens, "视觉占位符与合并网格数不匹配！"


def inspect_lora_and_config(model_path, adapter_path, attn_impl, max_pixels, min_pixels):
    """分步加载基座并剖析 GQA 配置与 LoRA 参数精确结构。"""
    import torch
    from transformers import AutoConfig, AutoProcessor, Qwen2VLForConditionalGeneration
    from peft import PeftModel

    cfg = AutoConfig.from_pretrained(model_path)
    # BREAKPOINT-PHASE-2A: 查看 Qwen2-VL 真实结构参数 (12 Q头 : 2 KV头, head_dim=128, FFN=8960)
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    print("\n[2.1 基座配置核验 (Qwen2-VL-2B-Instruct)]")
    print(f"     hidden_size={cfg.hidden_size}, layers={cfg.num_hidden_layers}, intermediate_size={cfg.intermediate_size}")
    print(f"     GQA: Q_heads={cfg.num_attention_heads}, KV_heads={cfg.num_key_value_heads} "
          f"(共享比 {cfg.num_attention_heads // cfg.num_key_value_heads}:1, head_dim={head_dim}, d_kv={cfg.num_key_value_heads * head_dim})")
    print(f"     M-RoPE sections={cfg.rope_scaling.get('mrope_section')} | vocab_size={cfg.vocab_size}")
    print(f"     Vision Tower: depth={cfg.vision_config.depth}, embed_dim={cfg.vision_config.embed_dim}, "
          f"patch={cfg.vision_config.patch_size}, merge={cfg.vision_config.spatial_merge_size}")

    processor = AutoProcessor.from_pretrained(model_path)
    processor.image_processor.max_pixels = max_pixels
    processor.image_processor.min_pixels = min_pixels

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation=attn_impl, device_map="cuda:0"
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        trainable_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
        total_params = sum(p.numel() for p in model.parameters())
        # BREAKPOINT-PHASE-2B: 在合并前核验 73,859,072 LoRA 参数与第0层矩阵形状
        print(f"\n[2.2 LoRA 挂接核验 ({os.path.basename(adapter_path)})]")
        print(f"     LoRA 参数={trainable_params:,} / 总参数={total_params:,} ({trainable_params / total_params * 100:.2f}%)")
        layer0 = model.base_model.model.model.layers[0]
        print(f"     layer0 q_proj.lora_B={tuple(layer0.self_attn.q_proj.lora_B['default'].weight.shape)}, "
              f"k_proj.lora_B={tuple(layer0.self_attn.k_proj.lora_B['default'].weight.shape)}, "
              f"gate_proj.lora_B={tuple(layer0.mlp.gate_proj.lora_B['default'].weight.shape)}")
        model = model.merge_and_unload()
        print("     [ok] merge_and_unload() 完成: W = W0 + (alpha/r) * (B @ A)")
    model.eval()
    return processor, model


def inspect_infer_stage(item, idx, args):
    """阶段二与阶段三：Transformer 前向首步 Logits 剖析、自回归解码与轨迹精度核验。"""
    import torch

    print("=" * 80)
    print(f"[STAGE 2 & 3 · INFER & OUTPUT TEARDOWN] sample index={idx}, id={item['id']}")
    print("  [目标 Goal]    融合360°视觉与动力学先验，以73.86M LoRA自回归生成轨迹并验证精度")
    print("  [输入 Input]   Qwen2-VL-2B基座 + LoRA权重 + input_ids/pixel_values张量")
    print("  [处理 Process] merge_and_unload无损合并 -> ViT替换 -> GQA/M-RoPE前向 -> 贪心解码 -> parse_traj")
    print("  [输出 Output]  首步Logits分布 + 文本Trajectory + 强类型矩阵 (6,2) + ADE/FDE误差")
    print("=" * 80)

    adapter_path = None if args.no_adapter else args.adapter
    processor, model = inspect_lora_and_config(
        args.model, adapter_path, args.attn_impl, args.max_pixels, args.min_pixels
    )
    _, images = load_rgb_images(item, args.image_root)
    prompt_text = build_prompt(item)
    inputs = processor(text=[prompt_text], images=images, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        # 单步前向计算：获取 Prefill 结束后最后一个位置的词表概率分布
        prefill_out = model(**inputs, use_cache=True)
        next_token_logits = prefill_out.logits[0, -1, :].float()
        probs = torch.softmax(next_token_logits, dim=-1)
        top5_probs, top5_ids = torch.topk(probs, k=5)

    print("\n[2.3 首步 Prefill 前向输出 Logits Top-5 (下一步待生成 Token)]")
    print(f"     prefill_out.logits.shape = {tuple(prefill_out.logits.shape)} (batch, seq_len, vocab_size)")
    for rank, (tid, p) in enumerate(zip(top5_ids.tolist(), top5_probs.tolist()), start=1):
        tok_str = processor.tokenizer.decode([tid])
        print(f"     Top-{rank}: id={tid:<6d} token={tok_str!r:<14s} prob={p:.4f}")

    # BREAKPOINT-PHASE-2C: 悬停查看 prefill_out.logits 形状与首步预测概率分布，随后执行完整自回归生成
    with torch.inference_mode():
        out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)

    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    pred_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
    pred = parse_traj(pred_text)
    gt = parse_traj(item.get("label"))

    # BREAKPOINT-PHASE-3: 查看自回归完整输出 pred_text、正则解析后的 (6,2) 矩阵 pred 与误差
    print("\n[3.1 自回归文本输出与正则解析]")
    print(f"     生成 token 数 = {len(gen_ids)}")
    print(f"     pred_text     = {pred_text}")
    print(f"     pred shape    = {None if pred is None else pred.shape}")
    if pred is not None and gt is not None:
        l2 = np.linalg.norm(pred - gt, axis=1)
        print(f"     逐点 L2 (0.5s..3.0s) = {np.round(l2, 4).tolist()}")
        print(f"     ADE = {l2.mean():.4f} m | FDE = {l2[-1]:.4f} m")

    v8_map = load_v8_map(args.v8_results)
    if item["id"] in v8_map:
        v8_pred = parse_traj(v8_map[item["id"]]["predict"])
        if v8_pred is not None and pred is not None:
            diff = np.linalg.norm(v8_pred - pred, axis=1)
            print(f"     vs A100-v8 逐点差异 = {np.round(diff, 4).tolist()} m")


def run_condition(processor, model, item, swap_item, image_root, max_new_tokens, cond):
    """在指定干预条件下运行单条推理。"""
    import torch

    cur_item = drop_kinematic_hints(item) if cond == "drop_hints" else item
    _, images = load_rgb_images(cur_item, image_root, swap_item=swap_item if cond == "swap" else None)
    text = build_prompt(cur_item)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]
    pred_text = processor.tokenizer.decode(gen, skip_special_tokens=True)
    return pred_text, parse_traj(pred_text)


def inspect_compare_p4_stage(item, idx, val, args):
    """对比 adapter_fulldata 与 adapter_p4_visual_grounded 在图像干预与去 Hint 下的响应差异。"""
    import gc
    import torch

    swap_idx = (idx + 137) % len(val)
    swap_item = val[swap_idx]
    gt = parse_traj(item.get("label"))

    print("=" * 80)
    print(f"[STAGE 3 · VISUAL GROUNDING ABLATION] index={idx} vs swap_partner={swap_idx}")
    print("  [目标 Goal]    用受控干预实验定量诊断模型是'看图开车'还是'只看车速盲猜'")
    print("  [输入 Input]   同一动态样本 + 三类刺激(none原图 / swap跨场景换图 / drop_hints去速度)")
    print("  [处理 Process] 依次加载 fulldata 与 p4_visual_grounded，对比换图/去Hint下的轨迹偏移")
    print("  [输出 Output]  各干预条件ADE与相对none偏移量(证明视觉灵敏度提升幅度)")
    print("=" * 80)

    adapters = [
        ("fulldata", args.adapter),
        ("p4_visual_grounded", LOCAL_ADAPTER_P4),
    ]
    conditions = ["none", "swap", "drop_hints"]

    for tag, adp_path in adapters:
        if not os.path.exists(adp_path):
            print(f"[skip] 缺少适配器: {adp_path}")
            continue
        processor, model = inspect_lora_and_config(
            args.model, adp_path, args.attn_impl, args.max_pixels, args.min_pixels
        )
        base_pred = None
        print(f"\n>>> 模型 [{tag}] ({os.path.basename(adp_path)})")
        for cond in conditions:
            txt, traj = run_condition(processor, model, item, swap_item, args.image_root, args.max_new_tokens, cond)
            if cond == "none":
                base_pred = traj
            ade = float(np.linalg.norm(traj - gt, axis=1).mean()) if (traj is not None and gt is not None) else float("nan")
            delta_none = (
                float(np.linalg.norm(traj - base_pred, axis=1).mean())
                if (traj is not None and base_pred is not None)
                else float("nan")
            )
            # BREAKPOINT-PHASE-3B: 比较 fulldata 与 p4 在 swap(换图) 和 drop_hints(去速度) 下的轨迹偏移
            print(f"  [{cond:<10s}] ADE={ade:.3f}m | 相对none偏移={delta_none:.3f}m | 输出={txt}")

        del model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="input", choices=["input", "infer", "compare_p4"])
    ap.add_argument("--model", default=LOCAL_MODEL)
    ap.add_argument("--adapter", default=LOCAL_ADAPTER)
    ap.add_argument("--val_data", default=LOCAL_VAL)
    ap.add_argument("--v8_results", default=LOCAL_V8)
    ap.add_argument("--image_root", default=LOCAL_IMAGE_ROOT)
    ap.add_argument("--index", type=int, default=35, help="默认样本35 (7.63m/s 动态左转场景)")
    ap.add_argument("--id", default=None)
    ap.add_argument("--no_adapter", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--attn_impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--min_pixels", type=int, default=3136)
    args = ap.parse_args()

    with open(args.val_data, "r", encoding="utf-8") as f:
        val = json.load(f)
    idx, item = select_sample(val, index=args.index, sample_id=args.id)

    if args.stage == "input":
        inspect_input_stage(item, idx, args)
    elif args.stage == "infer":
        inspect_infer_stage(item, idx, args)
    elif args.stage == "compare_p4":
        inspect_compare_p4_stage(item, idx, val, args)


if __name__ == "__main__":
    main()
