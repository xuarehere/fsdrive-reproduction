"""183 本机 (RTX 3090) 单样本推理调试脚本。

与 dev/infer_a100_v8.py 的区别：
  - 用 transformers + peft 直接跑，而不是 vLLM —— 可以下断点单步执行；
  - 单样本/少样本交互式使用，输出完整 prompt / 原始生成 / 解析结果 / ADE-FDE；
  - 支持 --compare_v8 与 A100 上 v8 的同一条预测做回归对照，确认本机管线一致。

用法：
  # 只看 prompt，不加载模型（秒级，学习数据格式用）
  python dev/debug_infer_local.py --index 0 --dump_only

  # 真正跑一次推理
  python dev/debug_infer_local.py --index 0 --compare_v8

  # 跑一批并统计指标（仍走 transformers，慢但准）
  python dev/debug_infer_local.py --n 20 --metrics
"""
import argparse
import json
import os
import re
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 训练/推理时用的 ChatML 模板 —— 字面 "system\n...\nuser\n...\nassistant\n"，不是 <|im_start|> token
PROMPT_TEMPLATE = (
    "system\n{system}\n"
    "user\n{images_str}{user}\n"
    "assistant\n"
)

LOCAL_MODEL = os.path.join(
    REPO_ROOT, "hf_cache", "hub", "models--Qwen--Qwen2-VL-2B-Instruct",
    "snapshots", "895c3a49bc3fa70a340399125c650a463535e71c",
)
LOCAL_ADAPTER = os.path.join(REPO_ROOT, "models", "adapter_fulldata")
LOCAL_VAL = os.path.join(REPO_ROOT, "data", "val_cot_motion_enriched.json")
LOCAL_V8 = os.path.join(REPO_ROOT, "data", "results_a100_v8.jsonl")
LOCAL_IMAGE_ROOT = os.path.join(REPO_ROOT, "data", "nuscenes_samples")
REMOTE_IMAGE_PREFIX = "/nfs/xujr/py/datasets/nuScenes/samples"


def parse_traj(s):
    """和 infer_a100_v8.py 完全一致的解析逻辑，便于结果对比。"""
    if s is None:
        return None
    last = s.rfind("Trajectory:")
    if last < 0:
        return None
    body = s[last + len("Trajectory:"):].lstrip()
    if body.startswith("["):
        depth = 0
        end = -1
        for i, c in enumerate(body):
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end > 0:
            body = body[1:end]
    else:
        body = body.split("\n")[0]
    nums = re.findall(r"-?\d+(?:\.\d+)?", body)
    if len(nums) < 12:
        return None
    return np.array([(float(nums[2 * i]), float(nums[2 * i + 1])) for i in range(6)], dtype=np.float32)


def remap_images(paths, image_root):
    """把远端 /nfs 路径换成本机路径；找不到就原样返回（会报错，提示数据没拷全）。"""
    out = []
    for p in paths:
        rel = p[len(REMOTE_IMAGE_PREFIX):].lstrip("/") if p.startswith(REMOTE_IMAGE_PREFIX) else os.path.basename(p)
        out.append(os.path.join(image_root, rel))
    return out


def build_prompt(item):
    """构造与训练时完全一致的 prompt。断点打在 images_str 之前即可看最终文本。"""
    images_str = "".join(["<|image_pad|>"] * len(item["images"]))
    user = item["conversations"][0]["value"]
    system = item.get("system", "")
    return PROMPT_TEMPLATE.format(system=system, images_str=images_str, user=user)


def load_model(model_path, adapter_path, dtype="bfloat16", attn_impl="sdpa",
               max_pixels=None, min_pixels=None):
    """加载基座 + LoRA adapter。返回 (processor, model)。

    max_pixels 决定图像被缩放到多大 —— 这是本项目最关键的口径开关：
      * 262144      = 训练时的设置（configs 里 image_resolution: 262144），约 84 tokens/图
      * 12845056    = v8 推理时的设置（processor 默认，全分辨率 1600x900），约 1824 tokens/图
    全分辨率下 transformers 的 SDPA 会为视觉塔构造 (1, N_patch, N_patch) 掩码而爆显存，
    必须配 flash_attention_2（和训练一致）。
    """
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from peft import PeftModel

    torch_dtype = getattr(torch, dtype)
    print(f"[model] base    = {model_path}", flush=True)
    print(f"[model] adapter = {adapter_path}", flush=True)
    print(f"[model] attn    = {attn_impl}", flush=True)

    processor = AutoProcessor.from_pretrained(model_path)
    if max_pixels:
        processor.image_processor.max_pixels = max_pixels
        print(f"[model] max_pixels = {max_pixels}", flush=True)
    if min_pixels:
        processor.image_processor.min_pixels = min_pixels
    if hasattr(processor, "tokenizer") and hasattr(processor, "image_processor"):
        # 同步给 processor 的其他入口
        processor.max_pixels = max_pixels or processor.image_processor.max_pixels

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch_dtype, attn_implementation=attn_impl, device_map="cuda:0"
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()  # 合并权重，省显存也更快；调试时可注释掉
        print("[model] LoRA adapter merged into base", flush=True)
    model.eval()
    return processor, model


def generate_one(processor, model, item, image_root, max_new_tokens=128, corrupt="none"):
    """跑一条样本并返回 (原始文本, 预测轨迹, GT轨迹)。

    corrupt: none=原图 / black=全黑 / noise=随机噪声 / shuffle=打乱顺序
      —— 用来检验模型到底看不看图像（图像不变则输出不变 => 模型主要靠 speed 等 hint 推理）
    """
    import torch
    from PIL import Image

    image_paths = remap_images(item["images"], image_root)
    missing = [p for p in image_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"缺 {len(missing)} 张图，第一张: {missing[0]}\n"
            f"先跑: rsync 图片到 {image_root}"
        )

    images = [Image.open(p).convert("RGB") for p in image_paths]
    if corrupt == "black":
        images = [Image.new("RGB", im.size, (0, 0, 0)) for im in images]
    elif corrupt == "noise":
        import numpy as _np
        images = [Image.fromarray(_np.random.randint(0, 255, (im.size[1], im.size[0], 3), dtype="uint8"))
                  for im in images]
    elif corrupt == "shuffle":
        images = list(reversed(images))
    # 手动拼 ChatML 纯文本，与训练和 v8 推理完全一致（不用 processor.apply_chat_template）
    text = build_prompt(item)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    # 去掉 prompt 部分，只留新生成
    gen = out[0][inputs["input_ids"].shape[1]:]
    pred_text = processor.tokenizer.decode(gen, skip_special_tokens=True)
    return pred_text, parse_traj(pred_text), parse_traj(item.get("label"))


def load_v8_map(path):
    """A100 v8 的 500 条结果，做本机回归对照用。"""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r["id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LOCAL_MODEL)
    ap.add_argument("--adapter", default=LOCAL_ADAPTER)
    ap.add_argument("--val_data", default=LOCAL_VAL)
    ap.add_argument("--v8_results", default=LOCAL_V8)
    ap.add_argument("--image_root", default=LOCAL_IMAGE_ROOT)
    ap.add_argument("--index", type=int, default=0, help="按 val 列表下标取样")
    ap.add_argument("--id", default=None, help="按 sample id 取样（优先于 --index）")
    ap.add_argument("--n", type=int, default=1, help="连续跑多少条")
    ap.add_argument("--metrics", action="store_true", help="跑完统计 ADE/FDE")
    ap.add_argument("--compare_v8", action="store_true", help="和 A100 v8 同一条结果对照")
    ap.add_argument("--dump_only", action="store_true", help="只打印 prompt 与 GT，不加载模型")
    ap.add_argument("--no_adapter", action="store_true", help="不挂 LoRA，跑裸基座")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--attn_impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"],
                    help="全分辨率(默认 12845056)必须用 flash_attention_2，否则视觉塔掩码 OOM")
    ap.add_argument("--max_pixels", type=int, default=262144,
                    help="图像缩放上限像素。262144=训练口径；12845056=v8 推理口径(全分辨率)")
    ap.add_argument("--min_pixels", type=int, default=3136)
    ap.add_argument("--corrupt", default="none",
                    choices=["none", "black", "noise", "shuffle"],
                    help="破坏图像以检验模型是否真的用图像（black/noise/shuffle）")
    args = ap.parse_args()

    val = json.load(open(args.val_data))
    print(f"[info] val 样本数 = {len(val)}")

    if args.id:
        idxs = [i for i, v in enumerate(val) if v["id"] == args.id]
        if not idxs:
            print(f"[error] 找不到 id={args.id}")
            sys.exit(1)
        start = idxs[0]
    else:
        start = args.index
    idxs = list(range(start, min(start + args.n, len(val))))

    v8_map = load_v8_map(args.v8_results) if args.compare_v8 else {}

    processor, model = None, None
    if not args.dump_only:
        # 模型只加载一次，放在循环外（否则每条样本都会重新加载）
        processor, model = load_model(
            args.model, None if args.no_adapter else args.adapter,
            attn_impl=args.attn_impl,
            max_pixels=args.max_pixels,
            min_pixels=args.min_pixels,
        )

    all_preds, all_gts, all_ids = [], [], []
    for i in idxs:
        item = val[i]
        print("\n" + "=" * 78)
        print(f"[sample] index={i} id={item['id']}")
        print(f"[meta]   speed={item.get('debug_speed')} goal={item.get('debug_goal')} "
              f"rel_yaw={item.get('debug_rel_yaw')}")
        print("=" * 78)

        prompt_text = build_prompt(item)
        print("\n--- PROMPT (送进模型的完整文本) ---")
        print(prompt_text)
        print("--- END PROMPT ---\n")
        print("--- GT (label) ---")
        print(item.get("label"))

        if args.dump_only:
            continue

        pred_text, pred, gt = generate_one(
            processor, model, item, args.image_root, args.max_new_tokens, corrupt=args.corrupt
        )
        all_preds.append(pred)
        all_gts.append(gt)
        all_ids.append(item["id"])
        print("\n--- MODEL OUTPUT (raw) ---")
        print(pred_text)
        print("--- PARSED ---")
        print("pred:", None if pred is None else np.round(pred, 3).tolist())
        print("gt  :", None if gt is None else np.round(gt, 3).tolist())
        if pred is not None and gt is not None:
            d = np.linalg.norm(pred - gt, axis=1)
            print(f"per-wp L2: {np.round(d, 3).tolist()}")
            print(f"ADE={d.mean():.4f}  FDE={d[-1]:.4f}")

        if v8_map and item["id"] in v8_map:
            ref = v8_map[item["id"]]
            print("\n--- 对照 A100 v8 (vLLM, 同一 adapter) ---")
            print("v8 raw:", ref["predict"])
            v8p = parse_traj(ref["predict"])
            if v8p is not None and pred is not None:
                d = np.linalg.norm(v8p - pred, axis=1)
                print(f"本机 vs v8 逐点差: {np.round(d, 4).tolist()}")
                print(f"本机 vs v8 ADE差 = {abs(np.linalg.norm(pred-gt,axis=1).mean() - np.linalg.norm(v8p-gt,axis=1).mean()):.4f} m")
        elif args.compare_v8:
            print(f"[info] v8 结果里没有 id={item['id']}（v8 只覆盖前 500 条）")

    if args.metrics and not args.dump_only:
        # 和 v8 的 compute_metrics 口径完全一致，便于直接对比
        ade_list, fde_list, pw = [], [], [[] for _ in range(6)]
        for p, g in zip(all_preds, all_gts):
            if p is None or g is None:
                continue
            d = np.linalg.norm(p - g, axis=1)
            ade_list.append(float(d.mean()))
            fde_list.append(float(d[-1]))
            for k in range(6):
                pw[k].append(float(d[k]))
        print("\n" + "=" * 60)
        print(f"[metrics] 样本 {len(all_preds)} 条, 可评估 {len(ade_list)} 条")
        if ade_list:
            print(f"[metrics] ADE = {np.mean(ade_list):.4f} m")
            print(f"[metrics] FDE = {np.mean(fde_list):.4f} m")
            print(f"[metrics] 逐点 L2 (0.5s..3.0s): "
                  f"{[round(float(np.mean(p)), 4) for p in pw]}")
            print("[metrics] A100 v8 参考: ADE = 0.7522  FDE = 1.7067 (500 条子集)")
        print("=" * 60)


if __name__ == "__main__":
    main()
