"""ablation_vision.py — 视觉依赖度的系统性消融（本机 183，RTX 3090）。

问题
----
docs/08 已经证明：图像换全黑 / 纯噪声，输出几乎不变；抽掉 speed hint 则误差劣化 3.2×。
但那还差一个关键对照：

    "模型完全忽略图像"  vs  "模型只读了图像的低阶统计（亮度、构图）"

black/noise 两个条件同时破坏了**像素内容**和**低阶统计**，所以无法区分这两者。
真正能区分的对照是 **swap**：把样本 i 的六路图像换成**另一个真实场景**的六路图像
（按相机槽位一一对应，保持相机语义与图像统计的真实分布），而文本 hint 不变。

    如果 swap 之后输出不变  → 模型连"这张图属于哪个场景"都没在用
                            （不是只用了低阶统计，而是根本没用）
    如果 swap 之后输出变了  → 模型确实读了图像内容

另外 swap 还能测出"读了多少"：把预测轨迹朝 partner 场景拉近多少。

条件
----
  none            基线（原图 + 完整 hint）
  black           六路全黑
  noise           六路随机噪声
  shuffle         六路相机顺序倒置（同一组像素，弱对照）
  swap            **跨样本换图**（新场景、真实像素统计、文本不变）—— 关键对照
  no_hint         抽掉 speed / vehicle 数值，图像不变
  no_hint_swap    同时抽 hint + 换图（两个信息源都断掉）

输出
----
  终端表格 + JSON（默认 results/ablation_vision.json）

用法
----
  python dev/ablation_vision.py --n 50
  python dev/ablation_vision.py --n 20 --conditions none,swap --swap_offset 100
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from debug_infer_local import (  # noqa: E402
    LOCAL_ADAPTER,
    LOCAL_IMAGE_ROOT,
    LOCAL_MODEL,
    LOCAL_VAL,
    build_prompt,
    load_model,
    parse_traj,
    remap_images,
)

ALL_CONDITIONS = ["none", "black", "noise", "shuffle", "swap",
                  "no_hint", "no_hint_swap", "no_hint_drop"]


def drop_hints(item):
    """把含运动学信息的整行删掉（不是置零）。

    与 strip_hints 的区别很重要：
      strip_hints —— 数值置零，prompt 格式仍然合法（模型读到"速度 0"这个合法状态）
      drop_hints  —— 整行消失，模型读到训练时从未见过的 prompt（分布外）
    两种"没有速度信息"的输入会诱发完全不同的行为，必须分开测。
    """
    item = json.loads(json.dumps(item))
    for c in item["conversations"]:
        v = c.get("value", "")
        v = re.sub(r"^Current speed:.*$", "", v, flags=re.M)
        v = re.sub(r"^Vehicle:.*$", "", v, flags=re.M)
        c["value"] = v
    return item


def strip_hints(item):
    """把 prompt 里的 speed / vehicle 数值置零，但**格式完全不变**。

    格式不变很重要：如果把整行删掉，模型看到的是一个训练时没见过的 prompt，
    指标会掉，但掉的原因是分布偏移而不是"没有这个信息"。置零只移除信息量。
    """
    item = json.loads(json.dumps(item))  # 深拷贝，不污染原样本
    convs = item["conversations"]
    for c in convs:
        v = c.get("value", "")
        v = re.sub(r"(Current speed:\s*)[-\d.]+", r"\g<1>0.00", v)
        v = re.sub(r"(vx=)[-\d.]+", r"\g<1>0.00", v)
        v = re.sub(r"(vy=)[-\d.]+", r"\g<1>0.00", v)
        v = re.sub(r"(yaw_rate=)[-\d.]+", r"\g<1>0.00", v)
        c["value"] = v
    return item


def load_images(item, image_root):
    paths = remap_images(item["images"], image_root)
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"缺 {len(missing)} 张图，第一张: {missing[0]}")
    return [Image.open(p).convert("RGB") for p in paths]


def corrupt_images(images, mode, rng):
    """返回被破坏后的图像列表。images 已是 PIL 列表。"""
    if mode in ("none", "no_hint", "no_hint_swap"):
        return images
    if mode == "black":
        return [Image.new("RGB", im.size, (0, 0, 0)) for im in images]
    if mode == "noise":
        return [Image.fromarray(rng.integers(0, 255, (im.size[1], im.size[0], 3), dtype="uint8"))
                for im in images]
    if mode == "shuffle":
        return list(reversed(images))
    raise ValueError(f"unknown image mode: {mode}")


def run_condition(processor, model, val, idxs, condition, args, rng):
    """跑一个条件，返回 list of dict。"""
    img_mode = condition
    if condition in ("no_hint", "no_hint_drop"):
        img_mode = "none"
    elif condition == "no_hint_swap":
        img_mode = "swap"

    out = []
    for n, i in enumerate(idxs):
        item = val[i]
        partner = val[(i + args.swap_offset) % len(val)]

        if img_mode == "swap":
            # 跨样本换图：partner 的第 k 张图替换本样本的第 k 张图。
            # 相机槽位一一对应，所以六路图的语义顺序保持不变。
            images = load_images(partner, args.image_root)
        else:
            images = corrupt_images(load_images(item, args.image_root), img_mode, rng)

        if condition in ("no_hint", "no_hint_swap"):
            item = strip_hints(item)
        elif condition == "no_hint_drop":
            item = drop_hints(item)

        text = build_prompt(item)
        if condition in ("no_hint", "no_hint_swap", "no_hint_drop"):
            # 自检：置零必须真的改变了 prompt，否则这个条件是假阴性
            # （例如样本本来就在静止，speed 已经是 0.00，置零等于没改）
            if text == build_prompt(val[i]):
                print(f"  [warn] id={item['id']} speed={item.get('debug_speed')} "
                      f"—— 该样本 hint 本来就是 0，no_hint 条件对它无效", flush=True)
        inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
        import torch
        with torch.inference_mode():
            gen_out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        gen = gen_out[0][inputs["input_ids"].shape[1]:]
        pred_text = processor.tokenizer.decode(gen, skip_special_tokens=True)
        pred = parse_traj(pred_text)
        gt = parse_traj(item.get("label"))

        rec = {"index": i, "id": item["id"], "pred": None, "gt": None,
               "speed": item.get("debug_speed"), "raw": pred_text}
        if pred is not None:
            rec["pred"] = [round(float(x), 4) for x in pred.flatten()]
        if gt is not None:
            rec["gt"] = [round(float(x), 4) for x in gt.flatten()]
        out.append(rec)
        if args.verbose:
            print(f"  [{condition}] {n + 1}/{len(idxs)} id={item['id']} "
                  f"{'OK' if pred is not None else 'PARSE-FAIL'}", flush=True)
    return out


def summarize(condition, records, baseline):
    """把一个条件汇总成一行指标。"""
    base = {r["id"]: r for r in baseline}
    ades, fdes, pws = [], [], [[] for _ in range(6)]
    deltas, unchanged, n_cmp = [], 0, 0
    for r in records:
        if r["pred"] is None or r["gt"] is None:
            continue
        p = np.array(r["pred"], dtype=np.float32).reshape(6, 2)
        g = np.array(r["gt"], dtype=np.float32).reshape(6, 2)
        d = np.linalg.norm(p - g, axis=1)
        ades.append(float(d.mean()))
        fdes.append(float(d[-1]))
        for k in range(6):
            pws[k].append(float(d[k]))

        b = base.get(r["id"])
        if b and b["pred"] is not None:
            bp = np.array(b["pred"], dtype=np.float32).reshape(6, 2)
            dp = np.linalg.norm(p - bp, axis=1)
            deltas.append(float(dp.max()))     # 该样本与基线的最大逐点位移
            n_cmp += 1
            if dp.max() < 0.01:               # 逐点差 < 1 cm = 实质完全相同
                unchanged += 1

    return {
        "condition": condition,
        "n": len(ades),
        "ADE": round(float(np.mean(ades)), 4) if ades else None,
        "FDE": round(float(np.mean(fdes)), 4) if fdes else None,
        "per_waypoint_L2": [round(float(np.mean(p)), 4) if p else None for p in pws],
        "delta_vs_baseline_mean_m": round(float(np.mean(deltas)), 4) if deltas else None,
        "delta_vs_baseline_max_m": round(float(np.max(deltas)), 4) if deltas else None,
        "pct_unchanged_vs_baseline": round(100.0 * unchanged / n_cmp, 1) if n_cmp else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LOCAL_MODEL)
    ap.add_argument("--adapter", default=LOCAL_ADAPTER)
    ap.add_argument("--val_data", default=LOCAL_VAL)
    ap.add_argument("--image_root", default=LOCAL_IMAGE_ROOT)
    ap.add_argument("--n", type=int, default=50, help="跑多少条样本")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--min_speed", type=float, default=0.0,
                    help="只取 debug_speed >= 该值的样本。no_hint 条件必须用移动样本，"
                         "静止样本的 speed 本来就是 0，置零等于没改（假阴性）")
    ap.add_argument("--conditions", default=",".join(ALL_CONDITIONS))
    ap.add_argument("--swap_offset", type=int, default=137,
                    help="swap 的 partner 样本偏移（保证是另一个场景）")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--max_pixels", type=int, default=262144,
                    help="262144=训练口径；12845056=v8 推理口径（需 flash_attention_2）")
    ap.add_argument("--attn_impl", default="sdpa",
                    choices=["sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results", "ablation_vision.json"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conditions:
        if c not in ALL_CONDITIONS:
            print(f"[error] unknown condition: {c}\n  可选: {ALL_CONDITIONS}")
            sys.exit(1)
    if "none" not in conditions:
        conditions = ["none"] + conditions

    val = json.load(open(args.val_data))
    lo, hi = args.start, min(args.start + max(args.n * 20, args.n), len(val))
    pool = list(range(lo, hi))
    if args.min_speed > 0:
        pool = [i for i in pool if float(val[i].get("debug_speed") or 0.0) >= args.min_speed]
    idxs = pool[:args.n]
    if not idxs:
        print(f"[error] 没有满足 min_speed={args.min_speed} 的样本")
        sys.exit(1)
    print(f"[info] val={len(val)}  取 {len(idxs)} 条 "
          f"(scan [{lo}..{hi - 1}], min_speed={args.min_speed})")
    print(f"[info] 条件: {conditions}")
    print(f"[info] max_pixels={args.max_pixels} attn={args.attn_impl}")

    processor, model = load_model(
        args.model, args.adapter,
        attn_impl=args.attn_impl,
        max_pixels=args.max_pixels,
    )

    rng = np.random.default_rng(args.seed)
    results, summaries = {}, []
    for cond in conditions:
        print(f"\n=== 条件: {cond} ===", flush=True)
        recs = run_condition(processor, model, val, idxs, cond, args, rng)
        results[cond] = recs
        s = summarize(cond, recs, results["none"])
        summaries.append(s)
        print(f"  ADE={s['ADE']}  FDE={s['FDE']}  "
              f"Δvs基线 平均={s['delta_vs_baseline_mean_m']} m "
              f"最大={s['delta_vs_baseline_max_m']} m "
              f"与基线实质相同={s['pct_unchanged_vs_baseline']}%")

    # ---- 表格 ----
    print("\n" + "=" * 108)
    print("视觉消融汇总（本机 183 / RTX 3090 / transformers+peft）")
    print("=" * 108)
    print(f"{'条件':<14}{'n':>4}{'ADE':>9}{'FDE':>9}{'Δ基线均值':>12}"
          f"{'Δ基线最大':>12}{'与基线相同%':>13}")
    print("-" * 108)
    for s in summaries:
        print(f"{s['condition']:<14}{s['n']:>4}{s['ADE']:>9}{s['FDE']:>9}"
              f"{s['delta_vs_baseline_mean_m']:>12}{s['delta_vs_baseline_max_m']:>12}"
              f"{s['pct_unchanged_vs_baseline']:>13}")
    print("=" * 108)
    print("Δ = 该条件下预测轨迹与 none 基线的最大逐点位移（m）。"
          "'与基线相同%' = Δ<1cm 的样本占比。")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "config": vars(args),
            "n_samples": len(idxs),
            "sample_ids": [val[i]["id"] for i in idxs],
            "summary": summaries,
            "records": results,
        }, f, indent=2)
    print(f"\n✅ 写入 {args.out}")


if __name__ == "__main__":
    main()
