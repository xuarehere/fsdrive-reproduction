"""infer_local_batch.py — 在 183 本机上跑全量 val 推理（transformers + peft）。

为什么需要它
------------
v8 的 500 条推理跑在 107 的共享 GPU 上，而"评测只覆盖 500/4416 样本、仅 4 个
nuScenes log"是当前结论最大的短板。本机有一张独占的 RTX 3090，transformers 路径
约 3 s/条 → 全 val 4416 条约 4 小时，**不占用任何公共算力**。

与 dev/infer_a100_v8.py 的关系
-------------------------------
两者共用同一套 prompt 构造与轨迹解析（这里直接 import，避免两处实现漂移），
区别只在推理后端：

    infer_a100_v8.py    vLLM + LoRA, TP=4, 批量, 跑在 107
    infer_local_batch.py transformers + peft, 单卡, 跑在 183

一致性已验证：前 10 条本机与 A100 v8 平均逐点差 0.0000/0.0000/0.0000/0.0000/
0.0240/0.0530 m（见 docs/07-local-debug-guide.md）。

输出
----
  <out>/preds.jsonl        每行一条 {id, predict, label, speed, ...}
  <out>/metrics.json       ADE / FDE / per-waypoint L2 / ST-P3 / UniAD

崩溃韧性
--------
增量落盘（每 --flush_every 条 flush 一次），中断最多损失一个 flush 窗口；
配合 tmux/nohup 使用，SSH 断开不影响。

用法
----
  python dev/infer_local_batch.py --out results/local-full
  python dev/infer_local_batch.py --start 0 --max_samples 100 --out results/local-test
"""
import argparse
import json
import os
import sys
import time

import numpy as np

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


def load_images(item, image_root):
    from PIL import Image

    paths = remap_images(item["images"], image_root)
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"缺 {len(missing)} 张图，第一张: {missing[0]}")
    return [Image.open(p).convert("RGB") for p in paths]


def compute_metrics(records):
    """与 infer_a100_v8.py 口径一致的 ADE/FDE/per-waypoint L2 + ST-P3 / UniAD。

    ST-P3 用官方累计均值 value[:2]/[:4]/[:6]；UniAD 用单点 value[1]/[3]/[5]。
    （value[1:4]/value[1:6] 是错的口径，会漏掉 t=0.5s 并虚高约 0.10 m。）
    """
    ades, fdes, pws = [], [], [[] for _ in range(6)]
    n_parse_fail = 0
    for r in records:
        p, g = r.get("_pred"), r.get("_gt")
        if p is None or g is None:
            n_parse_fail += 1
            continue
        d = np.linalg.norm(p - g, axis=1)
        ades.append(float(d.mean()))
        fdes.append(float(d[-1]))
        for k in range(6):
            pws[k].append(float(d[k]))

    if not ades:
        return {"n": len(records), "n_parsed": 0, "n_parse_fail": n_parse_fail}

    pw = [float(np.mean(p)) for p in pws]
    stp3 = {
        "L2_1s": float(np.mean(pw[0:2])),
        "L2_2s": float(np.mean(pw[0:4])),
        "L2_3s": float(np.mean(pw[0:6])),
    }
    stp3["Avg"] = float(np.mean([stp3["L2_1s"], stp3["L2_2s"], stp3["L2_3s"]]))
    uniad = {"L2_1s": pw[1], "L2_2s": pw[3], "L2_3s": pw[5]}
    uniad["Avg"] = float(np.mean([uniad["L2_1s"], uniad["L2_2s"], uniad["L2_3s"]]))

    return {
        "n": len(records),
        "n_parsed": len(ades),
        "n_parse_fail": n_parse_fail,
        "ADE": float(np.mean(ades)),
        "FDE": float(np.mean(fdes)),
        "per_waypoint_L2": pw,
        "ST_P3": stp3,
        "UniAD": uniad,
        "unique_predictions": len({tuple(map(tuple, np.round(r["_pred"], 4).tolist()))
                                   for r in records if r.get("_pred") is not None}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LOCAL_MODEL)
    ap.add_argument("--adapter", default=LOCAL_ADAPTER)
    ap.add_argument("--val_data", default=LOCAL_VAL)
    ap.add_argument("--image_root", default=LOCAL_IMAGE_ROOT)
    ap.add_argument("--out", default="results/local-full")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--max_pixels", type=int, default=262144,
                    help="262144=训练口径；12845056=v8 推理口径(需 flash_attention_2)")
    ap.add_argument("--attn_impl", default="sdpa",
                    choices=["sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--flush_every", type=int, default=25)
    ap.add_argument("--resume", action="store_true",
                    help="续跑：跳过 out/preds.jsonl 里已有的 id")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "preds.jsonl")
    metrics_path = os.path.join(args.out, "metrics.json")

    val = json.load(open(args.val_data))
    lo = args.start
    hi = args.end if args.end is not None else len(val)
    if args.max_samples is not None:
        hi = min(hi, lo + args.max_samples)
    idxs = list(range(lo, hi))
    print(f"[info] val={len(val)}  取 [{lo}..{hi - 1}] 共 {len(idxs)} 条")
    print(f"[info] out={out_path}")

    done_ids = set()
    if args.resume and os.path.exists(out_path):
        for line in open(out_path):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                # 只有真正产出了预测的才算完成；空 predict（上次 CUDA 崩溃留下的）必须重跑
                if r.get("predict"):
                    done_ids.add(r["id"])
            except Exception:
                pass
        print(f"[info] resume: 已完成 {len(done_ids)} 条，跳过")

    processor, model = load_model(
        args.model, args.adapter,
        attn_impl=args.attn_impl,
        max_pixels=args.max_pixels,
    )

    import torch

    fmode = "a" if (args.resume and os.path.exists(out_path)) else "w"
    t0 = time.time()
    n_done = 0
    with open(out_path, fmode) as fout:
        for n, i in enumerate(idxs):
            item = val[i]
            if item["id"] in done_ids:
                continue
            try:
                images = load_images(item, args.image_root)
                text = build_prompt(item)
                inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                         do_sample=False)
                gen = out[0][inputs["input_ids"].shape[1]:]
                pred_text = processor.tokenizer.decode(gen, skip_special_tokens=True)
                pred = parse_traj(pred_text)
                gt = parse_traj(item.get("label"))
            except Exception as e:  # 单条失败不该拖垮整批
                msg = str(e)
                is_cuda_fatal = "CUDA" in msg or "cuda" in msg
                print(f"[error] index={i} id={item.get('id')}: {msg}", flush=True)
                pred_text, pred, gt = "", None, None
                if is_cuda_fatal:
                    # CUDA 上下文已损坏，继续跑只会每条都失败 → 中止，交给 --resume 续
                    print("[fatal] CUDA 上下文已损坏，中止本轮；重启时加 --resume 从断点续跑", flush=True)
                    fout.flush()
                    raise SystemExit(3)

            rec = {
                "id": item["id"],
                "predict": pred_text,
                "label": item.get("label"),
                "speed": item.get("debug_speed"),
                "goal": item.get("debug_goal"),
                "index": i,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done += 1
            if n_done % args.flush_every == 0:
                fout.flush()
                # 长跑时主动回收显存，避免碎片化导致的 CUDA 崩溃
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                el = time.time() - t0
                rate = n_done / el
                print(f"[{n_done}/{len(idxs)}] {el / 60:.1f} min  {rate:.3f} samp/s  "
                      f"剩余 {(len(idxs) - n_done) / max(rate, 1e-9) / 60:.1f} min", flush=True)

        fout.flush()

    # ---- 指标 ----
    records = []
    for line in open(out_path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        r["_pred"] = parse_traj(r.get("predict"))
        r["_gt"] = parse_traj(r.get("label"))
        records.append(r)

    m = compute_metrics(records)
    m["out"] = out_path
    m["val_data"] = args.val_data
    m["max_pixels"] = args.max_pixels
    m["runtime_sec"] = round(time.time() - t0, 1)
    with open(metrics_path, "w") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"样本 {m['n']}  可解析 {m['n_parsed']}  失败 {m['n_parse_fail']}")
    if m["n_parsed"]:
        print(f"ADE = {m['ADE']:.4f} m    FDE = {m['FDE']:.4f} m")
        print(f"逐点 L2: {[round(x, 4) for x in m['per_waypoint_L2']]}")
        print(f"ST-P3  (label GT): {({k: round(v, 4) for k, v in m['ST_P3'].items()})}")
        print(f"UniAD  (label GT): {({k: round(v, 4) for k, v in m['UniAD'].items()})}")
        print(f"唯一预测轨迹数: {m['unique_predictions']}")
    print("=" * 60)
    print(f"✅ {out_path}\n✅ {metrics_path}")


if __name__ == "__main__":
    main()
