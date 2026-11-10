"""Direct vLLM inference for A100 full-data LoRA — v6.

Approach: use llm.generate() with raw text prompt + multi_modal_data.
vllm auto-handles image placeholder tokens (Qwen2-VL uses <|vision_start|>{N×<|image_pad|>}<|vision_end|>).

The text prompt uses the ChatML format that LLaMA-Factory's qwen2_vl template
produces: <system>\n...<user>\n...<assistant>\n.
"""
import argparse, json, os, re, sys, time
import numpy as np

SYSTEM = (
    'You are an autonomous-driving planner. '
    'You will see six camera views (CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT) of the ego vehicle. '
    'Predict the next 3 seconds of the ego trajectory as 6 waypoints at 0.5-second intervals. '
    'Coordinates: x is perpendicular (right positive), y is parallel (forward positive). '
    'Output format MUST be exactly one line: '
    'Trajectory:[(x1,y1),(x2,y2),(x3,y3),(x4,y4),(x5,y5),(x6,y6)]'
)
USER_TEXT = (
    'Views: CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT\n'
    'Reply with ONLY the line: Trajectory:[(x1,y1),(x2,y2),(x3,y3),(x4,y4),(x5,y5),(x6,y6)]'
)

# ChatML-style template matching what LLaMA-Factory's qwen2_vl template produces.
# Use <|im_start|>...<|im_end|> markers (the Qwen2-VL default).
PROMPT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{images_str}{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def parse_traj(s):
    if s is None: return None
    last = s.rfind("Trajectory:")
    if last < 0: return None
    body = s[last + len("Trajectory:"):].lstrip()
    if body.startswith("["):
        depth = 0; end = -1
        for i, c in enumerate(body):
            if c == "[": depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0: end = i; break
        if end > 0: body = body[1:end]
    else:
        body = body.split("\n")[0]
    nums = re.findall(r"-?\d+(?:\.\d+)?", body)
    if len(nums) < 12: return None
    return np.array([(float(nums[2 * i]), float(nums[2 * i + 1])) for i in range(6)], dtype=np.float32)


def compute_metrics(preds, gts):
    ade_list, fde_list, pw_list = [], [], [[] for _ in range(6)]
    for p, g in zip(preds, gts):
        if p is None or g is None: continue
        d = np.linalg.norm(p - g, axis=1)
        ade_list.append(float(d.mean()))
        fde_list.append(float(d[-1]))
        for i in range(6): pw_list[i].append(float(d[i]))
    return ade_list, fde_list, pw_list


def viz_trajectories(preds, gts, ids, out_dir, max_n=8):
    import os
    os.makedirs(out_dir, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[viz] matplotlib unavailable: {e}; skipping"); return
    n = min(max_n, len(preds))
    cols = 4; rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if rows == 1: axes = np.array(axes).reshape(1, -1)
    for k in range(n):
        r = k // cols; c = k % cols; ax = axes[r, c]
        g = gts[k]; p = preds[k]
        if g is not None: ax.plot(g[:, 0], g[:, 1], "g-o", label="GT", lw=2, ms=5)
        if p is not None: ax.plot(p[:, 0], p[:, 1], "r--^", label="Pred", lw=2, ms=5)
        ax.set_title(f"id={ids[k][:8]}", fontsize=9)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3); ax.set_aspect("equal")
    for k in range(n, rows * cols): axes[k // cols, k % cols].axis("off")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "trajectories.png"), dpi=110)
    plt.close(fig)
    print(f"[viz] wrote {out_dir}/trajectories.png")


def viz_summary(metrics, out_dir):
    import os
    os.makedirs(out_dir, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[viz] matplotlib unavailable: {e}; skipping"); return
    ade_list, fde_list, pw_list = metrics["ade"], metrics["fde"], metrics["per_wp_ade"]
    times = [0.5 * (i + 1) for i in range(6)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(times, pw_list, width=0.35, color="#3b82f6")
    ax[0].set_xlabel("time ahead (s)"); ax[0].set_ylabel("displacement error (m)")
    ax[0].set_title(f"Per-waypoint ADE  (overall ADE={np.mean(ade_list):.2f} m, FDE={np.mean(fde_list):.2f} m)")
    ax[0].grid(True, alpha=0.3)
    labels = ["ADE", "FDE"]
    vals = [np.mean(ade_list), np.mean(fde_list)]
    ax[1].bar(labels, vals, color=["#3b82f6", "#ef4444"])
    for i, v in enumerate(vals): ax[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=11)
    ax[1].set_ylabel("displacement error (m)"); ax[1].set_title("Overall ADE vs FDE")
    ax[1].grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "metrics.png"), dpi=110)
    plt.close(fig)
    print(f"[viz] wrote {out_dir}/metrics.png")


def build_prompt(item):
    """Construct the chat-formatted text prompt with Qwen2-VL's <|image_pad|> placeholders.

    vllm's Qwen2VL processor expands each <|image_pad|> placeholder into the
    correct number of image tokens based on the actual image grid.
    The <|vision_start|>/<|vision_end|> tokens are also auto-inserted by vllm.
    """
    images_str = "".join(["<|image_pad|>"] * len(item["images"]))
    return PROMPT_TEMPLATE.format(system=SYSTEM, images_str=images_str, user=USER_TEXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/user/.cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c")
    ap.add_argument("--adapter", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata")
    ap.add_argument("--val_data", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_single.json")
    ap.add_argument("--out", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_full.jsonl")
    ap.add_argument("--metrics_out", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_full.metrics.json")
    ap.add_argument("--viz_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_viz")
    ap.add_argument("--viz", action="store_true", help="Generate trajectory/metric visualizations")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--max_lora_rank", type=int, default=64)
    args = ap.parse_args()

    val = json.load(open(args.val_data))
    if args.max_samples: val = val[:args.max_samples]
    print(f"[info] {len(val)} val samples")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    print("[info] loading vLLM engine...")
    engine_args = dict(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_lora=True,
        max_lora_rank=args.max_lora_rank,
        limit_mm_per_prompt={"image": 6, "video": 2},
    )
    llm = LLM(**engine_args)
    print("[info] engine loaded")

    sampling_params = SamplingParams(
        temperature=args.temperature, top_p=1.0, top_k=-1,
        max_tokens=args.max_tokens, skip_special_tokens=False,
    )
    lora_request = LoRARequest("default", 1, args.adapter)

    inputs = []
    for item in val:
        prompt_text = build_prompt(item)
        inputs.append({
            "prompt": prompt_text,
            "multi_modal_data": {"image": item["images"]},
        })

    print(f"[info] generating {len(inputs)} prompts...")
    t0 = time.time()
    outputs = llm.generate(inputs, sampling_params=sampling_params, lora_request=lora_request)
    dt = time.time() - t0
    print(f"[info] done in {dt:.1f}s ({len(inputs)/dt:.2f} samples/s)")

    pred_pts, gt_pts, ids = [], [], []
    with open(args.out, "w") as f:
        for item_in, token_out in zip(val, outputs):
            pred_text = token_out.outputs[0].text
            label = item_in.get("label", "")
            pred_pts.append(parse_traj(pred_text))
            gt_pts.append(parse_traj(label))
            ids.append(item_in["id"])
            f.write(json.dumps({"id": item_in["id"], "predict": pred_text, "label": label}, ensure_ascii=False) + "\n")
    print(f"[info] wrote {args.out}")

    ade_list, fde_list, pw_list = compute_metrics(pred_pts, gt_pts)
    summary = {
        "n_total": len(val),
        "n_parsed_pred": sum(1 for p in pred_pts if p is not None),
        "n_parsed_gt": sum(1 for g in gt_pts if g is not None),
        "ade": float(np.mean(ade_list)) if ade_list else None,
        "fde": float(np.mean(fde_list)) if fde_list else None,
        "per_wp_ade": [float(np.mean(pw)) if pw else None for pw in pw_list],
        "model": args.model,
        "adapter": args.adapter,
        "runtime_sec": dt,
    }
    with open(args.metrics_out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[metric] ADE={summary['ade']:.4f}  FDE={summary['fde']:.4f}  "
          f"({len(ade_list)}/{len(val)} parsed)")
    print(f"[info] wrote {args.metrics_out}")

    if args.viz:
        viz_trajectories(pred_pts, gt_pts, ids, args.viz_dir)
        viz_summary(summary, args.viz_dir)


if __name__ == "__main__":
    main()