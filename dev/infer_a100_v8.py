"""Direct vLLM inference for A100 full-data LoRA - v8 (robust).

Differences from v7:
- Writes jsonl incrementally (every batch) so a crash doesn't lose progress.
- Uses tmux-friendly output buffering (flush=True everywhere).
- Accepts --start_offset / --end_offset to slice the val set for resuming.
- Avoids the orphan-engine / parent-killed issue by being robust to any termination.
"""
import argparse, json, os, re, sys, time
import numpy as np

PROMPT_TEMPLATE = (
    "system\n{system}\n"
    "user\n{images_str}{user}\n"
    "assistant\n"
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
        print(f"[viz] matplotlib unavailable: {e}; skipping", flush=True); return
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
    print(f"[viz] wrote {out_dir}/trajectories.png", flush=True)


def viz_summary(metrics, out_dir):
    import os
    os.makedirs(out_dir, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[viz] matplotlib unavailable: {e}; skipping", flush=True); return
    ade_list, fde_list, pw_list = metrics["ade_list"], metrics["fde_list"], metrics["per_wp_ade"]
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
    print(f"[viz] wrote {out_dir}/metrics.png", flush=True)


def build_prompt(item):
    images_str = "".join(["<|image_pad|>"] * len(item["images"]))
    user = item["conversations"][0]["value"]
    system = item.get("system", "")
    return PROMPT_TEMPLATE.format(system=system, images_str=images_str, user=user)


def main():
    ap = argparse.ArgumentParser()
    # Every default comes from dev/env.sh — no absolute machine path here.
    # The model is the *repo id* so HF_HUB_OFFLINE=1 resolves it on any box.
    _root = os.environ.get("FSDRIVE_ROOT", "<REPO>")
    _res = os.environ.get("FSDRIVE_RESULTS", f"{_root}/results")
    ap.add_argument("--model", default=os.environ.get(
        "FSDRIVE_BASE_MODEL", "Qwen/Qwen2-VL-2B-Instruct"))
    ap.add_argument("--adapter", default=os.environ.get(
        "FSDRIVE_ADAPTER",
        f"{_root}/LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata"))
    ap.add_argument("--val_data", default=os.environ.get(
        "FSDRIVE_VAL_ENRICHED", f"{_root}/data/val_cot_motion_enriched.json"))
    ap.add_argument("--out", default=f"{_res}/results_a100_v8.jsonl")
    ap.add_argument("--metrics_out", default=f"{_res}/results_a100_v8.metrics.json")
    ap.add_argument("--viz_dir", default=f"{_res}/results_viz_v8")
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--start_offset", type=int, default=0)
    ap.add_argument("--end_offset", type=int, default=None)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--max_lora_rank", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=20, help="flush jsonl every N samples")
    args = ap.parse_args()

    val = json.load(open(args.val_data))
    if args.start_offset or args.end_offset:
        val = val[args.start_offset:args.end_offset]
    elif args.max_samples:
        val = val[:args.max_samples]
    print(f"[info] {len(val)} val samples (offset {args.start_offset}..{args.end_offset or 'end'})", flush=True)

    bad = sum(1 for v in val if not v.get('system') or not v.get('conversations'))
    if bad:
        print(f"[warn] {bad}/{len(val)} samples missing system/conversations — check enrich script", flush=True)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    print("[info] loading vLLM engine...", flush=True)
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
    print("[info] engine loaded", flush=True)

    sampling_params = SamplingParams(
        temperature=args.temperature, top_p=1.0, top_k=-1,
        max_tokens=args.max_tokens, skip_special_tokens=False,
    )
    lora_request = LoRARequest("default", 1, args.adapter)

    # Build all inputs upfront
    all_inputs, all_meta = [], []
    for idx, item in enumerate(val):
        prompt_text = build_prompt(item)
        all_inputs.append({
            "prompt": prompt_text,
            "multi_modal_data": {"image": item["images"]},
        })
        all_meta.append(item)

    # Run inference one sample at a time, flush every batch_size to allow crash recovery
    print(f"[info] generating {len(all_inputs)} prompts (batch_size={args.batch_size})...", flush=True)
    out_f = open(args.out, "w")
    pred_pts, gt_pts, ids = [], [], []
    speeds, goals = [], []
    t0 = time.time()
    try:
        for start in range(0, len(all_inputs), args.batch_size):
            end = min(start + args.batch_size, len(all_inputs))
            batch_inputs = all_inputs[start:end]
            batch_meta = all_meta[start:end]
            batch_outputs = llm.generate(batch_inputs, sampling_params=sampling_params, lora_request=lora_request)
            for item_in, token_out in zip(batch_meta, batch_outputs):
                pred_text = token_out.outputs[0].text
                label = item_in.get("label", "")
                pred_pts.append(parse_traj(pred_text))
                gt_pts.append(parse_traj(label))
                ids.append(item_in["id"])
                speeds.append(item_in.get("debug_speed"))
                goals.append(item_in.get("debug_goal"))
                out_f.write(json.dumps({
                    "id": item_in["id"],
                    "predict": pred_text,
                    "label": label,
                    "goal": item_in.get("debug_goal"),
                    "speed": item_in.get("debug_speed"),
                    "rel_yaw": item_in.get("debug_rel_yaw"),
                }, ensure_ascii=False) + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
            print(f"[info] batch {start}..{end-1} done ({end}/{len(all_inputs)}, elapsed={time.time()-t0:.1f}s)", flush=True)
    finally:
        out_f.close()
    dt = time.time() - t0
    print(f"[info] generation complete in {dt:.1f}s ({len(all_inputs)/dt:.2f} samples/s)", flush=True)
    print(f"[info] wrote {args.out}", flush=True)

    ade_list, fde_list, pw_list = compute_metrics(pred_pts, gt_pts)
    summary = {
        "n_total": len(val),
        "n_parsed_pred": sum(1 for p in pred_pts if p is not None),
        "n_parsed_gt": sum(1 for g in gt_pts if g is not None),
        "n_parsed": min(sum(1 for p in pred_pts if p is not None),
                        sum(1 for g in gt_pts if g is not None)),
        "ade_list": ade_list,
        "fde_list": fde_list,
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
          f"({len(ade_list)}/{len(val)} parsed)", flush=True)
    print(f"[info] wrote {args.metrics_out}", flush=True)

    if args.viz:
        viz_trajectories(pred_pts, gt_pts, ids, args.viz_dir)
        viz_summary(summary, args.viz_dir)


if __name__ == "__main__":
    main()