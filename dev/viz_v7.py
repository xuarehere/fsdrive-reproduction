"""Make viz for v7 results. Standalone script, takes --jsonl and --out_dir."""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_n", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    preds, gts, ids, speeds, goals = [], [], [], [], []
    with open(args.jsonl) as f:
        for line in f:
            d = json.loads(line)
            preds.append(parse_traj(d["predict"]))
            gts.append(parse_traj(d["label"]))
            ids.append(d["id"])
            speeds.append(d.get("speed"))
            goals.append(d.get("goal"))

    n = len(preds)
    n_parsed = sum(1 for p in preds if p is not None)
    print(f"loaded {n} samples; pred_parsed={n_parsed}", flush=True)

    # 1) Grid of GT vs Pred
    cols = 4
    rows = (args.max_n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if rows == 1: axes = np.array(axes).reshape(1, -1)
    show = min(args.max_n, n)
    for k in range(show):
        r = k // cols; c = k % cols; ax = axes[r, c]
        g = gts[k]; p = preds[k]
        title = f"id={ids[k][:8]}"
        if speeds[k] is not None: title += f"\nspeed={speeds[k]:.1f}"
        if goals[k] is not None: title += f" goal={goals[k]}"
        if g is not None: ax.plot(g[:, 0], g[:, 1], "g-o", label="GT", lw=2, ms=5)
        if p is not None: ax.plot(p[:, 0], p[:, 1], "r--^", label="Pred", lw=2, ms=5)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.grid(True, alpha=0.3); ax.set_aspect("equal")
        ax.legend(fontsize=7)
    for k in range(show, rows * cols):
        axes[k // cols, k % cols].axis("off")
    plt.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "trajectories.png"), dpi=110)
    plt.close(fig)
    print(f"wrote {args.out_dir}/trajectories.png", flush=True)

    # 2) Per-waypoint ADE
    ade_list, fde_list, pw_ade = [], [], [[] for _ in range(6)]
    for p, g in zip(preds, gts):
        if p is None or g is None: continue
        d = np.linalg.norm(p - g, axis=1)
        ade_list.append(float(d.mean()))
        fde_list.append(float(d[-1]))
        for i in range(6): pw_ade[i].append(float(d[i]))
    times = [0.5 * (i + 1) for i in range(6)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(times, [np.mean(pw) for pw in pw_ade], width=0.35, color="#3b82f6")
    ax[0].set_xlabel("time ahead (s)")
    ax[0].set_ylabel("displacement error (m)")
    ax[0].set_title(f"Per-waypoint ADE  (overall ADE={np.mean(ade_list):.2f}, FDE={np.mean(fde_list):.2f})")
    ax[0].grid(True, alpha=0.3)
    labels = ["ADE", "FDE"]
    vals = [np.mean(ade_list), np.mean(fde_list)]
    ax[1].bar(labels, vals, color=["#3b82f6", "#ef4444"])
    for i, v in enumerate(vals): ax[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=11)
    ax[1].set_ylabel("displacement error (m)")
    ax[1].set_title("Overall ADE vs FDE")
    ax[1].grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "metrics.png"), dpi=110)
    plt.close(fig)
    print(f"wrote {args.out_dir}/metrics.png", flush=True)

    # 3) Speed vs error (showing model uses speed)
    speeds_arr = np.array([s for s in speeds if s is not None])
    ade_arr = []
    for p, g, s in zip(preds, gts, speeds):
        if p is None or g is None or s is None: continue
        ade_arr.append(float(np.linalg.norm(p - g, axis=1).mean()))
    if ade_arr:
        sp = [s for s, e in zip(speeds, ade_arr) if s is not None]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(sp, ade_arr, alpha=0.5, color="#10b981")
        ax.set_xlabel("speed (m/s)")
        ax.set_ylabel("ADE (m)")
        ax.set_title("Speed vs ADE — model should predict longer trajectories at higher speed")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "speed_vs_ade.png"), dpi=110)
        plt.close(fig)
        print(f"wrote {args.out_dir}/speed_vs_ade.png", flush=True)


if __name__ == "__main__":
    main()