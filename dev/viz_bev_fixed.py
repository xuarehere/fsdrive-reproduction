"""Fixed BEV with legend that doesn't overlap trajectory."""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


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
    nums = re.findall(r"-?\d+(?:\.\d+)?", body)
    if len(nums) < 12: return None
    return np.array([(float(nums[2 * i]), float(nums[2 * i + 1])) for i in range(6)], dtype=np.float32)


def load_results(jsonl_path, enriched_path):
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            d = json.loads(line)
            pred = parse_traj(d['predict'])
            gt = parse_traj(d['label'])
            if pred is None or gt is None: continue
            diff = np.linalg.norm(pred - gt, axis=1)
            rows.append({
                'id': d['id'],
                'speed': d.get('speed') or 0,
                'pred': pred, 'gt': gt,
                'ade': float(diff.mean()),
                'fde': float(diff[-1]),
                'forward_err': float(np.linalg.norm(pred[:,0] - gt[:,0])),
                'lateral_err': float(np.linalg.norm(pred[:,1] - gt[:,1])),
            })
    return rows


def fig_bev_detailed_fixed(rows, out_path, n=6):
    """Fixed BEV: legend OUTSIDE plot area (right side), annotations top-left corner, no overlap."""
    cols = 3
    picks = sorted(rows, key=lambda r: r['ade'])[:n]
    rows_n = (len(picks) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 5.5, rows_n * 4.5))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)

    # Compute global axis limits
    all_pts = np.vstack([np.vstack([r['gt'], r['pred']]) for r in picks])
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()
    x_pad = max(2, (xmax - xmin) * 0.1); y_pad = max(2, (ymax - ymin) * 0.1)
    xmin -= x_pad; xmax += x_pad; ymin -= y_pad; ymax += y_pad
    xmid = (xmin + xmax) / 2; ymid = (ymin + ymax) / 2
    half = max((xmax - xmin) / 2, (ymax - ymin) / 2)
    xlim = (xmid - half, xmid + half); ylim = (ymin, ymax)

    fig.suptitle("Fig: BEV trajectory with error decomposition (best ADE samples) — FIXED",
                 fontsize=13, fontweight='bold')

    for k, r in enumerate(picks):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        gt = r['gt']; pred = r['pred']

        # Coordinate frame arrows — subtle gray
        ax.annotate('', xy=(xlim[1]*0.95, 0), xytext=(xlim[0]*0.95, 0),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.4))
        ax.annotate('', xy=(0, ylim[1]*0.95), xytext=(0, ylim[0]*0.95),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.4))
        ax.text(xlim[0]*0.95, ylim[0]*0.05, 'forward→', color='gray', fontsize=8, ha='left')
        ax.text(xlim[0]*0.05, ylim[1]*0.95, '↑lateral', color='gray', fontsize=8, va='top')

        # Plot GT (with markers + numbered)
        ax.plot(gt[:, 0], gt[:, 1], 'g-o', markersize=10, linewidth=2.5, label='GT', zorder=3)
        for i, (gx, gy) in enumerate(gt):
            ax.annotate(str(i+1), (gx, gy), color='darkgreen', fontsize=9,
                        fontweight='bold', xytext=(7, 7), textcoords='offset points', zorder=4)
        # Plot Pred
        ax.plot(pred[:, 0], pred[:, 1], 'r--^', markersize=9, linewidth=2.5, label='Pred', zorder=3)
        for i, (px, py) in enumerate(pred):
            ax.annotate(str(i+1), (px, py), color='darkred', fontsize=9,
                        fontweight='bold', xytext=(7, 7), textcoords='offset points', zorder=4)
        # Ego
        ax.scatter([0], [0], c='blue', s=200, marker='*', zorder=5, label='Ego')

        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_xlabel('forward (m)', fontsize=9); ax.set_ylabel('lateral (m)', fontsize=9)
        ax.set_title(f"id={r['id'][:8]}  spd={r['speed']:.1f} m/s", fontsize=10, pad=8)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')

        # Annotation box — placed TOP-LEFT (not center) so it doesn't conflict with trajectories
        info_text = (f"ADE={r['ade']:.2f}m\n"
                     f"FDE={r['fde']:.2f}m\n"
                     f"F_err={r['forward_err']:.2f}m\n"
                     f"L_err={r['lateral_err']:.2f}m")
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=8.5, va='center', ha='left',
                family='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.92, edgecolor='gray'),
                zorder=10)

        # Legend placed at BOTTOM-RIGHT, semi-transparent so trajectories show through
        ax.legend(loc='lower right', fontsize=9, framealpha=0.85,
                  bbox_to_anchor=(1.0, 0.02),
                  edgecolor='gray', facecolor='white')

    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_enriched.json")
    ap.add_argument("--out_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_viz_v8_paper")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[viz] {len(rows)} rows", flush=True)
    fig_bev_detailed_fixed(rows, os.path.join(args.out_dir, "fig_bev_detailed_fixed.png"))
    print("Done")


if __name__ == "__main__":
    main()