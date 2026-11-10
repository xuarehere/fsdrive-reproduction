"""Larger BEV canvas + figure-level legend (outside axes) to avoid overlap.

NOTE: this script is BEV-only — it performs NO camera projection, despite what an
earlier version of this docstring claimed. The stub helpers `load_nuscenes_calib`
and `proj_traj_to_cam_front_proper` were removed because they unconditionally
returned None and were never called, so nothing ever rendered with them.
For calibrated camera overlays see viz_cam_*.py / viz_suite.py / viz_paper_style.py.
"""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image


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
    enriched = json.load(open(enriched_path))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
    return rows


def fig_bev_fixed_v2(rows, out_path, n=6):
    """BEV with NO overlap: figure-level legend + larger subplots + better annotations."""
    cols = 3
    picks = sorted(rows, key=lambda r: r['ade'])[:n]
    rows_n = (n + cols - 1) // cols

    # Larger per-subplot size to give trajectories more room
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 6.5, rows_n * 5.5))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)

    # Global axis limits (per subplot will auto-adjust)
    all_pts = np.vstack([np.vstack([r['gt'], r['pred']]) for r in picks])
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()
    x_pad = max(2, (xmax - xmin) * 0.15); y_pad = max(2, (ymax - ymin) * 0.15)
    xmin -= x_pad; xmax += x_pad; ymin -= y_pad; ymax += y_pad
    xmid = (xmin + xmax) / 2; ymid = (ymin + ymax) / 2
    half = max((xmax - xmin) / 2, (ymax - ymin) / 2)
    xlim = (xmid - half, xmid + half); ylim = (ymin, ymax)

    fig.suptitle("Fig: BEV trajectory with error decomposition (FIXED v2)",
                 fontsize=14, fontweight='bold')

    for k, r in enumerate(picks):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        gt = r['gt']; pred = r['pred']

        # Coordinate frame arrows — drawn OUTSIDE the data area (above the axes)
        ax.annotate('', xy=(xlim[1]*0.99, 0), xytext=(xlim[0]*0.99, 0),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.4))
        ax.annotate('', xy=(0, ylim[1]*0.99), xytext=(0, ylim[0]*0.99),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.4))
        # Axis labels placed at axis borders (outside data extent if possible)
        ax.text(xlim[0] + (xlim[1]-xlim[0])*0.02, ylim[0] + (ylim[1]-ylim[0])*0.02,
                'forward→', color='gray', fontsize=9, ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.6, edgecolor='none'))
        ax.text(xlim[0] + (xlim[1]-xlim[0])*0.02, ylim[1] - (ylim[1]-ylim[0])*0.05,
                '↑lateral', color='gray', fontsize=9, ha='left', va='top',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.6, edgecolor='none'))

        # GT (green, prominent)
        ax.plot(gt[:, 0], gt[:, 1], 'g-o', markersize=12, linewidth=3, zorder=3)
        for i, (gx, gy) in enumerate(gt):
            # waypoint numbers placed BELOW marker so they don't cover other waypoints
            ax.annotate(str(i+1), (gx, gy), color='darkgreen', fontsize=10,
                        fontweight='bold', xytext=(0, -16), textcoords='offset points',
                        ha='center', va='top', zorder=4)
        # Pred (red, dashed)
        ax.plot(pred[:, 0], pred[:, 1], 'r--^', markersize=11, linewidth=3, zorder=3)
        for i, (px, py) in enumerate(pred):
            ax.annotate(str(i+1), (px, py), color='darkred', fontsize=10,
                        fontweight='bold', xytext=(0, 14), textcoords='offset points',
                        ha='center', va='bottom', zorder=4)
        # Ego (large blue star)
        ax.scatter([0], [0], c='blue', s=300, marker='*', zorder=6)

        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_xlabel('forward (m)', fontsize=11); ax.set_ylabel('lateral (m)', fontsize=11)
        ax.set_title(f"id={r['id'][:8]}  spd={r['speed']:.1f} m/s", fontsize=11, pad=10)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')

        # Annotation box placed BELOW plot (below x-axis label) — fully outside data area
        info_text = (f"ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m\n"
                     f"F_err={r['forward_err']:.2f}m  L_err={r['lateral_err']:.2f}m")
        ax.text(0.5, -0.13, info_text, transform=ax.transAxes, fontsize=8.5, va='top', ha='center',
                family='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.93, edgecolor='gray'),
                zorder=10)

    # NO per-subplot legend. Use a single figure-level legend instead.
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='green', marker='o', linestyle='-', markersize=10, linewidth=3, label='Ground Truth (GT)'),
        Line2D([0], [0], color='red', marker='^', linestyle='--', markersize=10, linewidth=3, label='Prediction (Pred)'),
        Line2D([0], [0], marker='*', linestyle='', markersize=18, markerfacecolor='blue', label='Ego origin'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=12,
               frameon=True, framealpha=0.95, edgecolor='gray',
               bbox_to_anchor=(0.5, -0.01))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08)  # room for figure legend
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="<REPO>/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default=os.environ.get("FSDRIVE_VAL_ENRICHED",
        os.environ.get("FSDRIVE_ROOT", "<REPO>")
        + "/data/val_cot_motion_enriched.json"))
    ap.add_argument("--out_dir", default="<REPO>/results_viz_v8_paper")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[viz] {len(rows)} rows", flush=True)
    fig_bev_fixed_v2(rows, os.path.join(args.out_dir, "fig_bev_detailed_v2.png"))
    print("Done")


if __name__ == "__main__":
    main()