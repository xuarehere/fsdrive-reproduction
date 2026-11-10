"""Fixed/improved error analysis.

Previously:
- forward/lateral error reported as single aggregated number (averaged over all waypoints)
- speed-bucket ADE/FDE shown without axis decomposition
- outliers (high-ADE samples) not investigated
- forward/lateral ratio reported but not explained

This script:
1. Per-waypoint axis decomposition (forward_err, lateral_err at each t)
2. Speed-bucket × axis-error heatmap
3. Outlier investigation: what's common in worst samples
4. Forward vs lateral correlation with speed
6. Reconstruction: what's the prediction bias?
"""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict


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


def load_results(jsonl_path):
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            d = json.loads(line)
            pred = parse_traj(d['predict'])
            gt = parse_traj(d['label'])
            if pred is None or gt is None: continue
            # Per-waypoint per-axis errors
            fwd_err = np.abs(pred[:,0] - gt[:,0])  # signed forward error (positive = over-shoot)
            lat_err = np.abs(pred[:,1] - gt[:,1])  # lateral error
            tot_err = np.linalg.norm(pred - gt, axis=1)  # total L2
            rows.append({
                'id': d['id'],
                'speed': d.get('speed') or 0,
                'goal': d.get('goal'),
                'rel_yaw': d.get('rel_yaw'),
                'pred': pred, 'gt': gt,
                'ade': float(tot_err.mean()),
                'fde': float(tot_err[-1]),
                'per_wp_ade': tot_err.tolist(),
                'per_wp_fwd': fwd_err.tolist(),
                'per_wp_lat': lat_err.tolist(),
                'signed_fwd_err': float(np.mean(pred[:,0] - gt[:,0])),  # bias direction
                'total_fwd_err': float(np.linalg.norm(pred[:,0] - gt[:,0])),
                'total_lat_err': float(np.linalg.norm(pred[:,1] - gt[:,1])),
                'gt_fwd_final': float(gt[-1, 0]),
                'gt_lat_final': float(gt[-1, 1]),
                'pred_fwd_final': float(pred[-1, 0]),
                'pred_lat_final': float(pred[-1, 1]),
            })
    return rows


def fig_per_wp_axis_decomposition(rows, out_path):
    """Per-waypoint forward vs lateral error separately."""
    fwd = np.array([r['per_wp_fwd'] for r in rows])  # [N, 6]
    lat = np.array([r['per_wp_lat'] for r in rows])  # [N, 6]
    tot = np.array([r['per_wp_ade'] for r in rows])  # [N, 6]
    times = np.array([0.5 * (i + 1) for i in range(6)])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    # Forward
    axes[0].errorbar(times, fwd.mean(axis=0),
                     yerr=1.96 * fwd.std(axis=0) / np.sqrt(len(fwd)),
                     marker='o', capsize=4, color='#3b82f6', linewidth=2.5, markersize=10)
    for i, v in enumerate(fwd.mean(axis=0)):
        axes[0].text(times[i], v + 0.05, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    axes[0].set_xlabel("time ahead (s)"); axes[0].set_ylabel("forward error (m)")
    axes[0].set_title(f"Forward-axis error per waypoint (mean={fwd.mean():.2f}m)", fontsize=11, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    # Lateral
    axes[1].errorbar(times, lat.mean(axis=0),
                     yerr=1.96 * lat.std(axis=0) / np.sqrt(len(lat)),
                     marker='s', capsize=4, color='#10b981', linewidth=2.5, markersize=10)
    for i, v in enumerate(lat.mean(axis=0)):
        axes[1].text(times[i], v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    axes[1].set_xlabel("time ahead (s)"); axes[1].set_ylabel("lateral error (m)")
    axes[1].set_title(f"Lateral-axis error per waypoint (mean={lat.mean():.2f}m)", fontsize=11, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    # Combined: ratio
    ratio = fwd.mean(axis=0) / np.maximum(lat.mean(axis=0), 1e-3)
    axes[2].plot(times, ratio, marker='D', color='#ef4444', linewidth=2.5, markersize=10)
    for i, v in enumerate(ratio):
        axes[2].text(times[i], v + 0.1, f"{v:.1f}x", ha='center', fontsize=10, fontweight='bold')
    axes[2].set_xlabel("time ahead (s)"); axes[2].set_ylabel("forward / lateral error ratio")
    axes[2].set_title("Forward-to-lateral error ratio", fontsize=11, fontweight='bold')
    axes[2].grid(True, alpha=0.3); axes[2].axhline(1.0, color='gray', ls='--', alpha=0.4)
    plt.suptitle("Fixed error analysis #1: per-waypoint axis decomposition",
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_speed_bucket_axis_error(rows, out_path):
    """Speed-bucket × axis-error (forward vs lateral) separately."""
    speeds = np.array([r['speed'] for r in rows])
    fwd = np.array([r['total_fwd_err'] for r in rows])
    lat = np.array([r['total_lat_err'] for r in rows])
    ade = np.array([r['ade'] for r in rows])

    buckets = [(0, 2), (2, 5), (5, 10), (10, 50)]
    blabel = []
    fwd_means = []; lat_means = []; counts = []
    for lo, hi in buckets:
        m = (speeds >= lo) & (speeds < hi)
        if m.sum() > 0:
            blabel.append(f"[{lo},{hi})")
            fwd_means.append(fwd[m].mean())
            lat_means.append(lat[m].mean())
            counts.append(m.sum())
    x = np.arange(len(blabel))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.25, fwd_means, width=0.25, color='#3b82f6', label='forward error')
    ax.bar(x, lat_means, width=0.25, color='#10b981', label='lateral error')
    ax.bar(x + 0.25, [f + l for f, l in zip(fwd_means, lat_means)], width=0.25,
           color='#a78bfa', label='sum (L1)', alpha=0.7)
    for i, (f, l, s) in enumerate(zip(fwd_means, lat_means, counts)):
        ax.text(i - 0.25, f + 0.05, f"{f:.2f}", ha='center', fontsize=10, fontweight='bold')
        ax.text(i, l + 0.05, f"{l:.2f}", ha='center', fontsize=10, fontweight='bold')
        ax.text(i + 0.25, f + l + 0.1, f"{f+l:.2f}", ha='center', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\nn={c}" for l, c in zip(blabel, counts)], fontsize=10)
    ax.set_ylabel("L1 error (m)", fontsize=10)
    ax.set_title("Forward vs lateral error per speed bucket (with L1 sum)",
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_outlier_investigation(rows, out_path):
    """Top 10 worst samples — show speed, gt_fwd, pred_fwd, fwd_err, lat_err.
    Try to identify patterns in failure cases."""
    sorted_rows = sorted(rows, key=lambda r: -r['ade'])
    top = sorted_rows[:10]
    bot = sorted_rows[-5]  # 5 best for contrast

    # Compute correlations
    fwd = np.array([r['total_fwd_err'] for r in rows])
    lat = np.array([r['total_lat_err'] for r in rows])
    ade = np.array([r['ade'] for r in rows])
    speeds = np.array([r['speed'] for r in rows])
    gt_disp = np.array([np.linalg.norm(r['gt'][-1]) for r in rows])
    pred_disp = np.array([np.linalg.norm(r['pred'][-1]) for r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Top-10 worst samples table-like visualization
    ax = axes[0, 0]
    ax.axis('off')
    rows_text = ["Top 10 worst ADE samples", "─" * 60]
    rows_text.append(f"{'id':<10}{'spd':>6}{'ADE':>7}{'FwdErr':>16}{'LatErr':>10}{'GT_disp':>10}{'Pred_disp':>10}")
    rows_text.append("─" * 60)
    for r in top:
        rows_text.append(f"{r['id'][:8]:<10}{r['speed']:>6.1f}{r['ade']:>7.2f}"
                         f"{r['total_fwd_err']:>16.2f}{r['total_lat_err']:>10.2f}"
                         f"{np.linalg.norm(r['gt'][-1]):>10.2f}{np.linalg.norm(r['pred'][-1]):>10.2f}")
    ax.text(0.02, 0.98, "\n".join(rows_text), transform=ax.transAxes, fontsize=10,
            va='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='#fff5f5', alpha=0.95))

    # 2. Correlation: fwd vs lat error, by speed
    ax = axes[0, 1]
    sc = ax.scatter(fwd, lat, c=speeds, cmap='viridis', s=15, alpha=0.6, edgecolors='k', linewidth=0.2)
    ax.plot([0, max(fwd)], [0, max(fwd)], 'r--', alpha=0.3, label='y=x')
    ax.set_xlabel("forward error (m)"); ax.set_ylabel("lateral error (m)")
    ax.set_title(f"Forward vs lateral error (colored by speed)\n"
                 f"corr={np.corrcoef(fwd, lat)[0,1]:.3f}", fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend()
    plt.colorbar(sc, ax=ax, label='speed (m/s)')

    # 3. Signed forward error (over/under-shoot bias)
    ax = axes[1, 0]
    signed = np.array([r['signed_fwd_err'] for r in rows])
    ax.hist(signed, bins=40, color='#3b82f6', edgecolor='k', alpha=0.8)
    ax.axvline(0, color='red', linestyle='--', alpha=0.7, label='zero bias')
    ax.axvline(signed.mean(), color='orange', linestyle='--', alpha=0.7,
               label=f"mean bias = {signed.mean():.3f}m")
    ax.set_xlabel("signed forward error (m)\n(positive = model over-shoots GT, negative = under-shoots)")
    ax.set_ylabel("count")
    ax.set_title(f"Forward-direction prediction bias (mean={signed.mean():.3f}m)", fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend()

    # 4. GT displacement vs FWD error (over long horizon)
    ax = axes[1, 1]
    long_fwd = np.array([np.linalg.norm(r['pred'][-1,0] - r['gt'][-1,0]) for r in rows])
    long_lat = np.array([np.linalg.norm(r['pred'][-1,1] - r['gt'][-1,1]) for r in rows])
    ax.scatter(gt_disp, long_fwd, alpha=0.5, color='#3b82f6', s=15, label='forward FDE')
    ax.scatter(gt_disp, long_lat, alpha=0.5, color='#10b981', s=15, label='lateral FDE')
    ax.set_xlabel("GT final displacement (m)")
    ax.set_ylabel("FDE (m) at 3s horizon")
    ax.set_title("Final-horizon (3s) error vs GT displacement magnitude", fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend()
    plt.suptitle("Fixed error analysis #3: outlier investigation",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_speed_error_decomposition(rows, out_path):
    """How forward and lateral errors scale with speed.

    Hypothesis: as speed increases, forward displacement grows, so
    even small fractional errors become large in absolute terms.
    """
    speeds = np.array([r['speed'] for r in rows])
    fwd = np.array([r['total_fwd_err'] for r in rows])
    lat = np.array([r['total_lat_err'] for r in rows])
    gt_disp = np.array([np.linalg.norm(r['gt'][-1]) for r in rows])
    pred_disp = np.array([np.linalg.norm(r['pred'][-1]) for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    # Speed vs absolute error
    axes[0].scatter(speeds, fwd, alpha=0.4, s=15, color='#3b82f6', label='forward error')
    axes[0].scatter(speeds, lat, alpha=0.4, s=15, color='#10b981', label='lateral error')
    axes[0].set_xlabel("speed (m/s)"); axes[0].set_ylabel("absolute error (m)")
    axes[0].set_title(f"Speed vs absolute error  corr(fwd,speed)={np.corrcoef(speeds,fwd)[0,1]:.2f}  corr(lat,speed)={np.corrcoef(speeds,lat)[0,1]:.2f}",
                     fontsize=11, fontweight='bold')
    axes[0].grid(True, alpha=0.3); axes[0].legend()
    # Speed vs relative error (error / gt_disp)
    fwd_rel = fwd / np.maximum(gt_disp, 0.5)
    lat_rel = lat / np.maximum(gt_disp, 0.5)
    axes[1].scatter(speeds, fwd_rel, alpha=0.4, s=15, color='#3b82f6', label='forward error / GT_disp')
    axes[1].scatter(speeds, lat_rel, alpha=0.4, s=15, color='#10b981', label='lateral error / GT_disp')
    axes[1].set_xlabel("speed (m/s)"); axes[1].set_ylabel("relative error")
    axes[1].set_title(f"Speed vs relative error  (fwd ratio corr={np.corrcoef(speeds,fwd_rel)[0,1]:.2f}, lat corr={np.corrcoef(speeds,lat_rel)[0,1]:.2f})",
                     fontsize=11, fontweight='bold')
    axes[1].grid(True, alpha=0.3); axes[1].legend()
    plt.suptitle("Fixed error analysis #4: speed vs error scaling (absolute + relative)",
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_pred_bias_analysis(rows, out_path):
    """Show predicted vs actual final position (forward, lateral) per speed bucket.

    Does the model have systematic bias? E.g., always under-predicts forward?
    """
    speeds = np.array([r['speed'] for r in rows])
    gt_fwd = np.array([r['gt_fwd_final'] for r in rows])
    pred_fwd = np.array([r['pred_fwd_final'] for r in rows])
    gt_lat = np.array([r['gt_lat_final'] for r in rows])
    pred_lat = np.array([r['pred_lat_final'] for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # Forward
    axes[0].scatter(gt_fwd, pred_fwd, alpha=0.4, c=speeds, cmap='viridis', s=18, edgecolors='k', linewidth=0.2)
    lim = max(gt_fwd.max(), pred_fwd.max()) * 1.05
    axes[0].plot([0, lim], [0, lim], 'k--', alpha=0.3, label='y=x')
    axes[0].plot([0, lim], [0, lim*0.9], 'r--', alpha=0.4, label='y=0.9x (10% under)')
    axes[0].plot([0, lim], [0, lim*1.1], 'g--', alpha=0.4, label='y=1.1x (10% over)')
    axes[0].set_xlabel("GT forward (m)"); axes[0].set_ylabel("Pred forward (m)")
    axes[0].set_title(f"Forward-direction prediction bias  corr={np.corrcoef(gt_fwd,pred_fwd)[0,1]:.3f}",
                     fontsize=11, fontweight='bold')
    axes[0].grid(True, alpha=0.3); axes[0].legend()
    axes[0].set_aspect('equal')
    # Lateral
    axes[1].scatter(gt_lat, pred_lat, alpha=0.4, c=speeds, cmap='viridis', s=18, edgecolors='k', linewidth=0.2)
    axes[1].axhline(0, color='gray', linestyle=':', alpha=0.5)
    axes[1].axvline(0, color='gray', linestyle=':', alpha=0.5)
    lim = max(abs(gt_lat.min()), abs(gt_lat.max()), abs(pred_lat.min()), abs(pred_lat.max())) * 1.1
    axes[1].plot([-lim, lim], [-lim, lim], 'k--', alpha=0.3)
    axes[1].set_xlabel("GT lateral (m)"); axes[1].set_ylabel("Pred lateral (m)")
    axes[1].set_title(f"Lateral-direction prediction bias  corr={np.corrcoef(gt_lat,pred_lat)[0,1]:.3f}",
                     fontsize=11, fontweight='bold')
    axes[1].grid(True, alpha=0.3); axes[1].set_aspect('equal')
    plt.suptitle("Fixed error analysis #5: prediction bias direction",
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--out_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_viz_v8_paper")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_results(args.jsonl)
    print(f"[viz] {len(rows)} rows", flush=True)
    print("\n--- fixed error analysis ---", flush=True)
    fig_per_wp_axis_decomposition(rows, os.path.join(args.out_dir, "fix1_per_wp_axis.png"))
    fig_speed_bucket_axis_error(rows, os.path.join(args.out_dir, "fix2_speed_bucket_axis.png"))
    fig_outlier_investigation(rows, os.path.join(args.out_dir, "fix3_outliers.png"))
    fig_speed_error_decomposition(rows, os.path.join(args.out_dir, "fix4_speed_error_scaling.png"))
    fig_pred_bias_analysis(rows, os.path.join(args.out_dir, "fix5_pred_bias.png"))
    print("Done", flush=True)


if __name__ == "__main__":
    main()