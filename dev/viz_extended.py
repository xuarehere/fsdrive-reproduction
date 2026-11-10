"""Extended viz: heatmap, scatter matrix, longitudinal analysis."""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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
                'goal': d.get('goal'),
                'pred': pred, 'gt': gt,
                'ade': float(diff.mean()),
                'fde': float(diff[-1]),
                'per_wp_ade': diff.tolist(),
                'forward_err': float(np.linalg.norm(pred[:,0] - gt[:,0])),
                'lateral_err': float(np.linalg.norm(pred[:,1] - gt[:,1])),
                'gt_speed_actual': float(np.linalg.norm(gt[-1])) / 3.0,
                'pred_speed_actual': float(np.linalg.norm(pred[-1])) / 3.0,
            })
    enriched = json.load(open(enriched_path))
    id_to_scene = {}
    for e in enriched:
        path = e['images'][0]
        scene = path.split('/')[-1].split('__')[0]
        id_to_scene[e['id']] = scene
    for r in rows:
        r['scene'] = id_to_scene.get(r['id'])
    return rows


def fig_heatmap_speed_scene(rows, out_path):
    """Heatmap: ADE by (scene, speed bucket)."""
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r['scene']].append(r)
    # Sort scenes by ADE
    scene_avg = {s: np.mean([r['ade'] for r in rs]) for s, rs in by_scene.items()}
    sorted_scenes = sorted(scene_avg.keys(), key=lambda s: scene_avg[s])
    speed_buckets = [(0, 2), (2, 5), (5, 8), (8, 12), (12, 50)]
    speed_labels = ['[0,2)', '[2,5)', '[5,8)', '[8,12)', '[12,∞)']
    # Build matrix
    matrix = np.full((len(sorted_scenes), len(speed_buckets)), np.nan)
    counts = np.zeros((len(sorted_scenes), len(speed_buckets)), dtype=int)
    for si, scene in enumerate(sorted_scenes):
        for bi, (lo, hi) in enumerate(speed_buckets):
            samples = [r for r in by_scene[scene] if lo <= r['speed'] < hi]
            if samples:
                matrix[si, bi] = np.mean([r['ade'] for r in samples])
                counts[si, bi] = len(samples)
    fig, axes = plt.subplots(1, 2, figsize=(16, max(8, len(sorted_scenes) * 0.5)))
    # ADE heatmap
    im0 = axes[0].imshow(matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=2.5)
    axes[0].set_xticks(range(len(speed_buckets))); axes[0].set_xticklabels(speed_labels)
    axes[0].set_yticks(range(len(sorted_scenes))); axes[0].set_yticklabels(sorted_scenes, fontsize=9)
    axes[0].set_xlabel("speed bucket (m/s)"); axes[0].set_ylabel("scene")
    axes[0].set_title("Mean ADE (m) — scene × speed bucket")
    # Annotate
    for si in range(len(sorted_scenes)):
        for bi in range(len(speed_buckets)):
            if not np.isnan(matrix[si, bi]):
                color = 'white' if matrix[si, bi] > 1.5 else 'black'
                axes[0].text(bi, si, f"{matrix[si, bi]:.2f}", ha='center', va='center',
                             color=color, fontsize=8, fontweight='bold')
    plt.colorbar(im0, ax=axes[0], label='ADE (m)')
    # Count heatmap
    im1 = axes[1].imshow(counts, cmap='Blues', aspect='auto')
    axes[1].set_xticks(range(len(speed_buckets))); axes[1].set_xticklabels(speed_labels)
    axes[1].set_yticks(range(len(sorted_scenes))); axes[1].set_yticklabels(sorted_scenes, fontsize=9)
    axes[1].set_xlabel("speed bucket (m/s)"); axes[1].set_ylabel("scene")
    axes[1].set_title("Sample count — scene × speed bucket")
    for si in range(len(sorted_scenes)):
        for bi in range(len(speed_buckets)):
            if counts[si, bi] > 0:
                axes[1].text(bi, si, f"{counts[si, bi]}", ha='center', va='center',
                             color='black', fontsize=8)
    plt.colorbar(im1, ax=axes[1], label='count')
    plt.suptitle("Fig: ADE and sample count heatmap (scene × speed)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_speed_accuracy(rows, out_path):
    """Speed vs predicted-speed-actual vs error scatter."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    speeds = np.array([r['speed'] for r in rows])
    gts = np.array([r['gt_speed_actual'] for r in rows])
    preds = np.array([r['pred_speed_actual'] for r in rows])
    ades = np.array([r['ade'] for r in rows])
    # actual speed comparison
    axes[0,0].scatter(speeds, gts, alpha=0.3, c='#3b82f6', s=10, label='GT (actual motion)')
    axes[0,0].scatter(speeds, preds, alpha=0.3, c='#ef4444', s=10, label='Pred (actual motion)')
    axes[0,0].plot([0, speeds.max()], [0, speeds.max()], 'k--', alpha=0.3, label='y=x')
    axes[0,0].set_xlabel("can_bus speed (m/s)"); axes[0,0].set_ylabel("actual 3s motion / 3 (m/s)")
    axes[0,0].set_title(f"Pred vs GT motion speed (corr={np.corrcoef(preds,gts)[0,1]:.3f})")
    axes[0,0].grid(True, alpha=0.3); axes[0,0].legend(fontsize=8)
    # speed difference vs ADE
    speed_err = preds - gts
    axes[0,1].scatter(speed_err, ades, alpha=0.4, c='#10b981', s=12)
    axes[0,1].axvline(0, color='gray', linestyle='--', alpha=0.4)
    axes[0,1].set_xlabel("Pred speed − GT speed (m/s)")
    axes[0,1].set_ylabel("ADE (m)")
    axes[0,1].set_title(f"Speed-overshoot vs ADE (corr={np.corrcoef(speed_err,ades)[0,1]:.3f})")
    axes[0,1].grid(True, alpha=0.3)
    # gt vs pred displacement
    gt_disp = np.array([np.linalg.norm(r['gt'][-1]) for r in rows])
    pred_disp = np.array([np.linalg.norm(r['pred'][-1]) for r in rows])
    lim = max(gt_disp.max(), pred_disp.max()) * 1.05
    sc = axes[1,0].scatter(gt_disp, pred_disp, c=ades, cmap='RdYlGn_r',
                            vmin=0, vmax=2.0, s=20, alpha=0.7, edgecolors='k', linewidth=0.3)
    axes[1,0].plot([0, lim], [0, lim], 'k--', alpha=0.4, label='y=x')
    axes[1,0].set_xlabel("GT displacement (m)"); axes[1,0].set_ylabel("Pred displacement (m)")
    axes[1,0].set_title(f"Pred vs GT displacement (colored by ADE)")
    axes[1,0].grid(True, alpha=0.3); axes[1,0].legend()
    plt.colorbar(sc, ax=axes[1,0], label='ADE (m)')
    # Histogram of speed errors
    axes[1,1].hist(speed_err, bins=40, color='#3b82f6', edgecolor='k', alpha=0.7)
    axes[1,1].axvline(0, color='red', linestyle='--', alpha=0.6)
    axes[1,1].axvline(np.mean(speed_err), color='orange', linestyle='--',
                       alpha=0.6, label=f"mean={np.mean(speed_err):.3f}")
    axes[1,1].set_xlabel("Pred speed − GT speed (m/s)")
    axes[1,1].set_ylabel("count")
    axes[1,1].set_title(f"Speed-error histogram (mean={np.mean(speed_err):.3f}, std={np.std(speed_err):.3f})")
    axes[1,1].grid(True, alpha=0.3, axis='y'); axes[1,1].legend()
    plt.suptitle("Fig: Speed and displacement analysis",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_per_waypoint_decomposition(rows, out_path):
    """Per-waypoint error with cumulative summary."""
    diffs = np.array([r['per_wp_ade'] for r in rows])
    times = np.array([0.5 * (i + 1) for i in range(6)])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    # Mean + CI per waypoint
    means = diffs.mean(axis=0); sems = diffs.std(axis=0) / np.sqrt(len(diffs))
    axes[0].errorbar(times, means, yerr=1.96 * sems, marker='o', capsize=4,
                      color='#3b82f6', linewidth=2, markersize=10)
    axes[0].set_xlabel("time ahead (s)"); axes[0].set_ylabel("L2 (m)")
    axes[0].set_title("Per-waypoint L2 (95% CI)")
    axes[0].grid(True, alpha=0.3)
    # cumulative average
    cum = np.array([diffs[:, :i+1].mean(axis=1) for i in range(1, 7)]).T  # [N, 6]
    axes[1].errorbar(times, cum.mean(axis=0), yerr=1.96 * cum.std(axis=0) / np.sqrt(len(cum)),
                      marker='s', capsize=4, color='#10b981', linewidth=2, markersize=10)
    axes[1].set_xlabel("time ahead (s)"); axes[1].set_ylabel("cumulative L2 (m)")
    axes[1].set_title("Cumulative-avg L2 (ST-P3 metric, 95% CI)")
    axes[1].grid(True, alpha=0.3)
    # Percentile per waypoint
    for p in [10, 25, 50, 75, 90]:
        vals = np.percentile(diffs, p, axis=0)
        axes[2].plot(times, vals, marker='o', linewidth=2, label=f"p{p}")
    axes[2].set_xlabel("time ahead (s)"); axes[2].set_ylabel("L2 (m)")
    axes[2].set_title("Per-waypoint L2 percentiles")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_correlation_matrix(rows, out_path):
    """Correlation between various metrics."""
    speeds = np.array([r['speed'] for r in rows])
    ades = np.array([r['ade'] for r in rows])
    fdes = np.array([r['fde'] for r in rows])
    gts = np.array([np.linalg.norm(r['gt'][-1]) for r in rows])
    preds = np.array([np.linalg.norm(r['pred'][-1]) for r in rows])
    fwd = np.array([r['forward_err'] for r in rows])
    lat = np.array([r['lateral_err'] for r in rows])
    wp = np.array([r['per_wp_ade'] for r in rows])  # [N, 6]
    # Build correlation matrix
    cols = [speeds, ades, fdes, gts, preds, fwd, lat, wp[:,0], wp[:,1], wp[:,2], wp[:,3], wp[:,4], wp[:,5]]
    labels = ['speed', 'ADE', 'FDE', 'GT_disp', 'Pred_disp', 'FwdErr', 'LatErr',
              'wp1', 'wp2', 'wp3', 'wp4', 'wp5', 'wp6']
    M = np.array([c for c in cols])
    corr = np.corrcoef(M)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha='center', va='center',
                    color='white' if abs(corr[i,j]) > 0.5 else 'black', fontsize=9)
    plt.colorbar(im, label='correlation')
    ax.set_title("Fig: Correlation matrix — all metrics", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_directional_error(rows, out_path):
    """Polar / 2D histogram of error direction (angle)."""
    fwd = np.array([r['forward_err'] for r in rows])
    lat = np.array([r['lateral_err'] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # 2D histogram
    h = axes[0].hist2d(fwd, lat, bins=30, cmap='hot', cmin=1)
    axes[0].plot([0, max(fwd.max(), lat.max())], [0, max(fwd.max(), lat.max())], 'w--', alpha=0.4)
    axes[0].set_xlabel("Forward error (m)"); axes[0].set_ylabel("Lateral error (m)")
    axes[0].set_title("Error-direction heatmap (forward × lateral)")
    plt.colorbar(h[3], ax=axes[0], label='count')
    axes[0].set_aspect('equal')
    # polar: angle = atan2(lateral, forward)
    angle = np.arctan2(lat, fwd) * 180 / np.pi
    axes[1].hist(angle, bins=36, range=(-180, 180), color='#3b82f6',
                  edgecolor='k', alpha=0.8)
    axes[1].axvline(0, color='red', linestyle='--', alpha=0.6, label='pure forward')
    axes[1].set_xlabel("error direction (deg)\n0=pure forward, +90=right, -90=left, ±180=backward")
    axes[1].set_ylabel("count")
    axes[1].set_title("Error-direction angular histogram")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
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
    print(f"[viz] loading {args.jsonl}", flush=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[viz] {len(rows)} rows loaded", flush=True)

    print("\n[A] Scene × speed heatmap", flush=True)
    fig_heatmap_speed_scene(rows, os.path.join(args.out_dir, "fig_heatmap_speed_scene.png"))
    print("\n[B] Speed/displacement analysis", flush=True)
    fig_speed_accuracy(rows, os.path.join(args.out_dir, "fig_speed_accuracy.png"))
    print("\n[C] Per-waypoint decomposition with CI", flush=True)
    fig_per_waypoint_decomposition(rows, os.path.join(args.out_dir, "fig_per_waypoint_ci.png"))
    print("\n[D] Correlation matrix", flush=True)
    fig_correlation_matrix(rows, os.path.join(args.out_dir, "fig_correlation_matrix.png"))
    print("\n[E] Directional error analysis", flush=True)
    fig_directional_error(rows, os.path.join(args.out_dir, "fig_directional_error.png"))
    print(f"\nAll done in {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()