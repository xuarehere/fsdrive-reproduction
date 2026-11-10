"""Split the dashboard/poster into individual panels.

Each metric gets its own clean, focused figure with full annotations.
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
                'forward_err_per_wp': [float(np.linalg.norm(p[0]-g[0])) for p, g in zip(pred, gt)],
                'lateral_err_per_wp': [float(np.linalg.norm(p[1]-g[1])) for p, g in zip(pred, gt)],
                'forward_err': float(np.linalg.norm(pred[:,0] - gt[:,0])),
                'lateral_err': float(np.linalg.norm(pred[:,1] - gt[:,1])),
            })
    return rows


def fig_per_waypoint_alone(rows, out_path):
    """Just the per-waypoint L2 bar plot with values."""
    diffs = np.array([r['per_wp_ade'] for r in rows])
    times = np.array([0.5 * (i + 1) for i in range(6)])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(times, diffs.mean(axis=0), width=0.35, color='#3b82f6',
           yerr=1.96 * diffs.std(axis=0) / np.sqrt(len(diffs)),
           capsize=4, error_kw={'linewidth': 1.5})
    for i, v in enumerate(diffs.mean(axis=0)):
        ax.text(times[i], v + 0.05, f"{v:.3f}", ha='center', fontsize=10, fontweight='bold')
    ax.set_xlabel("time ahead (s)", fontsize=11)
    ax.set_ylabel("L2 displacement error (m)", fontsize=11)
    ax.set_title("Per-waypoint L2 (mean ± 95% CI)", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, diffs.mean(axis=0).max() * 1.15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_speed_bucket_alone(rows, out_path):
    """Just the speed bucket ADE/FDE bar plot."""
    speeds = np.array([r['speed'] for r in rows])
    ades = np.array([r['ade'] for r in rows])
    fdes = np.array([r['fde'] for r in rows])
    buckets = [(0, 2), (2, 5), (5, 10), (10, 50)]
    ba = []; bf = []; bl = []; bn = []
    for lo, hi in buckets:
        m = (speeds >= lo) & (speeds < hi)
        ba.append(ades[m].mean() if m.sum() > 0 else 0)
        bf.append(fdes[m].mean() if m.sum() > 0 else 0)
        bl.append(f"[{lo},{hi})")
        bn.append(m.sum())
    x = np.arange(len(ba))
    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - 0.2, ba, width=0.4, color='#3b82f6', label='ADE')
    bars2 = ax.bar(x + 0.2, bf, width=0.4, color='#ef4444', label='FDE')
    for i, (a, f) in enumerate(zip(ba, bf)):
        ax.text(i - 0.2, a + 0.05, f"{a:.2f}", ha='center', fontsize=11, fontweight='bold')
        ax.text(i + 0.2, f + 0.05, f"{f:.2f}", ha='center', fontsize=11, fontweight='bold')
    labels = [f"{l}\nn={n}" for l, n in zip(bl, bn)]
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("L2 displacement error (m)", fontsize=11)
    ax.set_title("ADE / FDE by speed bucket (m/s)", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(fontsize=11, loc='upper right')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_paper_comparison_alone(rows, out_path):
    """Just the paper comparison bars."""
    diffs = np.array([r['per_wp_ade'] for r in rows])
    labels = ['L2@1s', 'L2@2s', 'L2@3s', 'Avg']
    stp_1s = diffs[:, 1].mean()
    stp_2s = diffs[:, 1:4].mean()
    stp_3s = diffs[:, 1:6].mean()
    ours = [stp_1s, stp_2s, stp_3s, np.mean([stp_1s, stp_2s, stp_3s])]
    paper = [0.28, 0.52, 0.80, 0.53]
    paper_star = [0.14, 0.25, 0.46, 0.28]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(4); w = 0.25
    ax.bar(x - w, ours, width=w, color='#3b82f6', label='Ours (v8)')
    ax.bar(x, paper, width=w, color='#10b981', label='FSDrive (paper, no ego)')
    ax.bar(x + w, paper_star, width=w, color='#f59e0b', label='FSDrive* (paper, w/ ego)')
    for i, v in enumerate(ours): ax.text(i - w, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    for i, v in enumerate(paper): ax.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    for i, v in enumerate(paper_star): ax.text(i + w, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("L2 (m) — ST-P3 cumulative-avg metric", fontsize=11)
    ax.set_title("Comparison to paper Table 1 (Qwen2-VL-2B)", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(fontsize=10, loc='upper left')
    ax.set_ylim(0, max(max(ours), max(paper), max(paper_star)) * 1.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_paper_comparison_uniad_alone(rows, out_path):
    """UniAD comparison alone."""
    diffs = np.array([r['per_wp_ade'] for r in rows])
    labels = ['L2@1s', 'L2@2s', 'L2@3s', 'Avg']
    ours = [diffs[:,1].mean(), diffs[:,3].mean(), diffs[:,5].mean(), (diffs[:,1].mean()+diffs[:,3].mean()+diffs[:,5].mean())/3]
    paper = [0.40, 0.89, 1.60, 0.96]
    paper_star = [0.18, 0.39, 0.77, 0.45]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(4); w = 0.25
    ax.bar(x - w, ours, width=w, color='#3b82f6', label='Ours (v8)')
    ax.bar(x, paper, width=w, color='#10b981', label='FSDrive (paper, no ego)')
    ax.bar(x + w, paper_star, width=w, color='#f59e0b', label='FSDrive* (paper, w/ ego)')
    for i, v in enumerate(ours): ax.text(i - w, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    for i, v in enumerate(paper): ax.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    for i, v in enumerate(paper_star): ax.text(i + w, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("L2 (m) — UniAD single-time metric", fontsize=11)
    ax.set_title("Comparison to paper Table 1 (UniAD)", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend(fontsize=10, loc='upper left')
    ax.set_ylim(0, max(max(ours), max(paper), max(paper_star)) * 1.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_speed_ade_scatter_alone(rows, out_path):
    """Just speed vs ADE scatter, colored by FDE."""
    speeds = np.array([r['speed'] for r in rows])
    ades = np.array([r['ade'] for r in rows])
    fdes = np.array([r['fde'] for r in rows])
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(speeds, ades, c=fdes, cmap='hot', s=25, alpha=0.75,
                    edgecolors='k', linewidth=0.3)
    ax.set_xlabel("current speed (m/s)", fontsize=10)
    ax.set_ylabel("ADE (m)", fontsize=10)
    ax.set_title("Speed vs ADE (colored by FDE)", fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax, label='FDE (m)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_error_cdf_alone(rows, out_path):
    """Just error CDF."""
    ades = np.array([r['ade'] for r in rows])
    fdes = np.array([r['fde'] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sorted_ade = np.sort(ades)
    cdf = np.arange(1, len(sorted_ade) + 1) / len(sorted_ade)
    axes[0].plot(sorted_ade, cdf, color='#3b82f6', lw=2.5, label='ADE')
    for p in [0.25, 0.5, 0.75, 0.9]:
        v = np.percentile(ades, p * 100)
        axes[0].axvline(v, color='gray', ls='--', alpha=0.4)
        axes[0].text(v, p, f" p{int(p*100)}={v:.2f}", fontsize=9)
    axes[0].set_xlabel("ADE (m)"); axes[0].set_ylabel("cumulative fraction")
    axes[0].set_title("ADE cumulative distribution", fontsize=11, fontweight='bold')
    axes[0].grid(True, alpha=0.3); axes[0].legend()
    axes[0].set_xlim(0, np.percentile(ades, 99))
    sorted_fde = np.sort(fdes)
    axes[1].plot(sorted_fde, cdf, color='#ef4444', lw=2.5, label='FDE')
    for p in [0.25, 0.5, 0.75, 0.9]:
        v = np.percentile(fdes, p * 100)
        axes[1].axvline(v, color='gray', ls='--', alpha=0.4)
        axes[1].text(v, p, f" p{int(p*100)}={v:.2f}", fontsize=9)
    axes[1].set_xlabel("FDE (m)"); axes[1].set_ylabel("cumulative fraction")
    axes[1].set_title("FDE cumulative distribution", fontsize=11, fontweight='bold')
    axes[1].grid(True, alpha=0.3); axes[1].legend()
    axes[1].set_xlim(0, np.percentile(fdes, 99))
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def fig_pred_vs_gt_disp_alone(rows, out_path):
    """Just the pred vs GT displacement scatter."""
    gt_disp = np.array([np.linalg.norm(r['gt'][-1]) for r in rows])
    pred_disp = np.array([np.linalg.norm(r['pred'][-1]) for r in rows])
    ades = np.array([r['ade'] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(gt_disp, pred_disp, c=ades, cmap='RdYlGn_r', vmin=0, vmax=2.5,
                    s=25, edgecolors='k', linewidth=0.3)
    lim = max(gt_disp.max(), pred_disp.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', alpha=0.4, label='y=x (perfect)')
    ax.set_xlabel("GT displacement (m)", fontsize=10)
    ax.set_ylabel("Pred displacement (m)", fontsize=10)
    ax.set_title(f"Pred vs GT displacement (corr={np.corrcoef(gt_disp,pred_disp)[0,1]:.3f})", fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    ax.set_aspect('equal')
    plt.colorbar(sc, ax=ax, label='ADE (m)')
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
    rows = load_results(args.jsonl, args.enriched)
    print(f"[viz] {len(rows)} rows", flush=True)
    print("\n--- individual figures (no composite) ---", flush=True)
    fig_per_waypoint_alone(rows, os.path.join(args.out_dir, "individual_per_waypoint.png"))
    fig_speed_bucket_alone(rows, os.path.join(args.out_dir, "individual_speed_bucket.png"))
    fig_paper_comparison_alone(rows, os.path.join(args.out_dir, "individual_paper_stp3.png"))
    fig_paper_comparison_uniad_alone(rows, os.path.join(args.out_dir, "individual_paper_uniad.png"))
    fig_speed_ade_scatter_alone(rows, os.path.join(args.out_dir, "individual_speed_ade.png"))
    fig_error_cdf_alone(rows, os.path.join(args.out_dir, "individual_error_cdf.png"))
    fig_pred_vs_gt_disp_alone(rows, os.path.join(args.out_dir, "individual_pred_vs_gt.png"))
    print("Done", flush=True)


if __name__ == "__main__":
    main()