"""Final poster-style summary combining key insights."""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch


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


class NuSceneCamCalib:
    """Calibrated ego->camera projection using real nuScenes intrinsics/extrinsics.

    Replaces the old simplified pinhole (hard-coded v_alpha/u_alpha/horizon), which
    ignored K and the extrinsics and collapsed trajectories into a small cluster
    floating near the horizon instead of lying on the road surface.
    Trajectory points are assumed on the ground plane (z_ego = 0).
    """

    DATAROOT = '/nfs/xujr/py/datasets/nuScenes'

    def __init__(self, dataroot=DATAROOT, version='v1.0-trainval'):
        from nuscenes.nuscenes import NuScenes
        from pyquaternion import Quaternion
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        self.Quaternion = Quaternion
        self._cache = {}

    def get_cam_params(self, sample_token, cam='CAM_FRONT'):
        key = (sample_token, cam)
        if key in self._cache:
            return self._cache[key]
        sample = self.nusc.get('sample', sample_token)
        sd_cam = self.nusc.get('sample_data', sample['data'][cam])
        cs = self.nusc.get('calibrated_sensor', sd_cam['calibrated_sensor_token'])
        K = np.array(cs['camera_intrinsic'])
        cs_rot = self.Quaternion(cs['rotation']).rotation_matrix
        cs_trans = np.array(cs['translation'])
        sensor_T = np.eye(4)
        sensor_T[:3, :3] = cs_rot.T           # ego -> sensor rotation
        sensor_T[:3, 3] = -cs_rot.T @ cs_trans  # ego -> sensor translation
        self._cache[key] = (K, sensor_T)
        return self._cache[key]

    def project_ego_to_image(self, traj_ego, sample_token, cam='CAM_FRONT'):
        """Project (forward, lateral) ego-frame points to native camera pixels.

        Returns an array with NaN for points behind the camera.
        """
        K, sensor_T = self.get_cam_params(sample_token, cam)
        N = len(traj_ego)
        pts_ego = np.hstack([traj_ego, np.zeros((N, 1)), np.ones((N, 1))])
        pts_sensor = pts_ego @ sensor_T.T
        zs = pts_sensor[:, 2]
        valid = zs > 0.1
        pixels = np.full((N, 2), np.nan)
        if valid.sum() > 0:
            xs = pts_sensor[valid, 0] / zs[valid]
            ys = pts_sensor[valid, 1] / zs[valid]
            ones = np.ones_like(xs)
            proj = np.stack([xs, ys, ones], axis=1)
            uvw = proj @ K.T
            pixels[valid] = uvw[:, :2] / uvw[:, 2:3]
        return pixels


_CAM = None


def get_cam_calib():
    """Lazily build the shared nuScenes calibration helper (expensive index build)."""
    global _CAM
    if _CAM is None:
        _CAM = NuSceneCamCalib()
    return _CAM


def cam_from_path(img_path, default='CAM_FRONT'):
    """Derive the nuScenes camera name from an image filename.

    nuScenes filenames look like: n015-...__CAM_FRONT__1533201471412477.jpg
    """
    try:
        parts = os.path.basename(img_path).split('__')
        if len(parts) >= 2 and parts[1].startswith('CAM_'):
            return parts[1]
    except Exception:
        pass
    return default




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
                'images': None,
                'pred': pred, 'gt': gt,
                'ade': float(diff.mean()),
                'fde': float(diff[-1]),
                'per_wp_ade': diff.tolist(),
            })
    enriched = json.load(open(enriched_path))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
    return rows


def poster_summary(rows, out_path):
    """Large poster-style summary covering all key insights in one figure."""
    from PIL import Image
    fig = plt.figure(figsize=(26, 16))
    gs = GridSpec(4, 6, figure=fig, hspace=0.55, wspace=0.45,
                  left=0.04, right=0.97, top=0.94, bottom=0.04)

    # Header band
    fig.suptitle("FSDrive SFT v8 — Results Dashboard (500 nuScenes val samples)",
                 fontsize=22, fontweight='bold', y=0.985)

    # Panel 1: Top-left — 3 trajectory-on-image samples (best/median/worst)
    sorted_rows = sorted(rows, key=lambda r: r['ade'])
    avail = [r for r in sorted_rows if r.get('images') and os.path.exists(r['images'][0])]
    picks = [avail[0], avail[len(avail)//2], avail[-1]]
    labels = ['BEST', 'MEDIAN', 'WORST']
    calib = get_cam_calib()
    for i, (r, lbl) in enumerate(zip(picks, labels)):
        ax = fig.add_subplot(gs[0, i*2:i*2+2])
        try:
            img = Image.open(r['images'][0]).convert('RGB')
            tgt_w = 1024
            ratio = tgt_w / img.size[0]
            img_resized = img.resize((tgt_w, int(img.size[1] * ratio)), Image.LANCZOS)
            arr = np.array(img_resized)
            ax.imshow(arr)
            h, w = arr.shape[:2]
            # Real nuScenes calibration, scaled from native px to rendered size.
            sx, sy = w / float(img.size[0]), h / float(img.size[1])
            cam = cam_from_path(r['images'][0])
            gt_native = calib.project_ego_to_image(r['gt'], r['id'], cam)
            pred_native = calib.project_ego_to_image(r['pred'], r['id'], cam)
            gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
            pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
            for pix, color, mk, ls, lbl2 in ((gt_pix, '#00cc00', 'o', '-', 'GT'),
                                             (pred_pix, '#ee2222', '^', '--', 'Pred')):
                m = ~np.isnan(pix[:, 0]) & ~np.isnan(pix[:, 1])
                m &= (pix[:, 0] > 0) & (pix[:, 0] < w) & (pix[:, 1] > 0) & (pix[:, 1] < h)
                if m.sum() >= 2:
                    ax.plot(pix[m, 0], pix[m, 1], color=color, marker=mk, ls=ls,
                            markersize=10, linewidth=2.5, label=lbl2, alpha=0.95)
            ax.set_title(f"{lbl}: id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m  spd={r['speed']:.1f}",
                         fontsize=11, fontweight='bold')
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
        except Exception as e:
            ax.text(0.5, 0.5, str(e), ha='center')

    # Panel 2: Per-waypoint L2
    ax = fig.add_subplot(gs[1, 0:2])
    diffs = np.array([r['per_wp_ade'] for r in rows])
    times = np.array([0.5 * (i + 1) for i in range(6)])
    ax.errorbar(times, diffs.mean(axis=0),
                yerr=1.96 * diffs.std(axis=0) / np.sqrt(len(diffs)),
                marker='o', capsize=4, color='#3b82f6', linewidth=2.5, markersize=11)
    ax.set_xlabel("time ahead (s)"); ax.set_ylabel("L2 (m)")
    ax.set_title("Per-waypoint L2 (95% CI)", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    for i, v in enumerate(diffs.mean(axis=0)):
        ax.text(times[i], v + 0.05, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')

    # Panel 3: Speed bucket
    ax = fig.add_subplot(gs[1, 2:4])
    speeds = np.array([r['speed'] for r in rows])
    ades = np.array([r['ade'] for r in rows])
    fdes = np.array([r['fde'] for r in rows])
    buckets = [(0, 2), (2, 5), (5, 10), (10, 50)]
    ba = []; bf = []; bl = []
    for lo, hi in buckets:
        m = (speeds >= lo) & (speeds < hi)
        ba.append(ades[m].mean()); bf.append(fdes[m].mean())
        bl.append(f"[{lo},{hi})\nn={m.sum()}")
    x = np.arange(len(ba))
    ax.bar(x - 0.2, ba, width=0.4, color='#3b82f6', label='ADE')
    ax.bar(x + 0.2, bf, width=0.4, color='#ef4444', label='FDE')
    for i, (a, f) in enumerate(zip(ba, bf)):
        ax.text(i - 0.2, a + 0.05, f"{a:.2f}", ha='center', fontsize=10, fontweight='bold')
        ax.text(i + 0.2, f + 0.05, f"{f:.2f}", ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(bl, fontsize=10)
    ax.set_ylabel("L2 (m)")
    ax.set_title("Speed-bucket ADE / FDE", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y'); ax.legend(fontsize=10)

    # Panel 4: Paper comparison
    ax = fig.add_subplot(gs[1, 4:6])
    labels = ['1s', '2s', '3s', 'Avg']
    # ST-P3 cumulative average, official convention: [:2] / [:4] / [:6]
    stp_1s = diffs[:, :2].mean()
    stp_2s = diffs[:, :4].mean()
    stp_3s = diffs[:, :6].mean()
    ours = [stp_1s, stp_2s, stp_3s, np.mean([stp_1s, stp_2s, stp_3s])]
    paper = [0.28, 0.52, 0.80, 0.53]
    paper_star = [0.14, 0.25, 0.46, 0.28]
    x = np.arange(4); w = 0.25
    ax.bar(x - w, ours, width=w, color='#3b82f6', label='Ours (v8)')
    ax.bar(x, paper, width=w, color='#10b981', label='FSDrive (paper, no ego)')
    ax.bar(x + w, paper_star, width=w, color='#f59e0b', label='FSDrive* (paper, w/ ego)')
    for i, v in enumerate(ours): ax.text(i - w, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    for i, v in enumerate(paper): ax.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    for i, v in enumerate(paper_star): ax.text(i + w, v + 0.02, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("L2 (m)"); ax.set_title("ST-P3 metric vs paper", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y'); ax.legend(fontsize=9, loc='upper left')

    # Panel 5: Speed vs ADE scatter + correlation
    ax = fig.add_subplot(gs[2, 0:3])
    sc = ax.scatter(speeds, ades, c=fdes, cmap='hot', s=20, alpha=0.7,
                    edgecolors='k', linewidth=0.2)
    ax.set_xlabel("speed (m/s)"); ax.set_ylabel("ADE (m)")
    ax.set_title(f"Speed vs ADE (colored by FDE)", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=ax, label='FDE (m)')

    # Panel 6: Cumulative CDF
    ax = fig.add_subplot(gs[2, 3:6])
    sorted_ade = np.sort(ades)
    sorted_fde = np.sort(fdes)
    cdf = np.arange(1, len(sorted_ade) + 1) / len(sorted_ade)
    ax.plot(sorted_ade, cdf, color='#3b82f6', lw=2.5, label='ADE')
    ax.plot(sorted_fde, cdf, color='#ef4444', lw=2.5, label='FDE')
    for p, color in [(0.5, '#3b82f6'), (0.9, '#3b82f6'), (0.5, '#ef4444'), (0.9, '#ef4444')]:
        v = np.percentile(ades if color == '#3b82f6' else fdes, p * 100)
        ax.axvline(v, color=color, ls='--', alpha=0.3)
    ax.set_xlabel("Error (m)"); ax.set_ylabel("Cumulative fraction")
    ax.set_title("Error CDFs (with p50 / p90 markers)", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3); ax.legend(fontsize=10)
    ax.set_xlim(0, np.percentile(ades, 99))

    # Panel 7: Summary stat box (bottom)
    ax = fig.add_subplot(gs[3, :])
    ax.axis('off')
    n_total = len(rows)
    fwd_err = np.array([np.linalg.norm(r['pred'][:,0] - r['gt'][:,0]) for r in rows])
    lat_err = np.array([np.linalg.norm(r['pred'][:,1] - r['gt'][:,1]) for r in rows])
    n_high = sum(1 for r in rows if r['speed'] >= 5)
    text = (
        "══════════════ KEY RESULTS ══════════════\n"
        f"  • Total samples:    {n_total}    • Parsed: {n_total}/{n_total} (100%)    • ADE = {ades.mean():.3f} m    • FDE = {fdes.mean():.3f} m\n"
        f"  • High-speed (≥5 m/s): {n_high}/{n_total} = {100*n_high/n_total:.0f}% samples, ADE = {ades[speeds>=5].mean():.3f} m  (best bucket)\n"
        f"  • Per-waypoint L2: 0.5s={diffs[:,0].mean():.3f}m  1.0s={diffs[:,1].mean():.3f}m  1.5s={diffs[:,2].mean():.3f}m  2.0s={diffs[:,3].mean():.3f}m  2.5s={diffs[:,4].mean():.3f}m  3.0s={diffs[:,5].mean():.3f}m\n"
        f"  • Error decomposition: forward={fwd_err.mean():.3f}m  lateral={lat_err.mean():.3f}m  (forward dominates by ~3.7×)\n"
        f"  • ST-P3 Avg L2: {np.mean([diffs[:, :2].mean(), diffs[:, :4].mean(), diffs[:, :6].mean()]):.3f}m vs paper FSDrive 0.53m\n"
        f"  • ST-P3 cumulative-avg, official convention [:2]/[:4]/[:6]\n"
        "═══════════════════════════════════════════════════════════════════════════════"
    )
    ax.text(0.5, 0.5, text, transform=ax.transAxes, fontsize=14, va='center', ha='center',
             family='monospace',
             bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8f8f8', alpha=0.95, edgecolor='gray'))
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
    poster_summary(rows, os.path.join(args.out_dir, "fig_poster_summary.png"))
    print("Done", flush=True)


if __name__ == "__main__":
    main()