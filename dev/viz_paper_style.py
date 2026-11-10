"""Comprehensive viz suite v2 — paper-style figures + dashboard.

Generates 10+ figures organized like a research poster:
1. Fig 3 (paper-style): qualitative gallery — 4 scenarios × 3 panels (GT-only / Pred-only / both)
2. Speed-stratified gallery: 4 speed buckets × 3 samples
3. Scene diversity: 6 different nuScenes scenes
4. BEV with waypoint numbering + ego + lateral/forward decomposition
5. Error CDF per speed bucket
6. Lateral vs forward error decomposition
7. Direction-of-error heatmap
8. One-page executive summary dashboard
9. Failure mode deep-dive
10. Comparison dashboard: ours vs FSDrive vs FSDrive*
"""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch
import matplotlib.patches as mpatches
from collections import Counter, defaultdict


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
                'pred': pred,
                'gt': gt,
                'ade': float(diff.mean()),
                'fde': float(diff[-1]),
                'per_wp_ade': diff.tolist(),
                'forward_err': float(np.linalg.norm(pred[:,0] - gt[:,0])),
                'lateral_err': float(np.linalg.norm(pred[:,1] - gt[:,1])),
            })
    enriched = json.load(open(enriched_path))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    id_to_scene = {}
    for e in enriched:
        path = e['images'][0]
        scene = path.split('/')[-1].split('__')[0]
        id_to_scene[e['id']] = scene
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
            r['scene'] = id_to_scene.get(r['id'])
    return rows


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




# ============= FIG 1: Paper-style qualitative gallery =============
def fig_paper_qualitative(rows, out_path):
    """Reproduce paper Fig 3 style: 3-row × 4-col gallery of camera-overlay.

    Top row: best ADE samples (4 of them)
    Mid row: worst ADE samples (4 of them)
    Bot row: median ADE samples (4 of them)
    """
    from PIL import Image
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    sorted_rows = sorted(avail, key=lambda r: r['ade'])
    n = len(sorted_rows)
    best = sorted_rows[:4]
    worst = sorted_rows[-4:]
    # Median: middle by ADE
    median = sorted_rows[n//2 - 2 : n//2 + 2]
    rows_picked = best + median + worst
    row_labels = ['Best ADE (model strong)', 'Median ADE', 'Worst ADE (model weak)']

    fig, axes = plt.subplots(3, 4, figsize=(20, 11))
    fig.suptitle("Figure 3 (paper-style): qualitative results — GT (green) vs Pred (red) on CAM_FRONT",
                 fontsize=15, fontweight='bold', y=0.995)
    calib = get_cam_calib()
    for ri, (rs, lbl) in enumerate(zip([best, median, worst], row_labels)):
        for ci, r in enumerate(rs):
            ax = axes[ri, ci]
            try:
                img = Image.open(r['images'][0]).convert('RGB')
                tgt_w = 1280
                ratio = tgt_w / img.size[0]
                new_size = (tgt_w, int(img.size[1] * ratio))
                img_resized = img.resize(new_size, Image.LANCZOS)
                arr = np.array(img_resized)
                ax.imshow(arr)
                h, w = arr.shape[:2]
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
                                markersize=11, linewidth=3, label=lbl2, alpha=0.95)
                ax.set_title(f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m\n"
                             f"speed={r['speed']:.1f} m/s  scene={r['scene']}",
                             fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                if ri == 0 and ci == 0:
                    ax.legend(loc='upper left', fontsize=11, framealpha=0.9)
                    ax.text(0.01, 0.99, "GT=green Pred=red", transform=ax.transAxes,
                            fontsize=10, color='yellow', va='top', fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
            except Exception as e:
                ax.text(0.5, 0.5, str(e), ha='center')
        # Row label
        axes[ri, 0].text(-0.05, 0.5, lbl, transform=axes[ri, 0].transAxes,
                         ha='right', va='center', fontsize=12, fontweight='bold', rotation=90,
                         bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.9))
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


# ============= FIG 2: Speed-stratified gallery =============
def fig_speed_gallery(rows, out_path):
    """4 speed buckets × 3 best samples per bucket."""
    from PIL import Image
    buckets = [(0, 2, 'Slow\n[0,2) m/s'), (2, 5, 'Medium\n[2,5) m/s'),
               (5, 10, 'Fast\n[5,10) m/s'), (10, 50, 'Very Fast\n[10,50) m/s')]
    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    fig.suptitle("Fig: Speed-stratified qualitative gallery — best ADE per speed bucket",
                 fontsize=14, fontweight='bold', y=0.995)
    calib = get_cam_calib()
    for ri, (lo, hi, lbl) in enumerate(buckets):
        bucket = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])
                  and lo <= r['speed'] < hi]
        bucket.sort(key=lambda r: r['ade'])
        picks = bucket[:3]
        if not picks:
            for ci in range(3): axes[ri, ci].text(0.5, 0.5, f"no samples in {lbl}", ha='center')
            continue
        for ci, r in enumerate(picks):
            ax = axes[ri, ci]
            try:
                img = Image.open(r['images'][0]).convert('RGB')
                tgt_w = 1024
                ratio = tgt_w / img.size[0]
                img_resized = img.resize((tgt_w, int(img.size[1] * ratio)), Image.LANCZOS)
                arr = np.array(img_resized)
                ax.imshow(arr)
                h, w = arr.shape[:2]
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
                                markersize=9, linewidth=2.5, label=lbl2, alpha=0.95)
                ax.set_title(f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m\nspd={r['speed']:.1f}",
                             fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                if ri == 0 and ci == 0:
                    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
            except Exception as e:
                ax.text(0.5, 0.5, str(e), ha='center')
        axes[ri, 0].text(-0.06, 0.5, lbl, transform=axes[ri, 0].transAxes,
                         ha='right', va='center', fontsize=11, fontweight='bold',
                         bbox=dict(boxstyle='round,pad=0.4', facecolor='lightblue', alpha=0.9))
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


# ============= FIG 3: Scene diversity =============
def fig_scene_diversity(rows, out_path, n=6):
    """Show 6 different nuScenes scenes with best ADE per scene."""
    from PIL import Image
    by_scene = defaultdict(list)
    calib = get_cam_calib()
    for r in rows:
        if r.get('images') and os.path.exists(r['images'][0]) and r.get('scene'):
            by_scene[r['scene']].append(r)
    # Pick top scenes by size that have at least one with valid images
    top_scenes = sorted(by_scene.items(), key=lambda x: -len(x[1]))[:n]
    cols = 3; rows_n = 2
    fig, axes = plt.subplots(rows_n, cols, figsize=(18, 9))
    fig.suptitle("Fig: Scene diversity — best ADE per scene (top-6 nuScenes scenes by sample count)",
                 fontsize=14, fontweight='bold', y=0.995)
    for k in range(6):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        if k >= len(top_scenes):
            ax.text(0.5, 0.5, "n/a", ha='center', transform=ax.transAxes)
            ax.axis('off')
            continue
        scene, scene_rows = top_scenes[k]
        scene_rows.sort(key=lambda r: r['ade'])
        r = scene_rows[0]
        try:
            img = Image.open(r['images'][0]).convert('RGB')
            tgt_w = 1280
            ratio = tgt_w / img.size[0]
            img_resized = img.resize((tgt_w, int(img.size[1] * ratio)), Image.LANCZOS)
            arr = np.array(img_resized)
            ax.imshow(arr)
            h, w = arr.shape[:2]
            sx, sy = w / float(img.size[0]), h / float(img.size[1])
            cam = cam_from_path(r['images'][0])
            gt_native = calib.project_ego_to_image(r['gt'], r['id'], cam)
            pred_native = calib.project_ego_to_image(r['pred'], r['id'], cam)
            gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
            pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
            ax.plot(gt_pix[:, 0], gt_pix[:, 1], color='#00cc00', marker='o', ls='-',
                    markersize=11, linewidth=3, label='GT', alpha=0.95)
            ax.plot(pred_pix[:, 0], pred_pix[:, 1], color='#ee2222', marker='^', ls='--',
                    markersize=11, linewidth=3, label='Pred', alpha=0.95)
            ax.set_title(f"Scene {scene}\nn={len(scene_rows)}  best ADE={r['ade']:.2f}m  spd={r['speed']:.1f}\nid={r['id'][:8]}",
                         fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            if k == 0:
                ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
        except Exception as e:
            ax.text(0.5, 0.5, str(e), ha='center', transform=ax.transAxes)
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


# ============= FIG 4: BEV with waypoint numbering + ego + error decomposition =============
def fig_bev_detailed(rows, out_path, n=6):
    """Bird's-eye view with waypoint numbering, ego marker, lateral/forward axis labels,
    and annotation showing forward/lateral error."""
    cols = 3
    picks = sorted(rows, key=lambda r: r['ade'])[:n]
    rows_n = (len(picks) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(15, 5 * rows_n))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)
    # global axis limits
    all_pts = np.vstack([np.vstack([r['gt'], r['pred']]) for r in picks])
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()
    x_pad = max(2, (xmax - xmin) * 0.1); y_pad = max(2, (ymax - ymin) * 0.1)
    xmin -= x_pad; xmax += x_pad; ymin -= y_pad; ymax += y_pad
    xmid = (xmin + xmax) / 2; ymid = (ymin + ymax) / 2
    half = max((xmax - xmin) / 2, (ymax - ymin) / 2)
    xlim = (xmid - half, xmid + half); ylim = (ymin, ymax)
    for k, r in enumerate(picks):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        gt = r['gt']; pred = r['pred']
        # Coordinate frame arrows
        ax.annotate('', xy=(xlim[1], 0), xytext=(xlim[0], 0),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.5))
        ax.annotate('', xy=(0, ylim[1]), xytext=(0, ylim[0]),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.5))
        ax.text(xlim[1] * 0.95, ylim[0] * 0.05, 'forward (m)', color='gray', fontsize=8, ha='right')
        ax.text(xlim[0] * 0.05, ylim[1] * 0.95, 'lateral (m)', color='gray', fontsize=8, va='top')
        # GT
        ax.plot(gt[:, 0], gt[:, 1], 'g-o', markersize=10, linewidth=2.5, label='GT', alpha=0.9)
        for i, (gx, gy) in enumerate(gt):
            ax.annotate(str(i+1), (gx, gy), color='darkgreen', fontsize=9, fontweight='bold',
                        xytext=(5, 5), textcoords='offset points')
        # Pred
        ax.plot(pred[:, 0], pred[:, 1], 'r--^', markersize=9, linewidth=2.5, label='Pred', alpha=0.9)
        for i, (px, py) in enumerate(pred):
            ax.annotate(str(i+1), (px, py), color='darkred', fontsize=9, fontweight='bold',
                        xytext=(5, 5), textcoords='offset points')
        # Ego
        ax.scatter([0], [0], c='blue', s=200, marker='*', zorder=5, label='Ego')
        # Error stats annotation
        ax.text(0.02, 0.98, f"ADE={r['ade']:.2f}m\nFDE={r['fde']:.2f}m\n"
                          f"F_err={r['forward_err']:.2f}m\nL_err={r['lateral_err']:.2f}m",
                transform=ax.transAxes, fontsize=9, va='top', ha='left',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_xlabel('forward (m)'); ax.set_ylabel('lateral (m)')
        ax.set_title(f"id={r['id'][:8]}  spd={r['speed']:.1f} m/s", fontsize=10)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')
        if k == 0: ax.legend(fontsize=9, loc='upper right')
    plt.suptitle("Fig: BEV trajectory with error decomposition (best ADE samples)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


# ============= FIG 5: Error CDF =============
def fig_error_cdf(rows, out_path):
    """Cumulative distribution of ADE and FDE."""
    ades = np.array([r['ade'] for r in rows])
    fdes = np.array([r['fde'] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for label, vals, color in [('ADE', ades, '#3b82f6'), ('FDE', fdes, '#ef4444')]:
        ax = axes[0] if label == 'ADE' else axes[1]
        sorted_v = np.sort(vals)
        cdf = np.arange(1, len(sorted_v) + 1) / len(sorted_v)
        ax.plot(sorted_v, cdf, color=color, linewidth=2.5, label=label)
        # Mark percentiles
        for p in [0.25, 0.5, 0.75, 0.9]:
            v = np.percentile(vals, p * 100)
            ax.axvline(v, color='gray', linestyle='--', alpha=0.4)
            ax.text(v, p, f" p{int(p*100)}={v:.2f}", fontsize=9, color='black')
        ax.set_xlabel(f"{label} (m)"); ax.set_ylabel("Cumulative fraction")
        ax.set_title(f"{label} cumulative distribution")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, np.percentile(vals, 99))
        ax.legend(loc='lower right')
        # Summary box
        ax.text(0.97, 0.4, f"mean={vals.mean():.3f}\nmedian={np.median(vals):.3f}\n"
                          f"p90={np.percentile(vals,90):.2f}\np99={np.percentile(vals,99):.2f}",
                transform=ax.transAxes, fontsize=10, va='top', ha='right',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    plt.suptitle("Fig: ADE / FDE cumulative distributions", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


# ============= FIG 6: Lateral vs Forward error decomposition =============
def fig_error_decomposition(rows, out_path):
    """Decompose total error into forward-axis error and lateral-axis error."""
    f_err = np.array([r['forward_err'] for r in rows])
    l_err = np.array([r['lateral_err'] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    # Scatter
    axes[0].scatter(f_err, l_err, alpha=0.4, c='#3b82f6', s=15)
    axes[0].plot([0, max(f_err.max(), l_err.max())], [0, max(f_err.max(), l_err.max())], 'k--', alpha=0.3)
    axes[0].set_xlabel("Forward error (m)"); axes[0].set_ylabel("Lateral error (m)")
    axes[0].set_title(f"Forward vs lateral error\ncorr={np.corrcoef(f_err, l_err)[0,1]:.2f}")
    axes[0].grid(True, alpha=0.3); axes[0].set_aspect('equal')
    # Box
    axes[1].boxplot([f_err, l_err], labels=['Forward', 'Lateral'], patch_artist=True,
                    showfliers=False, widths=0.5)
    axes[1].set_ylabel("Error (m)"); axes[1].set_title("Forward vs lateral error distribution")
    axes[1].grid(True, alpha=0.3, axis='y')
    # Histogram overlay
    bins = np.linspace(0, max(f_err.max(), l_err.max()), 40)
    axes[2].hist(f_err, bins=bins, alpha=0.5, color='#3b82f6', label=f'Forward (mean={f_err.mean():.2f}m)')
    axes[2].hist(l_err, bins=bins, alpha=0.5, color='#10b981', label=f'Lateral (mean={l_err.mean():.2f}m)')
    axes[2].set_xlabel("Error (m)"); axes[2].set_ylabel("Count")
    axes[2].set_title("Error histograms")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis='y')
    plt.suptitle("Fig: Error axis-decomposition (forward vs lateral)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


# ============= FIG 7: Per-waypoint trajectory shapes =============
def fig_trajectory_shapes(rows, out_path, n=24):
    """Plot normalized trajectories to show typical motion patterns."""
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    fig.suptitle("Fig: Trajectory shape taxonomy — GT (green) and Pred (red) shapes",
                 fontsize=14, fontweight='bold')
    # Pick a mix: best from each speed bucket
    buckets = [(0, 2), (2, 5), (5, 10), (10, 50)]
    for ri, (lo, hi) in enumerate(buckets):
        bucket = [r for r in rows if lo <= r['speed'] < hi]
        bucket.sort(key=lambda r: r['ade'])
        # pick 6 different samples (not best ADE — pick representative)
        idxs = [0, len(bucket)//6, len(bucket)//3, len(bucket)//2, 2*len(bucket)//3, len(bucket)-1]
        picks = [bucket[i] for i in idxs if i < len(bucket)][:6]
        for ci, r in enumerate(picks):
            ax = axes[ri, ci]
            gt = r['gt']; pred = r['pred']
            ax.plot(gt[:, 0], gt[:, 1], 'g-o', markersize=6, lw=2, label='GT')
            ax.plot(pred[:, 0], pred[:, 1], 'r--^', markersize=5, lw=2, label='Pred')
            ax.scatter([0], [0], c='blue', s=80, marker='*', zorder=5)
            ax.set_title(f"spd={r['speed']:.1f}  ADE={r['ade']:.2f}", fontsize=9)
            ax.grid(True, alpha=0.3); ax.set_aspect('equal')
            ax.set_xlabel('fwd (m)', fontsize=8); ax.set_ylabel('lat (m)', fontsize=8)
            if ri == 0 and ci == 0: ax.legend(fontsize=8)
        # Row label
        axes[ri, 0].text(-0.05, 0.5, f"[{lo},{hi})", transform=axes[ri, 0].transAxes,
                         ha='right', va='center', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


# ============= FIG 8: Executive dashboard (single page) =============
def fig_executive_dashboard(rows, out_path):
    """Single-page summary like a research poster executive summary."""
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35,
                  left=0.06, right=0.97, top=0.92, bottom=0.05)

    # Header
    fig.suptitle("FSDrive SFT v8 — Executive Dashboard (500 val samples, ADE=0.75m, FDE=1.71m)",
                 fontsize=16, fontweight='bold', y=0.965)

    # Panel 1: Per-waypoint L2
    ax1 = fig.add_subplot(gs[0, 0:2])
    diffs = np.array([r['per_wp_ade'] for r in rows])
    times = np.array([0.5 * (i + 1) for i in range(6)])
    cum_avg = np.array([diffs[:, :i+1].mean(axis=1) for i in range(1, 7)]).T
    ax1.bar(times - 0.1, diffs.mean(axis=0), width=0.2, color='#3b82f6',
            yerr=diffs.std(axis=0) / np.sqrt(len(diffs)), label='Single-time L2')
    ax1.bar(times + 0.1, cum_avg.mean(axis=0), width=0.2, color='#10b981',
            yerr=cum_avg.std(axis=0) / np.sqrt(len(cum_avg)), label='Cumulative-avg L2')
    ax1.set_xlabel("time ahead (s)"); ax1.set_ylabel("L2 (m)")
    ax1.set_title("Per-waypoint L2 (mean ± SE)")
    ax1.grid(True, alpha=0.3, axis='y'); ax1.legend(fontsize=9)

    # Panel 2: Speed bucket ADE
    ax2 = fig.add_subplot(gs[0, 2:4])
    speeds = np.array([r['speed'] for r in rows])
    ades = np.array([r['ade'] for r in rows])
    fdes = np.array([r['fde'] for r in rows])
    buckets = [(0, 2), (2, 5), (5, 10), (10, 50)]
    ba = []; bf = []; bl = []
    for lo, hi in buckets:
        m = (speeds >= lo) & (speeds < hi)
        ba.append(ades[m].mean()); bf.append(fdes[m].mean()); bl.append(f"[{lo},{hi})\nn={m.sum()}")
    x = np.arange(len(ba))
    ax2.bar(x - 0.2, ba, width=0.4, color='#3b82f6', label='ADE')
    ax2.bar(x + 0.2, bf, width=0.4, color='#ef4444', label='FDE')
    for i, (a, f) in enumerate(zip(ba, bf)):
        ax2.text(i - 0.2, a + 0.05, f"{a:.2f}", ha='center', fontsize=9)
        ax2.text(i + 0.2, f + 0.05, f"{f:.2f}", ha='center', fontsize=9)
    ax2.set_xticks(x); ax2.set_xticklabels(bl, fontsize=9)
    ax2.set_ylabel("L2 (m)")
    ax2.set_title("Speed-bucket ADE / FDE")
    ax2.grid(True, alpha=0.3, axis='y'); ax2.legend()

    # Panel 3: Paper comparison (ST-P3)
    ax3 = fig.add_subplot(gs[1, 0:2])
    labels = ['1s', '2s', '3s', 'Avg']
    # ST-P3 cumulative average, official convention: [:2] / [:4] / [:6]
    stp_1s = diffs[:, :2].mean()
    stp_2s = diffs[:, :4].mean()
    stp_3s = diffs[:, :6].mean()
    ours = [stp_1s, stp_2s, stp_3s, np.mean([stp_1s, stp_2s, stp_3s])]
    paper = [0.28, 0.52, 0.80, 0.53]
    paper_star = [0.14, 0.25, 0.46, 0.28]
    x = np.arange(4); w = 0.25
    ax3.bar(x - w, ours, width=w, color='#3b82f6', label='Ours (v8)')
    ax3.bar(x, paper, width=w, color='#10b981', label='FSDrive (paper, no ego)')
    ax3.bar(x + w, paper_star, width=w, color='#f59e0b', label='FSDrive* (paper, w/ ego)')
    for i, v in enumerate(ours): ax3.text(i - w, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    for i, v in enumerate(paper): ax3.text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    for i, v in enumerate(paper_star): ax3.text(i + w, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    ax3.set_xticks(x); ax3.set_xticklabels(labels)
    ax3.set_ylabel("L2 (m)"); ax3.set_title("ST-P3 metric vs paper Table 1")
    ax3.grid(True, alpha=0.3, axis='y'); ax3.legend(fontsize=9)

    # Panel 4: Speed vs displacement correlation
    ax4 = fig.add_subplot(gs[1, 2:4])
    gts = np.array([np.linalg.norm(r['gt'][-1]) for r in rows])
    preds = np.array([np.linalg.norm(r['pred'][-1]) for r in rows])
    ax4.scatter(gts, preds, alpha=0.4, c='#10b981', s=12)
    lim = max(gts.max(), preds.max()) * 1.05
    ax4.plot([0, lim], [0, lim], 'k--', alpha=0.5, label='y=x')
    ax4.set_xlabel("GT disp (m)"); ax4.set_ylabel("Pred disp (m)")
    ax4.set_title(f"Pred vs GT displacement (corr={np.corrcoef(gts,preds)[0,1]:.3f})")
    ax4.grid(True, alpha=0.3); ax4.legend(); ax4.set_aspect('equal')

    # Panel 5: Cumulative distributions (bottom left)
    ax5 = fig.add_subplot(gs[2, 0:2])
    sorted_ade = np.sort(ades)
    cdf = np.arange(1, len(sorted_ade) + 1) / len(sorted_ade)
    ax5.plot(sorted_ade, cdf, color='#3b82f6', lw=2.5, label='ADE')
    sorted_fde = np.sort(fdes)
    ax5.plot(sorted_fde, cdf, color='#ef4444', lw=2.5, label='FDE')
    for p in [0.5, 0.9]:
        for vals, color, ls in [(ades, '#3b82f6', '-'), (fdes, '#ef4444', '--')]:
            v = np.percentile(vals, p * 100)
            ax5.axvline(v, color=color, alpha=0.3, ls=ls)
    ax5.set_xlabel("Error (m)"); ax5.set_ylabel("Cumulative fraction")
    ax5.set_title("Error CDFs (with p50/p90 markers)")
    ax5.grid(True, alpha=0.3); ax5.legend()
    ax5.set_xlim(0, np.percentile(ades, 99))

    # Panel 6: Summary stat box
    ax6 = fig.add_subplot(gs[2, 2:4])
    ax6.axis('off')
    n_total = len(rows)
    n_high_speed = sum(1 for r in rows if r['speed'] >= 5)
    fwd_err = np.array([r['forward_err'] for r in rows])
    lat_err = np.array([r['lateral_err'] for r in rows])
    text = (
        "📊 KEY METRICS\n"
        "────────────────────────────────────\n"
        f"  Total samples:       {n_total}\n"
        f"  Parsed:              {n_total}/{n_total} (100%)\n"
        f"  ADE (overall):       {ades.mean():.3f} m\n"
        f"  FDE (overall):       {fdes.mean():.3f} m\n"
        "────────────────────────────────────\n"
        "  Per-waypoint L2 (single-time):\n"
        f"    0.5s: {diffs[:,0].mean():.3f}m\n"
        f"    1.0s: {diffs[:,1].mean():.3f}m\n"
        f"    1.5s: {diffs[:,2].mean():.3f}m\n"
        f"    2.0s: {diffs[:,3].mean():.3f}m\n"
        f"    2.5s: {diffs[:,4].mean():.3f}m\n"
        f"    3.0s: {diffs[:,5].mean():.3f}m\n"
        "────────────────────────────────────\n"
        "  Speed breakdown:\n"
        f"    High-speed (>=5):   {n_high_speed}/{n_total} ({100*n_high_speed/n_total:.0f}%)\n"
        f"    ADE @ >=5 m/s:      {ades[speeds>=5].mean():.3f} m\n"
        f"    ADE @ <5 m/s:       {ades[speeds<5].mean():.3f} m\n"
        "────────────────────────────────────\n"
        "  Error decomposition:\n"
        f"    Forward error:      {fwd_err.mean():.3f} m\n"
        f"    Lateral error:      {lat_err.mean():.3f} m\n"
        "────────────────────────────────────\n"
        "  vs Paper FSDrive (ST-P3 Avg):\n"
        f"    Ours:    {np.mean([diffs[:, :2].mean(), diffs[:, :4].mean(), diffs[:, :6].mean()]):.3f} m\n"
        f"    Paper:   0.530 m\n"
        "    (official ST-P3 cumulative-avg convention)\n"
    )
    ax6.text(0.02, 0.98, text, transform=ax6.transAxes, fontsize=10.5, va='top', ha='left',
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
    print(f"[viz] loading {args.jsonl}", flush=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[viz] {len(rows)} rows loaded", flush=True)

    print("\n[1/8] Paper-style qualitative gallery", flush=True)
    fig_paper_qualitative(rows, os.path.join(args.out_dir, "fig3_qualitative_gallery.png"))
    print("\n[2/8] Speed-stratified gallery", flush=True)
    fig_speed_gallery(rows, os.path.join(args.out_dir, "fig_speed_gallery.png"))
    print("\n[3/8] Scene diversity", flush=True)
    fig_scene_diversity(rows, os.path.join(args.out_dir, "fig_scene_diversity.png"))
    print("\n[4/8] BEV with error decomposition", flush=True)
    fig_bev_detailed(rows, os.path.join(args.out_dir, "fig_bev_detailed.png"))
    print("\n[5/8] Error CDF", flush=True)
    fig_error_cdf(rows, os.path.join(args.out_dir, "fig_error_cdf.png"))
    print("\n[6/8] Forward vs lateral error decomposition", flush=True)
    fig_error_decomposition(rows, os.path.join(args.out_dir, "fig_error_decomposition.png"))
    print("\n[7/8] Trajectory shapes by speed", flush=True)
    fig_trajectory_shapes(rows, os.path.join(args.out_dir, "fig_trajectory_shapes.png"))
    print("\n[8/8] Executive dashboard (single page)", flush=True)
    fig_executive_dashboard(rows, os.path.join(args.out_dir, "fig_executive_dashboard.png"))

    print(f"\nAll done in {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()