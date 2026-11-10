"""Comprehensive viz suite for v8 results — v2 with fixed aspect ratios."""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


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


class NuSceneCamCalib:
    """Calibrated ego->CAM_FRONT projection using real nuScenes intrinsics/extrinsics.

    Replaces the simplified pinhole (hard-coded v_alpha/u_alpha/horizon), which the
    upstream code used and which does not match the real camera geometry.
    Trajectory points are assumed on the ground plane (z_ego = 0).
    """

    DATAROOT = '/nfs/xujr/py/datasets/nuScenes'
    NATIVE_W, NATIVE_H = 1600, 900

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
        sensor_T[:3, :3] = cs_rot.T          # ego -> sensor rotation
        sensor_T[:3, 3] = -cs_rot.T @ cs_trans  # ego -> sensor translation
        # native resolution differs per camera (nuScenes: 1600x900 front, 1600x900 side)
        self._cache[key] = (K, sensor_T, sd_cam.get('width'), sd_cam.get('height'))
        return self._cache[key]

    def project_ego_to_image(self, traj_ego, sample_token, cam='CAM_FRONT'):
        """Project (forward, lateral) ego-frame points to native camera pixels.

        Returns array with NaN for points behind the camera.
        """
        K, sensor_T, _nat_w, _nat_h = self.get_cam_params(sample_token, cam)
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
    """Lazily build the shared NuScenes calibration helper."""
    global _CAM
    if _CAM is None:
        _CAM = NuSceneCamCalib()
    return _CAM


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
                'rel_yaw': d.get('rel_yaw'),
                'pred': pred,
                'gt': gt,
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


def viz_real_camera_overlay(rows, out_path, n=8):
    """Plot real CAM_FRONT image with GT/Pred trajectory for n best ADE samples."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    print(f"  samples with valid CAM_FRONT: {len(avail)}", flush=True)
    calib = get_cam_calib()
    print("  [load] nuScenes calibration ...", flush=True)
    sorted_rows = sorted(avail, key=lambda r: r['ade'])
    picks = sorted_rows[:n//2] + sorted_rows[-n//2:]  # best + worst
    picks = picks[:n]
    n_pick = len(picks)

    # 16:9 aspect, so width=6, height=3.375 per subplot
    cols = 4
    rows_n = (n_pick + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 6, rows_n * 3.6))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)

    from PIL import Image
    for k, r in enumerate(picks):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        img_path = r['images'][0]
        try:
            img = Image.open(img_path).convert('RGB')
            # Resize keeping aspect, target width 1280
            tgt_w = 1280
            ratio = tgt_w / img.size[0]
            new_size = (tgt_w, int(img.size[1] * ratio))
            img_resized = img.resize(new_size, Image.LANCZOS)
            arr = np.array(img_resized)
            ax.imshow(arr)
            h, w = arr.shape[:2]
            # Calibrated projection: K @ (cs_rot.T @ (p_ego - cs_trans)), then
            # scale from native nuScenes 1600x900 to the rendered resolution.
            gt_native = calib.project_ego_to_image(r['gt'], r['id'])
            pred_native = calib.project_ego_to_image(r['pred'], r['id'])
            sx = w / float(NuSceneCamCalib.NATIVE_W)
            sy = h / float(NuSceneCamCalib.NATIVE_H)
            gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
            pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
            # Only in-image points are plotted. Out-of-image points (e.g. the t=0.5s
            # waypoint can land far below the frame) would otherwise autoscale the
            # axes beyond the image extent, squashing the photo into part of the panel.
            def plot_pts(pts, color, marker, ls, lbl):
                ok = ~np.isnan(pts[:, 0]) & ~np.isnan(pts[:, 1])
                m = ok & (pts[:, 0] > 0) & (pts[:, 0] < w) & (pts[:, 1] > 0) & (pts[:, 1] < h)
                if m.sum() < 2: return
                ax.plot(pts[m, 0], pts[m, 1], color=color, marker=marker, ls=ls,
                        markersize=10, linewidth=3, label=lbl, alpha=0.95)
            plot_pts(gt_pix, '#00cc00', 'o', '-', 'GT')
            plot_pts(pred_pix, '#ee2222', '^', '--', 'Pred')
            ax.set_xlim(0, w); ax.set_ylim(h, 0)
            ax.set_title(f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  spd={r['speed']:.1f}", fontsize=11)
        except Exception as e:
            ax.text(0.5, 0.5, f"load fail: {e}", ha='center', transform=ax.transAxes, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        if k == 0:
            ax.legend(loc='upper left', fontsize=11, framealpha=0.9)
            ax.text(0.01, 0.99, "GT=green   Pred=red", transform=ax.transAxes,
                    fontsize=10, color='yellow', va='top', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
    for k in range(n_pick, rows_n * cols):
        axes[k // cols, k % cols].axis('off')
    plt.suptitle("Real CAM_FRONT trajectory overlay (sorted: best→worst ADE)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def viz_6camera_mosaic(rows, out_path, n=3):
    """For each pick, show all 6 cameras as a 2x3 mosaic."""
    avail = [r for r in rows if r.get('images') and all(os.path.exists(p) for p in r['images'])]
    print(f"  samples with all 6 cameras: {len(avail)}", flush=True)
    sorted_rows = sorted(avail, key=lambda r: r['ade'])
    picks = sorted_rows[:n]
    cams = ['FRONT', 'FRONT_LEFT', 'FRONT_RIGHT', 'BACK', 'BACK_LEFT', 'BACK_RIGHT']

    # Each row: 6 cameras at smaller size
    fig, axes = plt.subplots(n, 6, figsize=(20, n * 3.4))
    if n == 1: axes = axes.reshape(1, -1)
    from PIL import Image
    calib = get_cam_calib()
    cam_names = ['CAM_' + c for c in cams]
    for i, r in enumerate(picks):
        for j, img_path in enumerate(r['images'][:6]):
            ax = axes[i, j]
            try:
                img = Image.open(img_path).convert('RGB')
                tgt_w = 800
                ratio = tgt_w / img.size[0]
                new_size = (tgt_w, int(img.size[1] * ratio))
                img_resized = img.resize(new_size, Image.LANCZOS)
                arr = np.array(img_resized)
                ax.imshow(arr)
                h, w = arr.shape[:2]
                cam = cam_names[j]
                gt_native = calib.project_ego_to_image(r['gt'], r['id'], cam)
                pred_native = calib.project_ego_to_image(r['pred'], r['id'], cam)
                sx = w / float(img.size[0])
                sy = h / float(img.size[1])
                gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
                pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
                for pts, style, lbl in ((gt_pix, 'g-o', 'GT'), (pred_pix, 'r--^', 'Pred')):
                    ok = ~np.isnan(pts[:, 0]) & ~np.isnan(pts[:, 1])
                    ok &= (pts[:, 0] > 0) & (pts[:, 0] < w) & (pts[:, 1] > 0) & (pts[:, 1] < h)
                    if ok.sum() >= 2:
                        ax.plot(pts[ok, 0], pts[ok, 1], style,
                                markersize=6, linewidth=2, label=lbl)
                ax.set_title(f"{cam_names[j].replace('CAM_', 'CAM_')}", fontsize=9)
            except Exception as e:
                ax.text(0.5, 0.5, str(e), ha='center', transform=ax.transAxes, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0 and j == 0:
                ax.legend(loc='upper left', fontsize=8)
        # Left margin: row label
        axes[i, 0].text(-0.05, 0.5, f"id={r['id'][:6]}\nADE={r['ade']:.2f}m\nspd={r['speed']:.1f}",
                         transform=axes[i, 0].transAxes, ha='right', va='center',
                         fontsize=10, fontweight='bold',
                         bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9))
    plt.suptitle("6-camera surround view mosaic (best ADE samples)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def viz_birdseye(rows, out_path, n=16):
    """Bird's-eye view trajectory grid with fixed axis ranges."""
    sorted_rows = sorted(rows, key=lambda r: r['ade'])
    picks = sorted_rows[:n//2] + sorted_rows[-n//2:]
    cols = 4; rows_n = (len(picks) + cols - 1) // cols
    # Use taller figure for square subplots
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 4, rows_n * 4))
    axes = np.array(axes).reshape(rows_n, -1)
    # Determine global x, y range
    all_pts = np.vstack([np.vstack([r['gt'], r['pred']]) for r in picks])
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()
    # Add margin
    x_pad = max(2, (xmax - xmin) * 0.1)
    y_pad = max(2, (ymax - ymin) * 0.1)
    xmin -= x_pad; xmax += x_pad; ymin -= y_pad; ymax += y_pad
    # Make axes equal extent
    xmid = (xmin + xmax) / 2; ymid = (ymin + ymax) / 2
    half = max((xmax - xmin) / 2, (ymax - ymin) / 2)
    xmin, xmax = xmid - half, xmid + half
    ymin, ymax = ymid - half, ymid + half
    for k, r in enumerate(picks):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        gt = r['gt']; pred = r['pred']
        ax.plot(gt[:, 0], gt[:, 1], 'g-o', markersize=9, linewidth=2.5, label='GT')
        ax.plot(pred[:, 0], pred[:, 1], 'r--^', markersize=8, linewidth=2.5, label='Pred')
        ax.scatter([0], [0], c='blue', s=140, marker='*', zorder=5, label='Ego')
        # Mark waypoint numbers
        for i, (gx, gy) in enumerate(gt):
            ax.annotate(str(i+1), (gx, gy), color='darkgreen', fontsize=8, fontweight='bold')
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        title = f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}\nspd={r['speed']:.1f}"
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')
        if k == 0: ax.legend(fontsize=8, loc='upper left')
    for k in range(len(picks), rows_n * cols): axes[k // cols, k % cols].axis('off')
    plt.suptitle("Bird's-eye view (top: best ADE, bottom: worst ADE)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def viz_per_waypoint(rows, out_path):
    diffs = np.array([r['per_wp_ade'] for r in rows])
    times = [0.5 * (i + 1) for i in range(6)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(times, diffs.mean(axis=0), width=0.35, color='#3b82f6',
                yerr=diffs.std(axis=0) / np.sqrt(len(diffs)))
    axes[0].set_xlabel("time ahead (s)"); axes[0].set_ylabel("L2 (m)")
    axes[0].set_title("Mean per-waypoint L2 (±SE)")
    axes[0].grid(True, alpha=0.3, axis='y')
    cum_avg = np.array([diffs[:, :i+1].mean(axis=1) for i in range(1, 7)]).T
    axes[1].bar(times, cum_avg.mean(axis=0), width=0.35, color='#10b981',
                yerr=cum_avg.std(axis=0) / np.sqrt(len(cum_avg)))
    axes[1].set_xlabel("time ahead (s)"); axes[1].set_ylabel("L2 (m)")
    axes[1].set_title("Cumulative-average L2 (ST-P3 metric)")
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[2].boxplot([diffs[:, i] for i in range(6)], positions=times, widths=0.3,
                    patch_artist=True, showfliers=False)
    axes[2].set_xlabel("time ahead (s)"); axes[2].set_ylabel("L2 (m)")
    axes[2].set_title("Per-waypoint L2 distribution (no outliers)")
    axes[2].grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def viz_speed_analysis(rows, out_path):
    speeds = np.array([r['speed'] for r in rows])
    ades = np.array([r['ade'] for r in rows])
    fdes = np.array([r['fde'] for r in rows])
    gts = np.array([np.linalg.norm(r['gt'][-1]) for r in rows])
    preds = np.array([np.linalg.norm(r['pred'][-1]) for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(speeds, ades, alpha=0.4, c='#3b82f6', s=15)
    axes[0].set_xlabel("speed (m/s)"); axes[0].set_ylabel("ADE (m)")
    axes[0].set_title(f"Speed vs ADE (corr={np.corrcoef(speeds,ades)[0,1]:.2f})")
    axes[0].grid(True, alpha=0.3)
    axes[1].scatter(gts, preds, alpha=0.4, c='#10b981', s=15)
    lim = max(gts.max(), preds.max()) * 1.05
    axes[1].plot([0, lim], [0, lim], 'k--', alpha=0.5, label='y=x')
    axes[1].set_xlabel("GT displacement (m)"); axes[1].set_ylabel("Pred displacement (m)")
    axes[1].set_title(f"Pred vs GT displacement (corr={np.corrcoef(gts,preds)[0,1]:.2f})")
    axes[1].grid(True, alpha=0.3); axes[1].legend()
    buckets = [(0, 1), (1, 3), (3, 5), (5, 10), (10, 20)]
    bucket_ade = []; bucket_fde = []; bucket_label = []
    for lo, hi in buckets:
        mask = (speeds >= lo) & (speeds < hi)
        if mask.sum() > 0:
            bucket_ade.append(ades[mask].mean())
            bucket_fde.append(fdes[mask].mean())
            bucket_label.append(f"[{lo},{hi})\nn={mask.sum()}")
    x = np.arange(len(bucket_ade))
    axes[2].bar(x - 0.2, bucket_ade, width=0.4, color='#3b82f6', label='ADE')
    axes[2].bar(x + 0.2, bucket_fde, width=0.4, color='#ef4444', label='FDE')
    axes[2].set_xticks(x); axes[2].set_xticklabels(bucket_label, fontsize=9)
    axes[2].set_ylabel("L2 (m)")
    axes[2].set_title("ADE/FDE per speed bucket")
    axes[2].grid(True, alpha=0.3, axis='y')
    axes[2].legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def viz_paper_comparison(rows, out_path):
    diffs = np.array([r['per_wp_ade'] for r in rows])
    uni_1s = diffs[:, 1].mean()
    uni_2s = diffs[:, 3].mean()
    uni_3s = diffs[:, 5].mean()
    uni_avg = (uni_1s + uni_2s + uni_3s) / 3
    # ST-P3 = cumulative average over ALL previous time-steps, per official
    # FSDrive tools/evaluation/evaluation.py:  value[:(i+1)*2].mean()
    # i.e. 1s -> [:2], 2s -> [:4], 3s -> [:6].  Must start at index 0 (t=0.5s).
    stp_1s = diffs[:, :2].mean()
    stp_2s = diffs[:, :4].mean()
    stp_3s = diffs[:, :6].mean()
    stp_avg = (stp_1s + stp_2s + stp_3s) / 3
    labels = ['L2 @ 1s', 'L2 @ 2s', 'L2 @ 3s', 'Avg']
    ours_stp = [stp_1s, stp_2s, stp_3s, stp_avg]
    paper_stp = [0.28, 0.52, 0.80, 0.53]
    paper_stp_star = [0.14, 0.25, 0.46, 0.28]
    ours_uni = [uni_1s, uni_2s, uni_3s, uni_avg]
    paper_uni = [0.40, 0.89, 1.60, 0.96]
    paper_uni_star = [0.18, 0.39, 0.77, 0.45]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(labels)); w = 0.25
    axes[0].bar(x - w, ours_stp, width=w, color='#3b82f6', label='Ours (v8)')
    axes[0].bar(x, paper_stp, width=w, color='#10b981', label='FSDrive (no ego)')
    axes[0].bar(x + w, paper_stp_star, width=w, color='#f59e0b', label='FSDrive* (with ego)')
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("L2 (m) — ST-P3 metric (cumulative-avg)")
    axes[0].set_title("ST-P3 metric comparison to paper Table 1")
    axes[0].grid(True, alpha=0.3, axis='y'); axes[0].legend()
    for i, v in enumerate(ours_stp):
        axes[0].text(i - w, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    for i, v in enumerate(paper_stp):
        axes[0].text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    for i, v in enumerate(paper_stp_star):
        axes[0].text(i + w, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    axes[1].bar(x - w, ours_uni, width=w, color='#3b82f6', label='Ours (v8)')
    axes[1].bar(x, paper_uni, width=w, color='#10b981', label='FSDrive (no ego)')
    axes[1].bar(x + w, paper_uni_star, width=w, color='#f59e0b', label='FSDrive* (with ego)')
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("L2 (m) — UniAD metric (single-time)")
    axes[1].set_title("UniAD metric comparison to paper Table 1")
    axes[1].grid(True, alpha=0.3, axis='y'); axes[1].legend()
    for i, v in enumerate(ours_uni):
        axes[1].text(i - w, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    for i, v in enumerate(paper_uni):
        axes[1].text(i, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    for i, v in enumerate(paper_uni_star):
        axes[1].text(i + w, v + 0.02, f"{v:.2f}", ha='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def viz_failure_modes(rows, out_path, n=8):
    sorted_by_ade = sorted(rows, key=lambda r: -r['ade'])
    sorted_by_fde = sorted(rows, key=lambda r: -r['fde'])
    fig, axes = plt.subplots(2, n, figsize=(n * 3.2, 6.5))
    fig.suptitle("Failure mode analysis: top-8 highest ADE / highest FDE", fontsize=14, fontweight='bold')
    all_pts = np.vstack([np.vstack([r['gt'], r['pred']]) for r in sorted_by_ade[:n] + sorted_by_fde[:n]])
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()
    x_pad = max(2, (xmax - xmin) * 0.1); y_pad = max(2, (ymax - ymin) * 0.1)
    xmin -= x_pad; xmax += x_pad; ymin -= y_pad; ymax += y_pad
    xmid = (xmin + xmax) / 2; ymid = (ymin + ymax) / 2
    half = max((xmax - xmin) / 2, (ymax - ymin) / 2)
    xlim = (xmid - half, xmid + half); ylim = (ymin, ymax)
    for k in range(n):
        r = sorted_by_ade[k]
        ax = axes[0, k]
        ax.plot(r['gt'][:, 0], r['gt'][:, 1], 'g-o', markersize=8, lw=2, label='GT')
        ax.plot(r['pred'][:, 0], r['pred'][:, 1], 'r--^', markersize=7, lw=2, label='Pred')
        ax.scatter([0], [0], c='blue', s=100, marker='*', zorder=5)
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_title(f"ADE={r['ade']:.2f}m\nspd={r['speed']:.1f}", fontsize=9)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')
        if k == 0: ax.legend(fontsize=8, loc='upper left')
    for k in range(n):
        r = sorted_by_fde[k]
        ax = axes[1, k]
        ax.plot(r['gt'][:, 0], r['gt'][:, 1], 'g-o', markersize=8, lw=2, label='GT')
        ax.plot(r['pred'][:, 0], r['pred'][:, 1], 'r--^', markersize=7, lw=2, label='Pred')
        ax.scatter([0], [0], c='blue', s=100, marker='*', zorder=5)
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_title(f"FDE={r['fde']:.2f}m\nspd={r['speed']:.1f}", fontsize=9)
        ax.grid(True, alpha=0.3); ax.set_aspect('equal')
        if k == 0: ax.legend(fontsize=8, loc='upper left')
    plt.tight_layout()
    plt.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_enriched.json")
    ap.add_argument("--out_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_viz_v8_full")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[viz] loading {args.jsonl}", flush=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[viz] {len(rows)} rows loaded", flush=True)

    print("\n[1/7] Real CAM_FRONT overlay", flush=True)
    viz_real_camera_overlay(rows, os.path.join(args.out_dir, "01_real_cam_overlay.png"), n=8)
    print("\n[2/7] 6-camera surround mosaic", flush=True)
    viz_6camera_mosaic(rows, os.path.join(args.out_dir, "02_6camera_mosaic.png"), n=3)
    print("\n[3/7] Bird's-eye view grid", flush=True)
    viz_birdseye(rows, os.path.join(args.out_dir, "03_birdseye.png"), n=16)
    print("\n[4/7] Per-waypoint error analysis", flush=True)
    viz_per_waypoint(rows, os.path.join(args.out_dir, "04_per_waypoint.png"))
    print("\n[5/7] Speed analysis", flush=True)
    viz_speed_analysis(rows, os.path.join(args.out_dir, "05_speed_analysis.png"))
    print("\n[6/7] Paper comparison", flush=True)
    viz_paper_comparison(rows, os.path.join(args.out_dir, "06_paper_comparison.png"))
    print("\n[7/7] Failure modes", flush=True)
    viz_failure_modes(rows, os.path.join(args.out_dir, "07_failure_modes.png"), n=8)
    print(f"\nAll done in {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()