"""Generate 10+ Figure 3-style qualitative galleries per category.

Categories:
- best_ade: top samples by lowest ADE (10 versions, each 12 samples)
- worst_ade: worst ADE (10 versions)
- speed_stratified: 10 versions with different bucket breakdowns
- scene_diversity: 10 different scenes
- trajectory_progression: trajectory shape taxonomy (10 versions)
- failure_modes: failure mode categorization (10 versions)
"""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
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
                'pred': pred, 'gt': gt,
                'ade': float(diff.mean()),
                'fde': float(diff[-1]),
                'per_wp_ade': diff.tolist(),
            })
    enriched = json.load(open(enriched_path))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    for e in enriched:
        path = e['images'][0]
        e['_scene'] = path.split('/')[-1].split('__')[0]
    id_to_scene = {e['id']: e['_scene'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
            r['scene'] = id_to_scene.get(r['id'])
    return rows


def fig3_gallery(picks, out_path, title, ncols=4):
    """Generic paper Fig 3 style: rows × cols grid of CAM_FRONT overlay."""
    from PIL import Image
    avail = [r for r in picks if r.get('images') and os.path.exists(r['images'][0])]
    if not avail:
        print(f"  [skip] {out_path} — no images")
        return
    cols = ncols
    rows_n = (len(avail) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 6, rows_n * 3.6))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)
    fig.suptitle(title, fontsize=13, fontweight='bold')
    calib = get_cam_calib()
    for k, r in enumerate(avail):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        try:
            img = Image.open(r['images'][0]).convert('RGB')
            tgt_w = 1280
            ratio = tgt_w / img.size[0]
            new_size = (tgt_w, int(img.size[1] * ratio))
            img_resized = img.resize(new_size, Image.LANCZOS)
            arr = np.array(img_resized)
            ax.imshow(arr)
            h, w = arr.shape[:2]
            # Real nuScenes calibration, then scale native px -> rendered size.
            sx, sy = w / float(img.size[0]), h / float(img.size[1])
            cam = cam_from_path(r['images'][0])
            gt_native = calib.project_ego_to_image(r['gt'], r['id'], cam)
            pred_native = calib.project_ego_to_image(r['pred'], r['id'], cam)
            gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
            pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
            def plot_pts(pts, color, marker, ls, lbl):
                m = ~np.isnan(pts[:, 0]) & ~np.isnan(pts[:, 1])
                m &= (pts[:, 0] > 0) & (pts[:, 0] < w) & (pts[:, 1] > 0) & (pts[:, 1] < h)
                if m.sum() < 2: return
                ax.plot(pts[m, 0], pts[m, 1], color=color, marker=marker, ls=ls,
                        markersize=10, linewidth=2.5, label=lbl, alpha=0.95)
            plot_pts(gt_pix, '#00cc00', 'o', '-', 'GT')
            plot_pts(pred_pix, '#ee2222', '^', '--', 'Pred')
            ax.set_xlim(0, w); ax.set_ylim(h, 0)
            ax.set_title(f"id={r['id'][:8]} ADE={r['ade']:.2f}m FDE={r['fde']:.2f}m spd={r['speed']:.1f}",
                         fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            if k == 0:
                ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
                ax.text(0.01, 0.99, "GT=green Pred=red", transform=ax.transAxes,
                        fontsize=9, color='yellow', va='top', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        except Exception as e:
            ax.text(0.5, 0.5, str(e), ha='center')
    for k in range(len(avail), rows_n * cols):
        axes[k // cols, k % cols].axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_enriched.json")
    ap.add_argument("--out_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_viz_v8_more")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[viz] {len(rows)} rows", flush=True)
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    sorted_rows = sorted(avail, key=lambda r: r['ade'])
    by_scene = defaultdict(list)
    for r in avail:
        by_scene[r['scene']].append(r)

    print("\n--- Type 1: best ADE galleries (10 versions × 12 samples) ---", flush=True)
    # 10 different best-ADE selections, each containing a different mix
    # Use the top 100 best ADE and split into 10 groups of 12
    top100 = sorted_rows[:120]  # top 100 (in case some scenes not available)
    for k in range(10):
        start = k * 12; end = start + 12
        if end > len(top100): break
        picks = top100[start:end]
        fig3_gallery(picks, os.path.join(args.out_dir, f"best_ade_{k+1:02d}.png"),
                     f"Best ADE gallery #{k+1}: top-{start+1} to top-{end} (lowest ADE)", ncols=4)

    print("\n--- Type 2: worst ADE galleries (10 versions × 12 samples) ---", flush=True)
    worst100 = sorted_rows[-120:][::-1]  # worst first
    for k in range(10):
        start = k * 12; end = start + 12
        if end > len(worst100): break
        picks = worst100[start:end]
        fig3_gallery(picks, os.path.join(args.out_dir, f"worst_ade_{k+1:02d}.png"),
                     f"Worst ADE gallery #{k+1}: rank-{start+1} to rank-{end} worst", ncols=4)

    print("\n--- Type 3: speed-stratified galleries (10 versions) ---", flush=True)
    # 10 versions with different speed buckets
    buckets_list = [
        [(0, 2), (2, 5), (5, 10), (10, 50)],
        [(0, 1), (1, 3), (3, 8), (8, 50)],
        [(0, 0.5), (0.5, 1.5), (1.5, 5), (5, 50)],
        [(0, 3), (3, 7), (7, 12), (12, 50)],
        [(0, 4), (4, 8), (8, 50)],
        [(0, 1), (1, 2), (2, 5), (5, 10), (10, 50)],
        [(0, 5), (5, 50)],
        [(0, 2), (2, 10), (10, 50)],
        [(0, 1.5), (1.5, 50)],
        [(0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 50)],
    ]
    for k, buckets in enumerate(buckets_list):
        picks = []
        for lo, hi in buckets:
            b = [r for r in sorted_rows if lo <= r['speed'] < hi]
            # take best ADE from each bucket
            picks.extend(b[:3])
        fig3_gallery(picks, os.path.join(args.out_dir, f"speed_gallery_{k+1:02d}.png"),
                     f"Speed-stratified gallery #{k+1}: {len(buckets)} buckets × 3 best", ncols=4)

    print("\n--- Type 4: scene-diversity galleries (10 versions) ---", flush=True)
    scene_sorted = sorted(by_scene.items(), key=lambda x: -len(x[1]))
    # 10 different scenes (top 10 by count)
    for k in range(min(10, len(scene_sorted))):
        scene_name, scene_rows = scene_sorted[k]
        scene_rows_sorted = sorted(scene_rows, key=lambda r: r['ade'])
        # pick best, median, worst for that scene
        n = len(scene_rows_sorted)
        picks = [scene_rows_sorted[0],
                 scene_rows_sorted[n//4],
                 scene_rows_sorted[n//2],
                 scene_rows_sorted[3*n//4],
                 scene_rows_sorted[-1]]
        fig3_gallery(picks, os.path.join(args.out_dir, f"scene_{k+1:02d}.png"),
                     f"Scene gallery #{k+1}: {scene_name} (n={n})", ncols=5)

    print("\n--- Type 5: failure-mode galleries (10 versions) ---", flush=True)
    # Categorize failures by type:
    # - Over-shoot: pred_fwd > gt_fwd + 1m
    # - Under-shoot: pred_fwd < gt_fwd - 1m
    # - Lateral mismatch: |pred_lat - gt_lat| > 1m
    # - Trajectory shape mismatch: cumulative heading different
    categories = {
        'over_shoot_fwd': [],
        'under_shoot_fwd': [],
        'lateral_mismatch': [],
        'low_speed_stopped': [],
        'high_speed_driving': [],
        'shape_curve': [],  # GT has curve but pred is straight
        'pred_bigger_than_gt': [],  # |pred| > |gt|*1.5
        'pred_smaller_than_gt': [],  # |pred| < |gt|*0.5
        'zero_speed_moving_gt': [],  # speed=0 but GT moves
        'mid_speed_high_error': [],  # mid speed, ADE > 2m
    }
    for r in avail:
        gt_fwd = r['gt'][-1, 0]
        pred_fwd = r['pred'][-1, 0]
        gt_lat = r['gt'][-1, 1]
        pred_lat = r['pred'][-1, 1]
        gt_disp = np.linalg.norm(r['gt'][-1])
        pred_disp = np.linalg.norm(r['pred'][-1])
        if pred_fwd - gt_fwd > 1: categories['over_shoot_fwd'].append(r)
        if gt_fwd - pred_fwd > 1: categories['under_shoot_fwd'].append(r)
        if abs(pred_lat - gt_lat) > 1: categories['lateral_mismatch'].append(r)
        if r['speed'] < 0.1 and gt_disp > 0.5: categories['zero_speed_moving_gt'].append(r)
        if r['speed'] > 7: categories['high_speed_driving'].append(r)
        if 3 <= r['speed'] <= 7 and r['ade'] > 1.5: categories['mid_speed_high_error'].append(r)
        if pred_disp > gt_disp * 1.5 and gt_disp > 1: categories['pred_bigger_than_gt'].append(r)
        if pred_disp < gt_disp * 0.5 and gt_disp > 1: categories['pred_smaller_than_gt'].append(r)
        # Curve check (waypoint heading diff)
        if len(r['gt']) >= 4:
            gt_heading = np.arctan2(r['gt'][-1, 1] - r['gt'][0, 1], r['gt'][-1, 0] - r['gt'][0, 0])
            pred_heading = np.arctan2(r['pred'][-1, 1] - r['pred'][0, 1], r['pred'][-1, 0] - r['pred'][0, 0])
            if abs(gt_heading - pred_heading) > np.deg2rad(15):
                categories['shape_curve'].append(r)
    for k, (cat_name, cat_rows) in enumerate(categories.items()):
        if not cat_rows:
            print(f"  [skip] {cat_name} — no samples")
            continue
        cat_rows.sort(key=lambda r: r['ade'])
        picks = cat_rows[:12]
        fig3_gallery(picks, os.path.join(args.out_dir, f"failure_{k+1:02d}_{cat_name}.png"),
                     f"Failure mode gallery #{k+1}: {cat_name} (n={len(cat_rows)})", ncols=4)

    print("\nDone", flush=True)


if __name__ == "__main__":
    main()