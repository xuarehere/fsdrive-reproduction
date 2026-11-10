"""Generate continuous video from inference results.

Strategy: pick a scene with many consecutive samples (same scene).
For each consecutive sample (sorted by sample_id/timestamp), draw:
  - BEV view: GT path (green), Pred path (red), ego position
  - History trail: faded earlier trajectories showing motion over time
Then combine into video using matplotlib.animation + imageio.

Two outputs:
1. video_bevevo.mp4 — animated BEV trajectory evolution
2. video_6camera.mp4 — 6-camera surround view animation
"""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

    DATAROOT = '<NUSCENES_ROOT>'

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
            })
    enriched = json.load(open(enriched_path))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    for e in enriched:
        path = e['images'][0]
        e['_scene'] = path.split('/')[-1].split('__')[0]
        # Extract timestamp from filename for sorting
        ts_match = re.search(r'(\d{10,})', path.split('/')[-1])
        e['_ts'] = int(ts_match.group(1)) if ts_match else 0
    id_to_scene = {e['id']: e['_scene'] for e in enriched}
    id_to_ts = {e['id']: e['_ts'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
            r['scene'] = id_to_scene.get(r['id'])
            r['ts'] = id_to_ts.get(r['id'])
    return rows


def find_consecutive_run(rows, scene_name, n_samples=30):
    """Find N consecutive samples (by timestamp) in the same scene."""
    scene_rows = sorted([r for r in rows if r.get('scene') == scene_name and r.get('images')],
                        key=lambda r: r['ts'])
    # Pick best run (most ADE-sorted start, but we want consecutive)
    return scene_rows[:n_samples]


def make_bev_video(rows, scene_name, out_path, fps=2):
    """Create video showing trajectory evolution over consecutive samples."""
    samples = find_consecutive_run(rows, scene_name, n_samples=30)
    if len(samples) < 5:
        print(f"  [warn] not enough samples for scene {scene_name}: {len(samples)}")
        return

    # Compute world-frame ego position history (cumulative trajectory endpoints)
    # Use simple cumsum of forward displacement
    world_ego = [(0, 0)]
    gt_world = []
    pred_world = []
    for r in samples:
        # The GT trajectory is in current-frame ego coords
        # We assume ego moves by avg of GT forward displacement since last frame
        gt_fwd = r['gt'][-1, 0] / 2.0  # average speed over 3s
        last = world_ego[-1]
        new_pos = (last[0] + gt_fwd, last[1])
        world_ego.append(new_pos)
        # GT path in world frame: shifted by cumulative offset
        gt_world.append(r['gt'] + np.array([last[0], last[1]]))
        pred_world.append(r['pred'] + np.array([last[0], last[1]]))

    # Setup figure
    import matplotlib.animation as animation
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(-20, 250)
    ax.set_ylim(-30, 30)
    ax.set_xlabel('forward (m)', fontsize=11)
    ax.set_ylabel('lateral (m)', fontsize=11)
    ax.set_title(f"Trajectory evolution (scene: {scene_name}, 30 consecutive samples)",
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3); ax.set_aspect('equal')

    # Plot trajectories — track all artists for incremental redraw
    gt_lines = []; pred_lines = []; ego_dots = []
    n = len(samples)
    sample_id = [r['id'] for r in samples]
    sample_speed = [r['speed'] for r in samples]
    sample_ade = [r['ade'] for r in samples]

    def update(frame_idx):
        # Remove previously-added artists (using references)
        for ln in gt_lines: ln.remove()
        for ln in pred_lines: ln.remove()
        for dot in ego_dots: dot.remove()
        gt_lines.clear(); pred_lines.clear(); ego_dots.clear()

        for j in range(frame_idx + 1):
            alpha_g = 0.3 + 0.7 * (j + 1) / (frame_idx + 1)
            gt, = ax.plot(gt_world[j][:, 0], gt_world[j][:, 1], 'g-', alpha=alpha_g, linewidth=2)
            pred, = ax.plot(pred_world[j][:, 0], pred_world[j][:, 1], 'r--', alpha=alpha_g, linewidth=2)
            gt_lines.append(gt); pred_lines.append(pred)
        ego_pos = world_ego[frame_idx]
        ego = ax.scatter([ego_pos[0]], [ego_pos[1]], c='blue', s=200, marker='*', zorder=5)
        ego_dots.append(ego)
        ax.set_title(f"Trajectory evolution #{frame_idx+1}/{n}  sample={sample_id[frame_idx][:8]}  "
                     f"speed={sample_speed[frame_idx]:.1f}  ADE={sample_ade[frame_idx]:.2f}m",
                     fontsize=11, fontweight='bold')
        return gt_lines + pred_lines + ego_dots

    anim = animation.FuncAnimation(fig, update, frames=n, interval=500, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata={'title': 'FSDrive Trajectory Evolution'}, bitrate=2000)
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  wrote {out_path} ({n} frames, {n/fps:.0f}s @ {fps}fps)", flush=True)


def make_6camera_video(rows, scene_name, out_path, fps=1):
    """Create video showing 6-camera view over consecutive samples."""
    samples = find_consecutive_run(rows, scene_name, n_samples=20)
    if len(samples) < 3:
        print(f"  [warn] not enough samples for {scene_name}: {len(samples)}")
        return
    cams = ['FRONT', 'FRONT_LEFT', 'FRONT_RIGHT', 'BACK', 'BACK_LEFT', 'BACK_RIGHT']

    import matplotlib.animation as animation
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    fig.suptitle(f"6-camera surround view evolution (scene: {scene_name})",
                 fontsize=14, fontweight='bold')
    axes_flat = axes.flatten()

    # Pre-load images for each frame
    n = len(samples)
    calib = get_cam_calib()
    images_per_frame = []  # [frame][cam_idx] -> (array, native_w, native_h, cam_name)
    for r in samples:
        imgs = []
        for img_path in r['images'][:6]:
            img = Image.open(img_path).convert('RGB')
            nat_w, nat_h = img.size
            tgt_w = 800
            ratio = tgt_w / img.size[1]
            img_resized = img.resize((int(img.size[0] * ratio), tgt_w), Image.LANCZOS)
            imgs.append((np.array(img_resized), nat_w, nat_h,
                         cam_from_path(img_path, 'CAM_' + cams[len(imgs)])))
        images_per_frame.append(imgs)

    def update(frame_idx):
        for ax in axes_flat: ax.clear()
        imgs = images_per_frame[frame_idx]
        r = samples[frame_idx]
        for j in range(min(6, len(imgs))):
            ax = axes_flat[j]
            arr, nat_w, nat_h, cam_name = imgs[j]
            ax.imshow(arr)
            h, w = arr.shape[:2]
            # Real per-camera nuScenes calibration, scaled native px -> rendered px.
            sx, sy = w / float(nat_w), h / float(nat_h)
            gt_native = calib.project_ego_to_image(r['gt'], r['id'], cam_name)
            pred_native = calib.project_ego_to_image(r['pred'], r['id'], cam_name)
            gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
            pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
            for pix, style in ((gt_pix, 'g-o'), (pred_pix, 'r--^')):
                m = ~np.isnan(pix[:, 0]) & ~np.isnan(pix[:, 1])
                m &= (pix[:, 0] > 0) & (pix[:, 0] < w) & (pix[:, 1] > 0) & (pix[:, 1] < h)
                if m.sum() >= 2:
                    ax.plot(pix[m, 0], pix[m, 1], style, markersize=8, linewidth=2.5)
            ax.set_title(f"{cam_name.replace('CAM_', 'CAM_')} (frame {frame_idx+1}/{n})", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"6-camera surround view — frame {frame_idx+1}/{n}  "
                     f"id={samples[frame_idx]['id'][:8]}  ADE={samples[frame_idx]['ade']:.2f}m",
                     fontsize=14, fontweight='bold')
        return []

    anim = animation.FuncAnimation(fig, update, frames=n, interval=1000, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata={'title': 'FSDrive 6-Camera Evolution'}, bitrate=3000)
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  wrote {out_path} ({n} frames, {n/fps:.0f}s @ {fps}fps)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="<REPO>/results_a100_v8.jsonl")
    _root = os.environ.get("FSDRIVE_ROOT", "<REPO>")
    ap.add_argument("--enriched", default=os.environ.get(
        "FSDRIVE_VAL_ENRICHED", f"{_root}/data/val_cot_motion_enriched.json"))
    ap.add_argument("--out_dir", default="<REPO>/results_videos")
    ap.add_argument("--scene", default="n015-2018-07-18-11-41-49+0800")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[load] {len(rows)} rows", flush=True)

    # Count samples per scene
    from collections import Counter
    cnt = Counter(r['scene'] for r in rows if r.get('images'))
    print(f"[load] {args.scene} has {cnt[args.scene]} samples", flush=True)
    if cnt[args.scene] < 5:
        # pick biggest scene
        args.scene = cnt.most_common(1)[0][0]
        print(f"[load] fallback to {args.scene} ({cnt[args.scene]} samples)", flush=True)

    print("\n--- BEV trajectory evolution video ---", flush=True)
    make_bev_video(rows, args.scene, os.path.join(args.out_dir, "video_bev_evolution.mp4"), fps=2)

    print("\n--- 6-camera surround video ---", flush=True)
    make_6camera_video(rows, args.scene, os.path.join(args.out_dir, "video_6camera_evolution.mp4"), fps=1)

    print("Done", flush=True)


if __name__ == "__main__":
    main()