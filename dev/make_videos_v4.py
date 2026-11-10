"""Improved continuous CAM_FRONT videos with prominent trajectory overlay.

Key changes vs v3:
- Larger CAM_FRONT area (more visible trajectory)
- Thicker trajectory lines on CAM_FRONT
- Use full 16:9 frame with no wasted whitespace
- Tighter BEV strip (smaller)
- BEV uses larger markers and labels for visibility
"""
import argparse, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
import numpy as np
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


class NuSceneHelper:
    def __init__(self, dataroot='/nfs/xujr/py/datasets/nuScenes', version='v1.0-trainval'):
        from nuscenes.nuscenes import NuScenes
        from pyquaternion import Quaternion
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        self.Quaternion = Quaternion
        self._cache = {}

    def get_cam_params(self, sample_token):
        if sample_token in self._cache:
            return self._cache[sample_token]
        sample = self.nusc.get('sample', sample_token)
        sd_cam = self.nusc.get('sample_data', sample['data']['CAM_FRONT'])
        cs = self.nusc.get('calibrated_sensor', sd_cam['calibrated_sensor_token'])
        K = np.array(cs['camera_intrinsic'])
        cs_rot = self.Quaternion(cs['rotation']).rotation_matrix
        cs_trans = np.array(cs['translation'])
        sensor_T = np.eye(4)
        sensor_T[:3, :3] = cs_rot.T
        sensor_T[:3, 3] = -cs_rot.T @ cs_trans
        self._cache[sample_token] = (K, sensor_T)
        return self._cache[sample_token]

    def project_ego_to_image(self, traj_ego, sample_token):
        K, sensor_T = self.get_cam_params(sample_token)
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
                'ts': None,
                'pred': pred, 'gt': gt,
                'ade': float(diff.mean()),
                'fde': float(diff[-1]),
                'curvature': float(np.std(np.diff(gt[:, 1]))),
                'signed_curve': float(gt[-1, 1] - gt[0, 1]),
                'signed_fwd_err': float(pred[-1, 0] - gt[-1, 0]),
                'scene': None,
            })
    enriched = json.load(open(enriched_path))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    for e in enriched:
        e['_scene'] = e['images'][0].split('/')[-1].split('__')[0]
        ts_match = re.search(r'(\d{10,})', e['images'][0].split('/')[-1])
        e['_ts'] = int(ts_match.group(1)) if ts_match else 0
    id_to_scene = {e['id']: e['_scene'] for e in enriched}
    id_to_ts = {e['id']: e['_ts'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
            r['scene'] = id_to_scene.get(r['id'])
            r['ts'] = id_to_ts.get(r['id'])
    return rows


def precompute_frame_data(samples, helper, img_size=(1280, 720)):
    """Pre-compute frames. nuScenes projection uses 1600x900 native camera resolution;
    scale to img_size used for display."""
    W, H = img_size  # img_size is (W, H)
    # nuScenes native CAM_FRONT is 1600x900
    NATIVE_W, NATIVE_H = 1600, 900
    sx = W / NATIVE_W
    sy = H / NATIVE_H
    frame_data = []
    for r in samples:
        try:
            img = Image.open(r['images'][0]).convert('RGB')
            ratio = W / img.size[0]
            new_size = (W, int(img.size[1] * ratio))
            img_resized = img.resize(new_size, Image.LANCZOS)
            arr = np.array(img_resized)
            gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
            pred_pix = helper.project_ego_to_image(r['pred'], r['id'])
            # Scale pixel coords from native 1600x900 to display 1280x720
            gt_pix_scaled = gt_pix.copy()
            pred_pix_scaled = pred_pix.copy()
            gt_pix_scaled[:, 0] *= sx  # u
            gt_pix_scaled[:, 1] *= sy  # v
            pred_pix_scaled[:, 0] *= sx
            pred_pix_scaled[:, 1] *= sy
            frame_data.append({
                'arr': arr, 'H': arr.shape[0], 'W': arr.shape[1],
                'gt_pix': gt_pix_scaled, 'pred_pix': pred_pix_scaled,
                'r': r,
            })
        except Exception:
            frame_data.append(None)
    return frame_data


def draw_frame_thick(ax, data, title):
    """Draw CAM_FRONT with prominent trajectory overlay.
    IMPORTANT: clears axes first to prevent trail accumulation across frames."""
    ax.clear()  # CRITICAL: clear previous frame's plots to avoid accumulation
    if data is None:
        ax.text(0.5, 0.5, "load error", ha='center', transform=ax.transAxes)
        ax.axis('off')
        return
    arr = data['arr']
    H, W = data['H'], data['W']
    r = data['r']
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect('equal')
    ax.imshow(arr, origin='upper')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    gt_pix = data['gt_pix']; pred_pix = data['pred_pix']
    def plot_pts(pts, color, marker, lbl):
        m = ~np.isnan(pts[:, 0])
        m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
        if m_in.sum() >= 1:
            ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                    ls='-', markersize=10, linewidth=3, label=lbl, alpha=0.95)
    plot_pts(gt_pix, '#00dd00', 'o', 'GT')
    plot_pts(pred_pix, '#ff2222', '^', 'Pred')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=4)


def make_continuous_video_v4(samples, helper, out_path, fps=2, fig_size=(18, 11),
                              show_bev=True, total_duration=None, history_fade=False):
    """Continuous CAM_FRONT video with prominent trajectory overlay."""
    import matplotlib.animation as animation
    if not samples:
        print(f"  [skip] no samples for {out_path}")
        return

    n = len(samples)
    frame_data = precompute_frame_data(samples, helper, img_size=(1280, 720))
    print(f"[load] {n} frames precomputed for {os.path.basename(out_path)}", flush=True)

    fig = plt.figure(figsize=fig_size)

    if show_bev:
        # 2-row layout: top CAM_FRONT (large), bottom BEV
        gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.15)
        ax_cam = fig.add_subplot(gs[0, 0])
        ax_bev = fig.add_subplot(gs[1, 0])
    else:
        ax_cam = fig.add_subplot(1, 1, 1)
        ax_bev = None

    # Compute world-frame positions for BEV trail
    world_ego = [(0.0, 0.0)]
    gt_world, pred_world = [], []
    for r in samples:
        gt_fwd = r['gt'][-1, 0] / 2.0
        last = world_ego[-1]
        world_ego.append((last[0] + gt_fwd, last[1]))
        gt_world.append(r['gt'] + np.array([last[0], last[1]]))
        pred_world.append(r['pred'] + np.array([last[0], last[1]]))

    # Setup BEV bounds
    all_pts_w = []
    for g, p in zip(gt_world, pred_world):
        all_pts_w.append(np.vstack([g, p]))
    all_pts_w = np.vstack(all_pts_w)
    xmin, xmax = all_pts_w[:, 0].min() - 2, all_pts_w[:, 0].max() + 2
    ymin, ymax = all_pts_w[:, 1].min() - 2, all_pts_w[:, 1].max() + 2
    half = max((xmax - xmin) / 2, (ymax - ymin) / 2)
    xmid, ymid = (xmin + xmax) / 2, (ymin + ymax) / 2
    xlim = (xmid - half, xmid + half); ylim = (ymin, ymax)

    def update(frame_idx):
        r = samples[frame_idx]
        title = f"frame {frame_idx+1}/{n}  |  id={r['id'][:8]}  |  ADE={r['ade']:.2f}m  |  FDE={r['fde']:.2f}m  |  spd={r['speed']:.1f}m/s"
        draw_frame_thick(ax_cam, frame_data[frame_idx], title)

        if show_bev and ax_bev is not None:
            ax_bev.clear()  # CRITICAL: clear previous frame's plots
            # Show trail
            for j in range(frame_idx + 1):
                if history_fade:
                    alpha_g = 0.2 + 0.7 * (j + 1) / (frame_idx + 1)
                else:
                    alpha_g = 0.7
                ax_bev.plot(gt_world[j][:, 0], gt_world[j][:, 1], 'g-',
                           alpha=alpha_g, linewidth=2)
                ax_bev.plot(pred_world[j][:, 0], pred_world[j][:, 1], 'r--',
                           alpha=alpha_g, linewidth=2)
            # Current highlighted (bigger)
            gt = samples[frame_idx]['gt']
            pred = samples[frame_idx]['pred']
            ax_bev.plot(gt[:, 0], gt[:, 1], 'g-o', markersize=10, linewidth=3, label='GT')
            ax_bev.plot(pred[:, 0], pred[:, 1], 'r--^', markersize=9, linewidth=3, label='Pred')
            ax_bev.scatter([0], [0], c='blue', s=200, marker='*', zorder=5, label='Ego')
            ax_bev.set_xlim(xlim); ax_bev.set_ylim(ylim)
            ax_bev.set_aspect('equal')
            ax_bev.grid(True, alpha=0.3)
            ax_bev.set_xlabel('forward (m)', fontsize=9)
            ax_bev.set_ylabel('lateral (m)', fontsize=9)
            ax_bev.set_title('BEV with history trail (lower = older)', fontsize=10)
            if frame_idx == 0:
                ax_bev.legend(fontsize=9, loc='upper left')
        return []

    duration_s = total_duration or (n / fps)
    actual_fps = n / duration_s
    anim = animation.FuncAnimation(fig, update, frames=n, interval=1000/actual_fps, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=actual_fps, metadata={'title': 'FSDrive'}, bitrate=3500)
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  wrote {os.path.basename(out_path)} ({n} frames @ {actual_fps:.1f}fps = {duration_s:.0f}s)", flush=True)


# ---- 12 video generators (all CAM_FRONT, prominent overlay) ----

def video_scene_progression(rows, helper, out_dir):
    """1. One scene, 30 consecutive samples."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    by_scene = defaultdict(list)
    for r in avail: by_scene[r['scene']].append(r)
    scene = max(by_scene.items(), key=lambda x: len(x[1]))[0]
    samples = sorted(by_scene[scene], key=lambda r: r['ts'])[:30]
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "01_scene_progression.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def video_scene_tour(rows, helper, out_dir):
    """2. 6 different scenes × 5 samples each."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    by_scene = defaultdict(list)
    for r in avail: by_scene[r['scene']].append(r)
    top_scenes = sorted(by_scene.items(), key=lambda x: -len(x[1]))[:6]
    samples = []
    for scene, scene_rows in top_scenes:
        scene_sorted = sorted(scene_rows, key=lambda r: r['ts'])[:5]
        samples.extend(scene_sorted)
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "02_scene_tour.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def video_speed_progression(rows, helper, out_dir):
    """3. Samples sorted by speed (slow → fast)."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: r['speed'])[:30]
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "03_speed_progression.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def video_curve_progression(rows, helper, out_dir):
    """4. Samples sorted by curvature (straight → turning)."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: r['curvature'])[:30]
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "04_curve_progression.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def video_error_progression(rows, helper, out_dir):
    """5. Samples sorted by ADE (best → worst)."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: r['ade'])[:30]
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "05_error_progression.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def video_best_ade_tour(rows, helper, out_dir):
    """6. Top 30 best ADE samples."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: r['ade'])[:30]
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "06_best_ade_tour.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def video_worst_ade_tour(rows, helper, out_dir):
    """7. Top 30 worst ADE samples."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: -r['ade'])[:30]
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "07_worst_ade_tour.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def video_failure_showcase(rows, helper, out_dir):
    """8. Different failure mode categories."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    over_shoot = sorted([r for r in avail if r['signed_fwd_err'] > 1], key=lambda r: r['ade'])[:6]
    under_shoot = sorted([r for r in avail if r['signed_fwd_err'] < -1], key=lambda r: -r['ade'])[:6]
    lat_mismatch = sorted([r for r in avail if abs(r['signed_curve']) > 1], key=lambda r: r['ade'])[:6]
    high_speed_bad = sorted([r for r in avail if r['speed'] > 5 and r['ade'] > 1.5], key=lambda r: r['ade'])[:6]
    low_speed_bad = sorted([r for r in avail if r['speed'] < 2 and r['ade'] > 1.5], key=lambda r: r['ade'])[:6]
    samples = over_shoot + under_shoot + lat_mismatch + high_speed_bad + low_speed_bad
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "08_failure_showcase.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def video_bev_trail_focus(rows, helper, out_dir):
    """9. CAM_FRONT (small) + BEV trail (large, focused)."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    by_scene = defaultdict(list)
    for r in avail: by_scene[r['scene']].append(r)
    scene = max(by_scene.items(), key=lambda x: len(x[1]))[0]
    samples = sorted(by_scene[scene], key=lambda r: r['ts'])[:30]
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2], hspace=0.15)
    ax_cam = fig.add_subplot(gs[0, 0])
    ax_bev = fig.add_subplot(gs[1, 0])
    n = len(samples)
    frame_data = precompute_frame_data(samples, helper, img_size=(1280, 720))
    world_ego = [(0.0, 0.0)]
    gt_world, pred_world = [], []
    for r in samples:
        gt_fwd = r['gt'][-1, 0] / 2.0
        last = world_ego[-1]
        world_ego.append((last[0] + gt_fwd, last[1]))
        gt_world.append(r['gt'] + np.array([last[0], last[1]]))
        pred_world.append(r['pred'] + np.array([last[0], last[1]]))
    all_pts_w = np.vstack([np.vstack([g, p]) for g, p in zip(gt_world, pred_world)])
    xmin, xmax = all_pts_w[:, 0].min() - 2, all_pts_w[:, 0].max() + 2
    ymin, ymax = all_pts_w[:, 1].min() - 2, all_pts_w[:, 1].max() + 2
    half = max((xmax - xmin) / 2, (ymax - ymin) / 2)
    xlim = ((xmin + xmax) / 2 - half, (xmin + xmax) / 2 + half); ylim = (ymin, ymax)

    def update(frame_idx):
        r = samples[frame_idx]
        title = f"frame {frame_idx+1}/{n}  |  id={r['id'][:8]}  |  ADE={r['ade']:.2f}m  |  spd={r['speed']:.1f}m/s"
        draw_frame_thick(ax_cam, frame_data[frame_idx], title)
        ax_bev.clear()  # CRITICAL: clear previous frame's plots
        for j in range(frame_idx + 1):
            alpha_g = 0.2 + 0.6 * (j + 1) / (frame_idx + 1)
            ax_bev.plot(gt_world[j][:, 0], gt_world[j][:, 1], 'g-', alpha=alpha_g, linewidth=2.5)
            ax_bev.plot(pred_world[j][:, 0], pred_world[j][:, 1], 'r--', alpha=alpha_g, linewidth=2.5)
        gt = r['gt']; pred = r['pred']
        ax_bev.plot(gt[:, 0], gt[:, 1], 'g-o', markersize=12, linewidth=3.5, label='GT')
        ax_bev.plot(pred[:, 0], pred[:, 1], 'r--^', markersize=11, linewidth=3.5, label='Pred')
        ax_bev.scatter([0], [0], c='blue', s=300, marker='*', zorder=5, label='Ego')
        ax_bev.set_xlim(xlim); ax_bev.set_ylim(ylim)
        ax_bev.set_aspect('equal'); ax_bev.grid(True, alpha=0.3)
        ax_bev.set_xlabel('forward (m)'); ax_bev.set_ylabel('lateral (m)')
        ax_bev.set_title('BEV trail (camera moves forward through scene)', fontsize=11)
        if frame_idx == 0: ax_bev.legend(fontsize=10)
        return []

    import matplotlib.animation as animation
    anim = animation.FuncAnimation(fig, update, frames=n, interval=1000/2, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=2, metadata={'title': 'FSDrive BEV Trail'}, bitrate=3500)
    anim.save(os.path.join(out_dir, "09_bev_trail_cam_front.mp4"), writer=writer)
    plt.close(fig)
    print(f"  wrote 09_bev_trail_cam_front.mp4 ({n} frames @ 2fps = 15s)", flush=True)


def video_multi_scene_tour(rows, helper, out_dir):
    """10. 10 different scenes × 3 samples each."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    by_scene = defaultdict(list)
    for r in avail: by_scene[r['scene']].append(r)
    top_scenes = sorted(by_scene.items(), key=lambda x: -len(x[1]))[:10]
    samples = []
    for scene, scene_rows in top_scenes:
        scene_sorted = sorted(scene_rows, key=lambda r: r['ts'])[:3]
        samples.extend(scene_sorted)
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "10_multi_scene_tour.mp4"),
                              fps=2, show_bev=False, total_duration=30)


def video_long_drive(rows, helper, out_dir):
    """11. 60-sample continuous drive (1 min @ 1fps)."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    by_scene = defaultdict(list)
    for r in avail: by_scene[r['scene']].append(r)
    scene = max(by_scene.items(), key=lambda x: len(x[1]))[0]
    samples = sorted(by_scene[scene], key=lambda r: r['ts'])[:60]
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "11_long_drive_60s.mp4"),
                              fps=1, show_bev=True, total_duration=60)


def video_highway_scene(rows, helper, out_dir):
    """12. Highway driving (>8 m/s), continuous."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    highway = sorted([r for r in avail if r['speed'] > 8], key=lambda r: r['ts'])[:40]
    samples = []
    if len(highway) >= 30:
        scenes = defaultdict(list)
        for r in highway: scenes[r['scene']].append(r)
        top_scene = max(scenes.items(), key=lambda x: len(x[1]))
        if len(top_scene[1]) >= 30:
            samples = sorted(top_scene[1], key=lambda r: r['ts'])[:30]
        else:
            samples = sorted(highway, key=lambda r: r['ts'])[:30]
    else:
        samples = highway
    make_continuous_video_v4(samples, helper, os.path.join(out_dir, "12_highway_drive.mp4"),
                              fps=2, show_bev=True, total_duration=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_enriched.json")
    ap.add_argument("--out_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_videos_continuous_v4")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[load] {len(rows)} rows", flush=True)

    print("[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    funcs = [
        ('01_scene_progression', video_scene_progression),
        ('02_scene_tour', video_scene_tour),
        ('03_speed_progression', video_speed_progression),
        ('04_curve_progression', video_curve_progression),
        ('05_error_progression', video_error_progression),
        ('06_best_ade_tour', video_best_ade_tour),
        ('07_worst_ade_tour', video_worst_ade_tour),
        ('08_failure_showcase', video_failure_showcase),
        ('09_bev_trail', video_bev_trail_focus),
        ('10_multi_scene_tour', video_multi_scene_tour),
        ('11_long_drive_60s', video_long_drive),
        ('12_highway_drive', video_highway_scene),
    ]
    for i, (name, fn) in enumerate(funcs, 1):
        print(f"\n[{i}/12] {name} ...", flush=True)
        plt.close('all')
        fn(rows, helper, args.out_dir)
    plt.close('all')


if __name__ == "__main__":
    main()