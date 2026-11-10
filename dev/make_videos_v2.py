"""Generate 5+ continuous videos of different types.

Each video shows a different visualization style with smooth frame transitions.
"""
import argparse, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


class NuSceneHelper:
    def __init__(self, dataroot='/nfs/xujr/py/datasets/nuScenes', version='v1.0-trainval'):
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
        sensor_T[:3, :3] = cs_rot.T
        sensor_T[:3, 3] = -cs_rot.T @ cs_trans
        self._cache[key] = (K, sensor_T)
        return self._cache[key]

    def project_ego_to_image(self, traj_ego, sample_token, cam='CAM_FRONT'):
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


def video_scene_progression(rows, out_path, fps=2):
    """Video 1: Show one scene's consecutive samples as the vehicle progresses.
    Each frame is a CAM_FRONT image with the predicted GT+Pred trajectory overlaid.
    The progression shows the vehicle moving through the scene.
    """
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    by_scene = defaultdict(list)
    for r in avail:
        by_scene[r['scene']].append(r)
    # Pick scene with most samples
    scene = max(by_scene.items(), key=lambda x: len(x[1]))[0]
    samples = sorted(by_scene[scene], key=lambda r: r['ts'])[:30]
    if len(samples) < 5:
        print(f"  [warn] not enough samples for scene {scene}: {len(samples)}")
        return

    print(f"[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    import matplotlib.animation as animation
    cams = ['FRONT', 'FRONT_LEFT', 'FRONT_RIGHT', 'BACK', 'BACK_LEFT', 'BACK_RIGHT']

    # Use 2×3 grid: top row 6 cameras, bottom row cumulative BEV with trail
    fig = plt.figure(figsize=(20, 12))
    gs_fig = fig.add_gridspec(2, 3)
    axes_cam = [fig.add_subplot(gs_fig[0, i]) for i in range(3)]
    axes_cam += [fig.add_subplot(gs_fig[1, i]) for i in range(3)]
    ax_bev = fig.add_subplot(gs_fig[1, 0])  # Placeholder, will be replaced

    # Pre-load all 6 camera images for each frame
    n = len(samples)
    images_per_frame = []
    for r in samples:
        imgs = []
        for img_path in r['images'][:6]:
            img = Image.open(img_path).convert('RGB')
            nat_w, nat_h = img.size
            tgt_w = 800
            ratio = tgt_w / img.size[1]
            img_resized = img.resize((int(img.size[0] * ratio), tgt_w), Image.LANCZOS)
            # keep native size + camera name so we can scale the calibrated
            # projection into the resized frame and pick the right extrinsics
            imgs.append((np.array(img_resized), nat_w, nat_h,
                         cam_from_path(img_path, 'CAM_' + cams[len(imgs)])))
        images_per_frame.append(imgs)

    # Pre-compute all GT trajectories in world frame (cumulative)
    world_ego = [(0.0, 0.0)]
    gt_world = []
    for r in samples:
        gt_fwd = r['gt'][-1, 0] / 2.0
        last = world_ego[-1]
        new_pos = (last[0] + gt_fwd, last[1])
        world_ego.append(new_pos)
        gt_world.append(r['gt'] + np.array([last[0], last[1]]))


    # Replace first bottom axes with BEV (need to redraw)
    # Actually use a simpler layout: just 2 rows × 3 cols (cams only), no BEV
    fig.clear()
    gs_fig = fig.add_gridspec(2, 3)
    axes_cam = []
    for row in range(2):
        for col in range(3):
            axes_cam.append(fig.add_subplot(gs_fig[row, col]))

    def update2(frame_idx):
        r = samples[frame_idx]
        for j in range(6):
            ax = axes_cam[j]
            ax.clear()
            arr, nat_w, nat_h, cam_name = images_per_frame[frame_idx][j]
            ax.imshow(arr)
            h, w = arr.shape[:2]
            # Per-camera calibrated projection, scaled native px -> resized px.
            sx, sy = w / float(nat_w), h / float(nat_h)
            gt_native = helper.project_ego_to_image(r['gt'], r['id'], cam_name)
            pred_native = helper.project_ego_to_image(r['pred'], r['id'], cam_name)
            gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
            pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
            def plot_pts(pts, color, marker):
                m = ~np.isnan(pts[:, 0]) & ~np.isnan(pts[:, 1])
                m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < w) & (pts[:, 1] > 0) & (pts[:, 1] < h)
                if m_in.sum() >= 1:
                    ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                            ls='-', markersize=6, linewidth=2, alpha=0.9)
            plot_pts(gt_pix, '#00cc00', 'o')
            plot_pts(pred_pix, '#ee2222', '^')
            ax.set_title(f"{cam_name.replace('CAM_', 'CAM_')}  frame {frame_idx+1}/{n}", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"Scene {scene}: frame {frame_idx+1}/{n}  id={samples[frame_idx]['id'][:8]}  "
                     f"spd={samples[frame_idx]['speed']:.1f}  ADE={samples[frame_idx]['ade']:.2f}m",
                     fontsize=14, fontweight='bold')
        return []

    anim = animation.FuncAnimation(fig, update2, frames=n, interval=1000, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata={'title': 'FSDrive Scene Progression'}, bitrate=3000)
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  wrote {out_path} ({n} frames @ {fps}fps = {n/fps:.0f}s)", flush=True)


def video_speed_progression(rows, out_path, fps=2):
    """Video 2: Samples sorted by speed, showing speed evolution from 0 → high.
    Each frame shows one sample's CAM_FRONT with trajectory.
    """
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: r['speed'])[:25]

    print(f"[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    import matplotlib.animation as animation
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    def update(frame_idx):
        for j in range(3):
            axes[j].clear()
        r = samples[frame_idx]
        try:
            # Use only CAM_FRONT for first panel
            img = Image.open(r['images'][0]).convert('RGB')
            tgt_w = 1200
            ratio = tgt_w / img.size[0]
            img_resized = img.resize((tgt_w, int(img.size[1] * ratio)), Image.LANCZOS)
            arr = np.array(img_resized)
            H, W = arr.shape[:2]
            axes[0].set_xlim(0, W); axes[0].set_ylim(H, 0); axes[0].set_aspect('equal')
            axes[0].imshow(arr, origin='upper')
            axes[0].set_xticks([]); axes[0].set_yticks([])
            gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
            pred_pix = helper.project_ego_to_image(r['pred'], r['id'])
            def plot_pts(ax, pts, color, marker):
                m = ~np.isnan(pts[:, 0])
                m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
                if m_in.sum() >= 1:
                    ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                            ls='-', markersize=7, linewidth=2.5, alpha=0.9)
            plot_pts(axes[0], gt_pix, '#00cc00', 'o')
            plot_pts(axes[0], pred_pix, '#ee2222', '^')

            # BEV in middle panel
            gt = r['gt']; pred = r['pred']
            axes[1].plot(gt[:, 0], gt[:, 1], 'g-o', markersize=10, linewidth=2.5, label='GT')
            axes[1].plot(pred[:, 0], pred[:, 1], 'r--^', markersize=9, linewidth=2.5, label='Pred')
            axes[1].scatter([0], [0], c='blue', s=200, marker='*', zorder=5, label='Ego')
            axes[1].set_xlim(-2, 30); axes[1].set_ylim(-3, 3)
            axes[1].set_xlabel('forward (m)'); axes[1].set_ylabel('lateral (m)')
            axes[1].grid(True, alpha=0.3); axes[1].set_aspect('equal')
            axes[1].legend(fontsize=9, loc='upper left')

            # Speed histogram in right panel
            speeds = [s['speed'] for s in samples[:frame_idx+1]]
            axes[2].hist(speeds, bins=15, color='#3b82f6', edgecolor='k', alpha=0.7)
            axes[2].axvline(r['speed'], color='red', linestyle='--', linewidth=2)
            axes[2].set_xlabel('speed (m/s)'); axes[2].set_ylabel('count')
            axes[2].set_xlim(0, 13)
            axes[2].grid(True, alpha=0.3, axis='y')

            fig.suptitle(f"Speed progression: frame {frame_idx+1}/{len(samples)}  "
                         f"id={r['id'][:8]}  spd={r['speed']:.2f} m/s  ADE={r['ade']:.2f}m",
                         fontsize=14, fontweight='bold')
        except Exception as e:
            pass
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(samples), interval=500, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata={'title': 'FSDrive Speed Progression'}, bitrate=2500)
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  wrote {out_path} ({len(samples)} frames @ {fps}fps = {len(samples)/fps:.0f}s)", flush=True)


def video_error_progression(rows, out_path, fps=2):
    """Video 3: Samples sorted by ADE (ascending), showing error evolution from best to worst.
    """
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: r['ade'])[:25]

    print(f"[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    import matplotlib.animation as animation
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    def update(frame_idx):
        for ax in axes.flatten(): ax.clear()
        r = samples[frame_idx]
        try:
            img = Image.open(r['images'][0]).convert('RGB')
            tgt_w = 1200
            ratio = tgt_w / img.size[0]
            img_resized = img.resize((tgt_w, int(img.size[1] * ratio)), Image.LANCZOS)
            arr = np.array(img_resized)
            H, W = arr.shape[:2]
            axes[0, 0].set_xlim(0, W); axes[0, 0].set_ylim(H, 0); axes[0, 0].set_aspect('equal')
            axes[0, 0].imshow(arr, origin='upper')
            axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])
            gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
            pred_pix = helper.project_ego_to_image(r['pred'], r['id'])
            def plot_pts(ax, pts, color, marker):
                m = ~np.isnan(pts[:, 0])
                m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
                if m_in.sum() >= 1:
                    ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                            ls='-', markersize=7, linewidth=2.5, alpha=0.9)
            plot_pts(axes[0, 0], gt_pix, '#00cc00', 'o')
            plot_pts(axes[0, 0], pred_pix, '#ee2222', '^')

            # BEV
            gt = r['gt']; pred = r['pred']
            axes[0, 1].plot(gt[:, 0], gt[:, 1], 'g-o', markersize=10, linewidth=2.5, label='GT')
            axes[0, 1].plot(pred[:, 0], pred[:, 1], 'r--^', markersize=9, linewidth=2.5, label='Pred')
            axes[0, 1].scatter([0], [0], c='blue', s=200, marker='*', zorder=5, label='Ego')
            axes[0, 1].set_xlim(-2, 30); axes[0, 1].set_ylim(-3, 3)
            axes[0, 1].set_xlabel('forward (m)'); axes[0, 1].set_ylabel('lateral (m)')
            axes[0, 1].grid(True, alpha=0.3); axes[0, 1].set_aspect('equal')
            axes[0, 1].legend(fontsize=9, loc='upper left')

            # ADE evolution (running plot)
            ades_so_far = [s['ade'] for s in samples[:frame_idx+1]]
            fdes_so_far = [s['fde'] for s in samples[:frame_idx+1]]
            axes[1, 0].plot(range(1, frame_idx+2), ades_so_far, 'b-o', markersize=4, label='ADE')
            axes[1, 0].plot(range(1, frame_idx+2), fdes_so_far, 'r-s', markersize=4, label='FDE')
            axes[1, 0].axvline(frame_idx+1, color='gray', alpha=0.3)
            axes[1, 0].set_xlabel('sample rank (sorted by ADE)'); axes[1, 0].set_ylabel('error (m)')
            axes[1, 0].set_title('ADE/FDE evolution')
            axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend(fontsize=8)

            # Per-waypoint error bars
            diffs = np.linalg.norm(r['pred'] - r['gt'], axis=1)
            axes[1, 1].bar(range(1, 7), diffs, color='#ef4444', edgecolor='k')
            axes[1, 1].set_xlabel('waypoint'); axes[1, 1].set_ylabel('L2 error (m)')
            axes[1, 1].set_title(f'Per-waypoint error (frame {frame_idx+1})')
            axes[1, 1].grid(True, alpha=0.3, axis='y')

            fig.suptitle(f"Error progression: frame {frame_idx+1}/{len(samples)}  "
                         f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m  spd={r['speed']:.1f}",
                         fontsize=14, fontweight='bold')
        except Exception as e:
            pass
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(samples), interval=500, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata={'title': 'FSDrive Error Progression'}, bitrate=2500)
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  wrote {out_path} ({len(samples)} frames @ {fps}fps = {len(samples)/fps:.0f}s)", flush=True)


def video_failure_progression(rows, out_path, fps=1):
    """Video 4: Failure mode gallery — show high-ADE samples with annotations."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: -r['ade'])[:16]

    print(f"[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    import matplotlib.animation as animation
    cols = 4
    rows_n = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 7, rows_n * 4.5))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)

    def update(frame_idx):
        for ax in axes.flatten(): ax.clear()
        # Show 4 samples per frame: frame_idx % 4 selects which quadrant
        start = (frame_idx % 4) * 4
        for k in range(4):
            i = start + k
            if i >= len(samples): continue
            r = samples[i]
            rk = k // cols; ck = k % cols
            ax = axes[rk, ck]
            try:
                img = Image.open(r['images'][0]).convert('RGB')
                tgt_w = 1200
                ratio = tgt_w / img.size[0]
                img_resized = img.resize((tgt_w, int(img.size[1] * ratio)), Image.LANCZOS)
                arr = np.array(img_resized)
                H, W = arr.shape[:2]
                ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect('equal')
                ax.imshow(arr, origin='upper')
                ax.set_xticks([]); ax.set_yticks([])
                gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
                pred_pix = helper.project_ego_to_image(r['pred'], r['id'])
                def plot_pts(pts, color, marker):
                    m = ~np.isnan(pts[:, 0])
                    m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
                    if m_in.sum() >= 1:
                        ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                                ls='-', markersize=6, linewidth=2, alpha=0.9)
                plot_pts(gt_pix, '#00cc00', 'o')
                plot_pts(pred_pix, '#ee2222', '^')
                ax.set_title(f"id={r['id'][:8]} ADE={r['ade']:.2f}m FDE={r['fde']:.2f}m",
                             fontsize=10)
            except Exception as e:
                pass
        fig.suptitle(f"Failure gallery (frame {frame_idx+1}/4) — top-{len(samples)} failures by ADE",
                     fontsize=14, fontweight='bold')

    anim = animation.FuncAnimation(fig, update, frames=4, interval=2000, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata={'title': 'FSDrive Failure Progression'}, bitrate=3000)
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  wrote {out_path} (4 frames @ {fps}fps = {4/fps:.0f}s)", flush=True)


def video_curve_progression(rows, out_path, fps=2):
    """Video 5: Sorted by curvature — straight first, then increasingly curved turns."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    samples = sorted(avail, key=lambda r: r['curvature'])[:25]

    print(f"[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    import matplotlib.animation as animation
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    def update(frame_idx):
        for ax in axes: ax.clear()
        r = samples[frame_idx]
        try:
            img = Image.open(r['images'][0]).convert('RGB')
            tgt_w = 1200
            ratio = tgt_w / img.size[0]
            img_resized = img.resize((tgt_w, int(img.size[1] * ratio)), Image.LANCZOS)
            arr = np.array(img_resized)
            H, W = arr.shape[:2]
            axes[0].set_xlim(0, W); axes[0].set_ylim(H, 0); axes[0].set_aspect('equal')
            axes[0].imshow(arr, origin='upper')
            axes[0].set_xticks([]); axes[0].set_yticks([])
            gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
            pred_pix = helper.project_ego_to_image(r['pred'], r['id'])
            def plot_pts(ax, pts, color, marker):
                m = ~np.isnan(pts[:, 0])
                m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
                if m_in.sum() >= 1:
                    ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                            ls='-', markersize=7, linewidth=2.5, alpha=0.9)
            plot_pts(axes[0], gt_pix, '#00cc00', 'o')
            plot_pts(axes[0], pred_pix, '#ee2222', '^')

            # BEV
            gt = r['gt']; pred = r['pred']
            axes[1].plot(gt[:, 0], gt[:, 1], 'g-o', markersize=10, linewidth=2.5, label='GT')
            axes[1].plot(pred[:, 0], pred[:, 1], 'r--^', markersize=9, linewidth=2.5, label='Pred')
            axes[1].scatter([0], [0], c='blue', s=200, marker='*', zorder=5, label='Ego')
            axes[1].set_xlim(-5, 30); axes[1].set_ylim(-5, 5)
            axes[1].grid(True, alpha=0.3); axes[1].set_aspect('equal')
            axes[1].legend(fontsize=9)

            # Curvature evolution
            curvs_so_far = [s['curvature'] for s in samples[:frame_idx+1]]
            axes[2].plot(range(1, frame_idx+2), curvs_so_far, 'g-o', markersize=4)
            axes[2].axhline(0.3, color='gray', linestyle='--', alpha=0.5, label='curve threshold')
            axes[2].set_xlabel('sample rank (sorted by curvature)')
            axes[2].set_ylabel('curvature (m)')
            axes[2].set_title('Curvature progression (low → high)')
            axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=8)

            fig.suptitle(f"Curve progression: frame {frame_idx+1}/{len(samples)}  "
                         f"id={r['id'][:8]}  curv={r['curvature']:.2f}  spd={r['speed']:.1f}",
                         fontsize=14, fontweight='bold')
        except Exception as e:
            pass
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(samples), interval=500, blit=False)
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata={'title': 'FSDrive Curve Progression'}, bitrate=2500)
    anim.save(out_path, writer=writer)
    plt.close(fig)
    print(f"  wrote {out_path} ({len(samples)} frames @ {fps}fps = {len(samples)/fps:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_enriched.json")
    ap.add_argument("--out_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_videos")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[load] {len(rows)} rows", flush=True)

    print("\n[1/5] Scene progression video...", flush=True)
    video_scene_progression(rows, os.path.join(args.out_dir, "video_scene_progression.mp4"), fps=1)
    print("\n[2/5] Speed progression video...", flush=True)
    video_speed_progression(rows, os.path.join(args.out_dir, "video_speed_progression.mp4"), fps=2)
    print("\n[3/5] Error progression video...", flush=True)
    video_error_progression(rows, os.path.join(args.out_dir, "video_error_progression.mp4"), fps=2)
    print("\n[4/5] Failure progression video...", flush=True)
    video_failure_progression(rows, os.path.join(args.out_dir, "video_failure_progression.mp4"), fps=1)
    print("\n[5/5] Curve progression video...", flush=True)
    video_curve_progression(rows, os.path.join(args.out_dir, "video_curve_progression.mp4"), fps=2)


if __name__ == "__main__":
    main()