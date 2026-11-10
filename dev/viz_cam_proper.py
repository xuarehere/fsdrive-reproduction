"""Proper nuScenes-calibrated trajectory projection onto CAM_FRONT.

The previous simplified projection assumed a flat pinhole model that did
not match real road positions. This version uses actual nuScenes camera
intrinsics + ego pose to compute pixel coordinates properly.

Coordinate conversion:
  ego (forward, lateral, z=0) → world → camera (cam_x, cam_y, cam_z) → image (u, v)

Run via system python (/usr/bin/python3) since qwen_pretrain env
doesn't have nuScenes installed.
"""
import argparse, json, os, re, sys as sys_mod
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np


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
    """Loads nuScenes once and caches per-sample calibration."""
    def __init__(self, dataroot='/nfs/xujr/py/datasets/nuScenes',
                 version='v1.0-trainval'):
        from nuscenes.nuscenes import NuScenes
        from pyquaternion import Quaternion
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        self.Quaternion = Quaternion
        self._cache = {}

    def get_cam_params(self, sample_token):
        """Return (intrinsic_K, ego_pose_T, sensor_T) for CAM_FRONT.

        intrinsic_K: 3x3
        ego_pose_T: 4x4 transform global→ego (inverse of ego→global)
        sensor_T: 4x4 transform ego→sensor
        Combined: world→image = K @ sensor @ ego_inv
        """
        if sample_token in self._cache:
            return self._cache[sample_token]
        sample = self.nusc.get('sample', sample_token)
        sd_cam = self.nusc.get('sample_data', sample['data']['CAM_FRONT'])
        cs = self.nusc.get('calibrated_sensor', sd_cam['calibrated_sensor_token'])
        ep = self.nusc.get('ego_pose', sd_cam['ego_pose_token'])

        K = np.array(cs['camera_intrinsic'])  # 3x3
        cs_rot = self.Quaternion(cs['rotation']).rotation_matrix  # sensor→ego (nuScenes convention)
        cs_trans = np.array(cs['translation'])  # camera position in ego frame

        # ego→sensor transform: p_sensor = R_es @ (p_ego - t_es)
        # = R_es @ p_ego - R_es @ t_es
        # Where R_es = R_se^T (inverse of sensor→ego)
        # So R_es = cs_rot.T
        sensor_T = np.eye(4)
        sensor_T[:3, :3] = cs_rot.T  # ego→sensor rotation
        sensor_T[:3, 3] = -cs_rot.T @ cs_trans  # ego→sensor translation

        result = (K, sensor_T)
        self._cache[sample_token] = result
        return result

    def project_ego_to_image(self, traj_ego, sample_token):
        """Project (forward, lateral) ego-frame trajectory to image pixels.

        Convention: traj_ego[i] = (forward_m, lateral_m).
        In nuScenes ego frame:
          - x-axis = forward
          - y-axis = left
          - z-axis = up

        We assume the trajectory points lie on the ground plane (z_ego = 0).
        """
        K, sensor_T = self.get_cam_params(sample_token)
        # Build 4x4 ego-frame points: (forward, lateral, 0, 1)
        N = len(traj_ego)
        pts_ego = np.hstack([traj_ego, np.zeros((N, 1)), np.ones((N, 1))])  # [N, 4]
        # Transform to sensor frame
        pts_sensor = pts_ego @ sensor_T.T  # [N, 4]
        # Project to image (pinhole): u = K @ (x/z, y/z, 1)
        # Skip points behind camera (z < 0)
        zs = pts_sensor[:, 2]
        valid = zs > 0.1
        pixels = np.full((N, 2), np.nan)
        if valid.sum() > 0:
            xs = pts_sensor[valid, 0] / zs[valid]
            ys = pts_sensor[valid, 1] / zs[valid]
            ones = np.ones_like(xs)
            proj = np.stack([xs, ys, ones], axis=1)  # [V, 3]
            uvw = proj @ K.T  # [V, 3]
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
                'pred': pred, 'gt': gt,
                'ade': float(diff.mean()),
                'fde': float(diff[-1]),
            })
    enriched = json.load(open(enriched_path))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
    return rows


def fig_cam_proper_projection(rows, out_path, n=8, jsonl_enriched=None):
    """Generate paper-style Fig 3 gallery using PROPER nuScenes projection."""
    from PIL import Image
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    sorted_rows = sorted(avail, key=lambda r: r['ade'])
    picks = sorted_rows[:n//2] + sorted_rows[-n//2:]
    picks = picks[:n]

    # Load nuScenes helper (in this process)
    print("[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    # Setup figure
    cols = 4
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 6.5, rows_n * 4))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)
    fig.suptitle(f"Fig: Proper-projection GT (green) vs Pred (red) — uses nuScenes camera intrinsics+ego-pose",
                 fontsize=13, fontweight='bold')

    for k, r in enumerate(picks):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        try:
            img = Image.open(r['images'][0]).convert('RGB')
            tgt_w = 1280
            ratio = tgt_w / img.size[0]
            new_size = (tgt_w, int(img.size[1] * ratio))
            img_resized = img.resize(new_size, Image.LANCZOS)
            arr = np.array(img_resized)
            H, W = arr.shape[:2]
            ax.imshow(arr)

            # Proper projection
            gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
            pred_pix = helper.project_ego_to_image(r['pred'], r['id'])

            def plot_pts_thick(pts, color, marker, ls, lbl, line_w=6, mark_sz=18):
                """Plot trajectory with thick lines, large markers, white outline for visibility."""
                m = ~np.isnan(pts[:, 0])
                m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
                # Draw white outline first (slightly thicker)
                if m_in.sum() >= 2:
                    ax.plot(pts[m_in, 0], pts[m_in, 1], color='white', marker='o',
                            ls=ls, markersize=mark_sz + 4, linewidth=line_w + 4,
                            alpha=0.7, zorder=2)
                if m.sum() >= 2:
                    ax.plot(pts[m, 0], pts[m, 1], color=color, marker=marker, ls=ls,
                            markersize=mark_sz, linewidth=line_w, label=lbl, alpha=0.95, zorder=4)
                    # Number each waypoint with offset
                    for i, (px, py) in enumerate(pts):
                        if not (np.isnan(px) or np.isnan(py)):
                            ax.annotate(str(i+1), (px, py), color='white', fontsize=11,
                                        fontweight='bold', ha='center', va='center',
                                        xytext=(0, 0), textcoords='offset points', zorder=5)
                            ax.annotate(str(i+1), (px, py), color=color, fontsize=11,
                                        fontweight='bold', ha='center', va='center',
                                        xytext=(0, 0), textcoords='offset points', zorder=6)
            plot_pts_thick(gt_pix, '#00dd00', 'o', '-', 'GT', line_w=6, mark_sz=18)
            plot_pts_thick(pred_pix, '#ff2222', '^', '--', 'Pred', line_w=6, mark_sz=18)
            ax.set_title(f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m  spd={r['speed']:.1f}",
                         fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            if k == 0:
                ax.legend(loc='upper left', fontsize=12, framealpha=0.95, edgecolor='black')
                ax.text(0.01, 0.99, "GT=green  Pred=red", transform=ax.transAxes,
                        fontsize=11, color='yellow', va='top', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.7))
        except Exception as e:
            ax.text(0.5, 0.5, f"{type(e).__name__}: {e}", ha='center', transform=ax.transAxes, fontsize=8)
    for k in range(len(picks), rows_n * cols):
        axes[k // cols, k % cols].axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_enriched.json")
    ap.add_argument("--out_path", default="/nfs/xujr/py/fsdrive_a100_run/results_viz_v8_paper/fig_cam_proper.png")
    args = ap.parse_args()
    rows = load_results(args.jsonl, args.enriched)
    print(f"[viz] {len(rows)} rows", flush=True)
    fig_cam_proper_projection(rows, args.out_path, n=8)


if __name__ == "__main__":
    main()