"""CAM_FRONT projection viz — match vis_traj_v4 paper Fig 3 style.

Key changes:
1. Full image (no crop)
2. Thin lines (linewidth=2.5), small markers
3. NO white outline (clean GT/Pred colors only)
4. Trajectory extends from bottom (ego close) to upper-middle (horizon/far)
"""
import argparse, json, os, re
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
        sensor_T[:3, :3] = cs_rot.T  # ego→sensor (corrected)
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
                'pred': pred, 'gt': gt,
                'ade': float(diff.mean()),
                'fde': float(diff[-1]),
                'curvature': float(np.std(np.diff(gt[:, 1]))),
            })
    enriched = json.load(open(enriched_path))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
    return rows


def fig_cam_v6(rows, out_path, n=8):
    """vis_traj_v4-style: full image, thin lines, trajectory extends to horizon."""
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    sorted_rows = sorted(avail, key=lambda r: r['ade'])

    # Pick 4 best (straight) + 4 with curve
    best = sorted_rows[:4]
    curved = sorted([a for a in avail if a['curvature'] > 0.3], key=lambda r: r['ade'])[:4]
    picks = best + curved

    print(f"[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    cols = 4
    rows_n = (len(picks) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 7, rows_n * 4))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)
    fig.suptitle("Fig: Trajectory overlay on CAM_FRONT (vis_traj_v4-style: full image, thin lines)",
                 fontsize=13, fontweight='bold')

    for k, r in enumerate(picks):
        rk = k // cols; ck = k % cols
        ax = axes[rk, ck]
        try:
            # FULL image, no crop
            img = Image.open(r['images'][0]).convert('RGB')
            tgt_w = 1280
            ratio = tgt_w / img.size[0]
            new_size = (tgt_w, int(img.size[1] * ratio))
            img_resized = img.resize(new_size, Image.LANCZOS)
            arr = np.array(img_resized)
            H, W = arr.shape[:2]
            # Use imshow with pixel extent, then use aspect='auto' so image fills subplot
            # BUT we want aspect ratio preserved — so set axes box size to image aspect
            img_aspect = W / H
            # Axes default is subplot aspect; we set xlim/ylim to image dims for natural ratio
            ax.set_xlim(0, W)
            ax.set_ylim(H, 0)  # invert y so (0,0) is top-left
            ax.set_aspect('equal')  # preserve pixel aspect
            ax.imshow(arr, origin='upper')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
            pred_pix = helper.project_ego_to_image(r['pred'], r['id'])

            def plot_pts_thin(pts, color, marker, ls, lbl):
                """vis_traj_v4 style: thin lines, small markers, no white outline."""
                m = ~np.isnan(pts[:, 0])
                m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
                if m_in.sum() >= 2:
                    ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                            ls=ls, markersize=7, linewidth=2.5, label=lbl, alpha=0.9)
                    # plot in-image-only markers
                    for px, py in pts[m_in]:
                        ax.plot(px, py, color=color, marker=marker, markersize=7, alpha=0.9)
                if (~m_in).sum() >= 1:
                    # off-image points: small faded marker
                    ax.plot(pts[~m_in, 0], pts[~m_in, 1], color=color, marker=marker,
                            markersize=4, alpha=0.4)
            plot_pts_thin(gt_pix, '#00cc00', 'o', '-', 'GT')
            plot_pts_thin(pred_pix, '#ee2222', '^', '--', 'Pred')

            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m  spd={r['speed']:.1f}",
                         fontsize=10)
            if k == 0:
                ax.legend(loc='upper left', fontsize=11, framealpha=0.9)
                ax.text(0.01, 0.99, "GT=green Pred=red", transform=ax.transAxes,
                        fontsize=10, color='yellow', va='top', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        except Exception as e:
            ax.text(0.5, 0.5, f"{type(e).__name__}: {e}", ha='center', transform=ax.transAxes, fontsize=8)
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
    fig_cam_v6(rows, args.out_path)


if __name__ == "__main__":
    main()