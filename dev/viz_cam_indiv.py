"""Save BOTH individual per-sample images AND combined gallery per type.

Layout:
- {out_dir}/{type_name}/{idx:02d}_{sample_id}_ADE{ade}.png  (individual, large)
- {out_dir}/{type_name}_combined.png                          (combined gallery)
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
    id_to_scene = {e['id']: e['_scene'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]
            r['scene'] = id_to_scene.get(r['id'])
    return rows


def render_individual(r, out_path, helper):
    """Render a SINGLE sample at large size."""
    try:
        img = Image.open(r['images'][0]).convert('RGB')
        tgt_w = 1600
        ratio = tgt_w / img.size[0]
        new_size = (tgt_w, int(img.size[1] * ratio))
        img_resized = img.resize(new_size, Image.LANCZOS)
        arr = np.array(img_resized)
        H, W = arr.shape[:2]
        fig, ax = plt.subplots(figsize=(16, 9))
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect('equal')
        ax.imshow(arr, origin='upper')
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
        pred_pix = helper.project_ego_to_image(r['pred'], r['id'])

        def plot_pts(pts, color, marker, ls, lbl):
            m = ~np.isnan(pts[:, 0])
            m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
            if m_in.sum() >= 1:
                ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                        ls=ls, markersize=9, linewidth=3, label=lbl, alpha=0.95)
                for px, py in pts[m_in]:
                    ax.plot(px, py, color=color, marker=marker, markersize=9, alpha=0.95)
        plot_pts(gt_pix, '#00cc00', 'o', '-', 'GT')
        plot_pts(pred_pix, '#ee2222', '^', '--', 'Pred')
        ax.text(0.01, 0.99, "GT=green  Pred=red", transform=ax.transAxes,
                fontsize=12, color='yellow', va='top', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.7))
        ax.legend(loc='upper left', fontsize=12, framealpha=0.9)
        ax.set_title(f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m  speed={r['speed']:.1f}",
                     fontsize=13)
        plt.tight_layout()
        plt.savefig(out_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
        return True
    except Exception as e:
        print(f"  [fail] {out_path}: {e}", flush=True)
        plt.close('all')
        return False


def render_gallery(picks, out_path, title, ncols=5, helper=None):
    """Render combined gallery."""
    avail = [r for r in picks if r.get('images') and os.path.exists(r['images'][0])]
    if not avail:
        print(f"  [skip] no images")
        return
    cols = min(ncols, len(avail))
    rows_n = (len(avail) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 7, rows_n * 4.2))
    if rows_n == 1: axes = axes.reshape(1, -1)
    axes = np.array(axes).reshape(rows_n, -1)
    fig.suptitle(title, fontsize=13, fontweight='bold')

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
            H, W = arr.shape[:2]
            ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect('equal')
            ax.imshow(arr, origin='upper')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            gt_pix = helper.project_ego_to_image(r['gt'], r['id'])
            pred_pix = helper.project_ego_to_image(r['pred'], r['id'])

            def plot_pts(pts, color, marker, ls, lbl):
                m = ~np.isnan(pts[:, 0])
                m_in = m & (pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)
                if m_in.sum() >= 2:
                    ax.plot(pts[m_in, 0], pts[m_in, 1], color=color, marker=marker,
                            ls=ls, markersize=7, linewidth=2.5, label=lbl, alpha=0.9)
                    for px, py in pts[m_in]:
                        ax.plot(px, py, color=color, marker=marker, markersize=7, alpha=0.9)
                if (~m_in).sum() >= 1:
                    ax.plot(pts[~m_in, 0], pts[~m_in, 1], color=color, marker=marker,
                            markersize=4, alpha=0.4)
            plot_pts(gt_pix, '#00cc00', 'o', '-', 'GT')
            plot_pts(pred_pix, '#ee2222', '^', '--', 'Pred')
            ax.set_title(f"id={r['id'][:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m  spd={r['speed']:.1f}",
                         fontsize=10)
            if k == 0:
                ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
                ax.text(0.01, 0.99, "GT=green Pred=red", transform=ax.transAxes,
                        fontsize=9, color='yellow', va='top', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        except Exception as e:
            ax.text(0.5, 0.5, f"{type(e).__name__}: {e}", ha='center', transform=ax.transAxes, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"  wrote {out_path}", flush=True)


def process_type(type_name, picks, out_root, helper, title):
    """Save individual PNGs in subdir + combined gallery."""
    avail = [r for r in picks if r.get('images') and os.path.exists(r['images'][0])]
    avail = avail[:10]  # max 10
    if not avail:
        print(f"  [skip] {type_name}: no samples")
        return

    type_dir = os.path.join(out_root, type_name)
    os.makedirs(type_dir, exist_ok=True)

    print(f"\n=== Type: {type_name} ({len(avail)} samples) ===", flush=True)

    # 1. Individual images (large, detailed)
    for j, r in enumerate(avail):
        out_path = os.path.join(type_dir, f"{j+1:02d}_id{r['id'][:8]}_ADE{r['ade']:.2f}.png")
        if render_individual(r, out_path, helper):
            pass  # success
    print(f"  wrote {len(avail)} individual PNGs in {type_dir}/", flush=True)

    # 2. Combined gallery
    combined_path = os.path.join(out_root, f"{type_name}_combined.png")
    render_gallery(avail, combined_path, title, helper=helper)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_enriched.json")
    ap.add_argument("--out_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_viz_cam_batch")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_results(args.jsonl, args.enriched)
    print(f"[load] {len(rows)} rows", flush=True)
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    sorted_rows = sorted(avail, key=lambda r: r['ade'])

    print("[load] nuScenes ...", flush=True)
    helper = NuSceneHelper()

    process_type("01_best_ade", sorted_rows[:10], args.out_dir, helper,
                 "Best ADE samples (lowest prediction error)")
    process_type("02_worst_ade", sorted_rows[-10:][::-1], args.out_dir, helper,
                 "Worst ADE samples (highest prediction error)")
    process_type("03_speed_slow", sorted([r for r in avail if r['speed'] < 2], key=lambda r: r['ade'])[:10],
                 args.out_dir, helper, "Slow-speed samples (speed < 2 m/s)")
    process_type("04_speed_medium", sorted([r for r in avail if 2 <= r['speed'] < 5], key=lambda r: r['ade'])[:10],
                 args.out_dir, helper, "Medium-speed samples (2-5 m/s)")
    process_type("05_speed_fast", sorted([r for r in avail if 5 <= r['speed'] < 10], key=lambda r: r['ade'])[:10],
                 args.out_dir, helper, "Fast-speed samples (5-10 m/s)")
    process_type("06_speed_veryfast", sorted([r for r in avail if r['speed'] >= 10], key=lambda r: r['ade'])[:10],
                 args.out_dir, helper, "Very-fast samples (>= 10 m/s)")
    process_type("07_curved", sorted([r for r in avail if r['curvature'] > 0.3], key=lambda r: r['ade'])[:10],
                 args.out_dir, helper, "High-curvature samples (turning / lane-change)")
    by_scene = defaultdict(list)
    for r in avail:
        by_scene[r['scene']].append(r)
    top_scenes = sorted(by_scene.items(), key=lambda x: -len(x[1]))[:10]
    picks = []
    for scene, scene_rows in top_scenes:
        scene_rows.sort(key=lambda r: r['ade'])
        picks.append(scene_rows[0])
    process_type("08_scene_diversity", picks, args.out_dir, helper,
                 "Scene diversity (best ADE from 10 different scenes)")
    process_type("09_over_shoot", sorted([r for r in avail if r['signed_fwd_err'] > 1], key=lambda r: -r['ade'])[:10],
                 args.out_dir, helper, "Forward over-shoot failures (pred > GT by > 1m)")
    process_type("10_lateral_mismatch", sorted([r for r in avail if abs(r['signed_curve']) > 1], key=lambda r: -r['ade'])[:10],
                 args.out_dir, helper, "Lateral mismatch failures (curve direction error)")

    print("\nDone", flush=True)


if __name__ == "__main__":
    main()