"""Focused inference + per-sample visualization on a curated diverse subset.

Picks 24 samples spanning:
- 4 speed buckets × 3 samples
- 3 scenes (n008, n015, etc.)

For each sample, saves:
- CAM_FRONT overlay PNG (single image)
- 6-camera surround PNG (one row of 6 cameras)
- BEV trajectory PNG

Plus a per-sample JSON line with metadata.
"""
import argparse, json, os, re, time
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




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_jsonl", default="/nfs/xujr/py/fsdrive_a100_run/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_enriched.json")
    ap.add_argument("--out_dir", default="/nfs/xujr/py/fsdrive_a100_run/results_focused_viz")
    ap.add_argument("--n_per_bucket", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[load] {args.results_jsonl}", flush=True)
    rows = []
    with open(args.results_jsonl) as f:
        for line in f:
            d = json.loads(line)
            pred = parse_traj(d['predict'])
            gt = parse_traj(d['label'])
            if pred is None or gt is None: continue
            diff = np.linalg.norm(pred - gt, axis=1)
            d['pred_arr'] = pred
            d['gt_arr'] = gt
            d['ade'] = float(diff.mean())
            d['fde'] = float(diff[-1])
            d['per_wp_ade'] = diff.tolist()
            rows.append(d)

    enriched = json.load(open(args.enriched))
    id_to_imgs = {e['id']: e['images'] for e in enriched}
    for r in rows:
        if r['id'] in id_to_imgs:
            r['images'] = id_to_imgs[r['id']]

    print(f"[load] {len(rows)} rows", flush=True)
    avail = [r for r in rows if r.get('images') and os.path.exists(r['images'][0])]
    print(f"[load] {len(avail)} rows with images", flush=True)

    # Curate diverse subset: 6 samples per 4 speed buckets = 24 total
    buckets = [(0, 2), (2, 5), (5, 10), (10, 50)]
    bucket_labels = ['slow', 'medium', 'fast', 'veryfast']
    selected = []
    for (lo, hi), lbl in zip(buckets, bucket_labels):
        candidates = [r for r in avail if lo <= r['speed'] < hi]
        candidates.sort(key=lambda r: r['ade'])
        # take best, median, worst from each bucket — but ensure diversity in scene
        n = args.n_per_bucket
        if len(candidates) <= n:
            picks = candidates
        else:
            picks = [candidates[0], candidates[len(candidates)//4],
                     candidates[len(candidates)//2], candidates[3*len(candidates)//4],
                     candidates[-2], candidates[-1]][:n]
        for r in picks:
            r['_bucket'] = lbl
            selected.append(r)

    print(f"[wrote] curating {len(selected)} samples ({sum(1 for r in selected if r.get('_bucket'))})", flush=True)

    calib = get_cam_calib()
    print("[load] nuScenes calibration ...", flush=True)

    # Write per-sample JSONL
    jsonl_out = os.path.join(args.out_dir, "focused_predictions.jsonl")
    with open(jsonl_out, 'w') as f:
        for r in selected:
            d = {k: v for k, v in r.items() if k not in ('pred_arr', 'gt_arr')}
            d['bucket'] = r.get('_bucket')
            d['pred'] = r['pred_arr'].tolist()
            d['gt'] = r['gt_arr'].tolist()
            f.write(json.dumps(d) + '\n')
    print(f"[wrote] {jsonl_out}", flush=True)

    # Save per-sample visualizations
    cams = ['FRONT', 'FRONT_LEFT', 'FRONT_RIGHT', 'BACK', 'BACK_LEFT', 'BACK_RIGHT']
    saved = 0
    for k, r in enumerate(selected):
        if not r.get('images'): continue
        bucket = r['_bucket']
        sample_id = r['id']
        # === 1) CAM_FRONT overlay (single image) ===
        try:
            fig, ax = plt.subplots(figsize=(12, 6.75))
            img_path = r['images'][0]
            img = Image.open(img_path).convert('RGB')
            tgt_w = 1600
            ratio = tgt_w / img.size[1]
            img_resized = img.resize((int(img.size[0] * ratio), tgt_w), Image.LANCZOS)
            arr = np.array(img_resized)
            ax.imshow(arr)
            h, w = arr.shape[:2]
            sx, sy = w / float(img.size[0]), h / float(img.size[1])
            cam = cam_from_path(img_path)
            gt_native = calib.project_ego_to_image(r['gt_arr'], r['id'], cam)
            pred_native = calib.project_ego_to_image(r['pred_arr'], r['id'], cam)
            gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
            pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
            for pix, color, mk, ls in ((gt_pix, '#00cc00', 'o', '-'),
                                       (pred_pix, '#ee2222', '^', '--')):
                m = ~np.isnan(pix[:, 0]) & ~np.isnan(pix[:, 1])
                m &= (pix[:, 0] > 0) & (pix[:, 0] < w) & (pix[:, 1] > 0) & (pix[:, 1] < h)
                if m.sum() >= 2:
                    ax.plot(pix[m, 0], pix[m, 1], color=color, marker=mk, ls=ls,
                            markersize=14, linewidth=4, alpha=0.95)
            ax.set_title(f"[{bucket}] id={sample_id[:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m  speed={r['speed']:.1f}",
                         fontsize=13, fontweight='bold')
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.01, 0.99, "GT=green  Pred=red", transform=ax.transAxes,
                    fontsize=12, color='yellow', va='top', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.7))
            out_cam = os.path.join(args.out_dir, f"cam_{k:02d}_{bucket}_id{sample_id[:8]}_ADE{r['ade']:.2f}.png")
            plt.savefig(out_cam, dpi=80, bbox_inches='tight')
            plt.close(fig)
            saved += 1
        except Exception as e:
            print(f"  [warn] cam save failed {sample_id}: {e}", flush=True)

        # === 2) 6-camera surround ===
        try:
            fig, axes = plt.subplots(1, 6, figsize=(20, 3.5))
            for j, (img_path, cam_name) in enumerate(zip(r['images'][:6], cams)):
                ax = axes[j]
                img = Image.open(img_path).convert('RGB')
                tgt_w = 600
                ratio = tgt_w / img.size[1]
                img_resized = img.resize((int(img.size[0] * ratio), tgt_w), Image.LANCZOS)
                arr = np.array(img_resized)
                ax.imshow(arr)
                h, w = arr.shape[:2]
                sx, sy = w / float(img.size[0]), h / float(img.size[1])
                full_cam = cam_from_path(img_path, 'CAM_' + cam_name)
                gt_native = calib.project_ego_to_image(r['gt_arr'], r['id'], full_cam)
                pred_native = calib.project_ego_to_image(r['pred_arr'], r['id'], full_cam)
                gt_pix = np.column_stack([gt_native[:, 0] * sx, gt_native[:, 1] * sy])
                pred_pix = np.column_stack([pred_native[:, 0] * sx, pred_native[:, 1] * sy])
                for pix, style in ((gt_pix, 'g-o'), (pred_pix, 'r--^')):
                    m = ~np.isnan(pix[:, 0]) & ~np.isnan(pix[:, 1])
                    m &= (pix[:, 0] > 0) & (pix[:, 0] < w) & (pix[:, 1] > 0) & (pix[:, 1] < h)
                    if m.sum() >= 2:
                        ax.plot(pix[m, 0], pix[m, 1], style, markersize=8, linewidth=2.5)
                ax.set_title(f"{full_cam.replace('CAM_', 'CAM_')}", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                if j == 0: ax.legend(['GT', 'Pred'], fontsize=9, loc='upper left')
            plt.suptitle(f"[{bucket}] id={sample_id[:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m  spd={r['speed']:.1f}  (6-camera surround)",
                         fontsize=13, fontweight='bold')
            out_sur = os.path.join(args.out_dir, f"surround_{k:02d}_{bucket}_id{sample_id[:8]}_ADE{r['ade']:.2f}.png")
            plt.savefig(out_sur, dpi=80, bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            print(f"  [warn] surround save failed {sample_id}: {e}", flush=True)

        # === 3) BEV trajectory ===
        try:
            gt = r['gt_arr']
            pred = r['pred_arr']
            fig, ax = plt.subplots(figsize=(8, 6))
            xmin, xmax = min(gt[:,0].min(), pred[:,0].min()), max(gt[:,0].max(), pred[:,0].max())
            ymin, ymax = min(gt[:,1].min(), pred[:,1].min()), max(gt[:,1].max(), pred[:,1].max())
            pad = max(2, (xmax - xmin) * 0.1)
            xmin -= pad; xmax += pad; ymin -= pad; ymax += pad
            ax.plot(gt[:, 0], gt[:, 1], 'g-o', markersize=12, linewidth=3, label='GT')
            for i, (gx, gy) in enumerate(gt):
                ax.annotate(str(i+1), (gx, gy), color='darkgreen', fontsize=11,
                            fontweight='bold', xytext=(8, 8), textcoords='offset points')
            ax.plot(pred[:, 0], pred[:, 1], 'r--^', markersize=11, linewidth=3, label='Pred')
            for i, (px, py) in enumerate(pred):
                ax.annotate(str(i+1), (px, py), color='darkred', fontsize=11,
                            fontweight='bold', xytext=(8, 8), textcoords='offset points')
            ax.scatter([0], [0], c='blue', s=250, marker='*', zorder=5, label='Ego')
            ax.annotate('', xy=(xmax, 0), xytext=(xmin, 0),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.4))
            ax.annotate('', xy=(0, ymax), xytext=(0, ymin),
                        arrowprops=dict(arrowstyle='->', color='gray', lw=1, alpha=0.4))
            ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
            ax.set_xlabel('forward (m)', fontsize=11); ax.set_ylabel('lateral (m)', fontsize=11)
            ax.set_title(f"[{bucket}] id={sample_id[:8]}  ADE={r['ade']:.2f}m  FDE={r['fde']:.2f}m",
                         fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3); ax.set_aspect('equal'); ax.legend(fontsize=10)
            out_bev = os.path.join(args.out_dir, f"bev_{k:02d}_{bucket}_id{sample_id[:8]}_ADE{r['ade']:.2f}.png")
            plt.savefig(out_bev, dpi=100, bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            print(f"  [warn] bev save failed {sample_id}: {e}", flush=True)

        if (k + 1) % 4 == 0:
            print(f"  saved {k+1}/{len(selected)}", flush=True)

    print(f"\n[wrote] {saved} CAM_FRONT overlays + {len(selected)} surround + {len(selected)} BEV", flush=True)
    print(f"Done in {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()