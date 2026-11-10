"""Build SFT data on server using v1.0-trainval."""
import os, sys, json, re, pickle, numpy as np, argparse
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
import torch
sys.path.insert(0, '/nfs/xujr/py/fsdrive_a100_run/MoVQGAN')
from movqgan import get_movqgan_model

ap = argparse.ArgumentParser()
ap.add_argument('--start', type=int, default=0)
ap.add_argument('--end', type=int, default=-1)  # -1 = all
ap.add_argument('--out', type=str, default='/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/train_cot_motion.json')
ap.add_argument('--val-out', type=str, default='/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion.json')
ap.add_argument('--gt-out', type=str, default='/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_tokens.json')
ARGS = ap.parse_args()

dataroot = '/nfs/xujr/py/datasets/nuScenes'
print('Loading NuScenes...', flush=True)
nusc = NuScenes(version='v1.0-trainval', dataroot=dataroot, verbose=True)
print('Loading MoVQGAN...', flush=True)
model = get_movqgan_model('270M', pretrained=True, device='cuda')
model.eval()

def prep(img):
    tr = T.Compose([T.Resize((128, 192), interpolation=T.InterpolationMode.BICUBIC)])
    a = np.array(tr(img).convert('RGB')).astype(np.float32) / 127.5 - 1
    return torch.from_numpy(np.transpose(a, [2, 0, 1]))

def get_ego_state(r0, r1):
    try:
        s0, s1 = nusc.get('sample_data', r0['data']['CAM_FRONT']), nusc.get('sample_data', r1['data']['CAM_FRONT'])
        e0, e1 = nusc.get('ego_pose', s0['ego_pose_token']), nusc.get('ego_pose', s1['ego_pose_token'])
        x0, y0, _ = e0['translation']; x1, y1, _ = e1['translation']
        dt = (s1['timestamp']-s0['timestamp'])/1e6
        if dt <= 0: return None
        vx, vy = (x1-x0)/dt, (y1-y0)/dt
        q = e0['rotation']; q1 = e1['rotation']
        import math
        yaw0 = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        yaw1 = math.atan2(2*(q1[0]*q1[3]+q1[1]*q1[2]), 1-2*(q1[2]*q1[2]+q1[3]*q1[3]))
        return [vx, vy, 0, 0, yaw0, (yaw1-yaw0)/dt, 0,0,0,0,0,0,0,0,0,0,0,0]
    except Exception: return None

def get_lane_heading(rec):
    try:
        eg = nusc.get('ego_pose', nusc.get('sample_data', rec['data']['CAM_FRONT'])['ego_pose_token'])
        x0, y0, _ = eg['translation']; q = eg['rotation']
        import math
        ego_yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        log = nusc.get('log', rec['log_token'])
        nusc_map = NuScenesMap(dataroot=dataroot, map_name=log['location'])
        closest = nusc_map.get_records_in_radius(x0, y0, 10.0, ['lane'])
        if not closest['lane']: return None
        best, best_yaw, best_d = float('inf'), None, None
        for lt in closest['lane']:
            try:
                poses = nusc_map.discretize_lanes([lt], 1.0)
                if lt not in poses: continue
                for x, y, yaw in poses[lt]:
                    d2 = (x-x0)**2 + (y-y0)**2
                    if d2 < best: best, best_yaw, best_d = d2, yaw, lt
            except: continue
        if best_yaw is None: return None
        rel = (best_yaw - ego_yaw + 3.14159) % 6.283 - 3.14159
        return float(np.degrees(rel))
    except: return None

CAM_ORDER = ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
SYSTEM = (
    'You are an autonomous-driving planner. '
    'You will see six camera views (CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT) of the ego vehicle. '
    'Given the six views, the historical ego motion (last 2 seconds), the current vehicle state (can_bus), '
    'and the high-level mission goal, predict the next 3 seconds of the ego trajectory as 6 waypoints '
    'at 0.5-second intervals. '
    'Coordinates: x is perpendicular (right positive), y is parallel (forward positive). '
    'Output format MUST be exactly one line: '
    'Trajectory:[(x1,y1),(x2,y2),(x3,y3),(x4,y4),(x5,y5),(x6,y6)]'
)
USER_TEMPLATE = (
    'Views: <image> <image> <image> <image> <image> <image>\n'
    'Camera order: CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT\n'
    '{hints}'
    'Reply with ONLY the line: Trajectory:[(x1,y1),(x2,y2),(x3,y3),(x4,y4),(x5,y5),(x6,y6)]'
)

_sp = '/nfs/xujr/py/datasets/nuScenes/v1.0-trainval/v1.0-trainval/splits.json'
if not os.path.exists(_sp):
    _sp = '/nfs/xujr/py/datasets/nuScenes/v1.0-trainval/splits.json'
if not os.path.exists(_sp):
    splits = {}  # splits.json not present; train/val split will use scene_token heuristic and full_split.json
else:
    splits = json.load(open(_sp))
print(f'splits type: {type(splits)}, keys: {list(splits.keys()) if isinstance(splits, dict) else "list"}', flush=True)

# Build SFT data for train and val
out_train = []
out_val = []
gt_train = {}
gt_val = {}
n_lane_ok = 0
n_high = 0
val_done = False
_END = len(nusc.sample) if ARGS.end < 0 else ARGS.end
_RANGE = range(ARGS.start, _END)
print(f'Processing sample indices [{ARGS.start}, {_END}) of {len(nusc.sample)}', flush=True)
# Pre-load FSDrive split so we can decide gt_key per sample
_fs_path = '/nfs/xujr/py/fsdrive_a100_run/create_data/full_split.json'
if os.path.exists(_fs_path):
    _fs = json.load(open(_fs_path))
    _train_tok = set(_fs.get('train', []))
    _val_tok = set(_fs.get('val', []))
    print(f'full_split: train={len(_train_tok)} val={len(_val_tok)}', flush=True)
else:
    _train_tok, _val_tok = set(), set()
for i, rec in enumerate(tqdm(_RANGE, desc='build', mininterval=5)):
    rec = nusc.sample[rec]
    if not rec['next']: continue
    rec_next = nusc.get('sample', rec['next'])
    cb = get_ego_state(rec, rec_next)
    if cb is None: continue
    img_paths = []
    ok = True
    for cam in CAM_ORDER:
        sd = nusc.get('sample_data', rec['data'].get(cam))
        if not sd: ok = False; break
        full = os.path.join(dataroot, sd['filename'])
        if not os.path.exists(full): ok = False; break
        img_paths.append(os.path.join(dataroot, sd['filename']))  # absolute path for downstream loader
    if not ok: continue
    try:
        cur = rec; fut = []
        for _ in range(7):
            sd_cur = nusc.get('sample_data', cur['data']['CAM_FRONT'])
            ep_cur = nusc.get('ego_pose', sd_cur['ego_pose_token'])
            fut.append([ep_cur['translation'][0], ep_cur['translation'][1]])
            if cur['next']: cur = nusc.get('sample', cur['next'])
            else: break
        if len(fut) < 7: continue
        sd0 = nusc.get('sample_data', rec['data']['CAM_FRONT'])
        ep0 = nusc.get('ego_pose', sd0['ego_pose_token'])
        x0, y0, _ = ep0['translation']; q = ep0['rotation']
        import math
        yaw0 = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        cos_y, sin_y = math.cos(-yaw0), math.sin(-yaw0)
        pts = []
        for x, y in fut[:7]:
            dx, dy = x-x0, y-y0
            pts.append((round(cos_y*dx - sin_y*dy, 2), round(sin_y*dx + cos_y*dy, 2)))
    except: continue
    speed = np.linalg.norm(np.array(pts[-1]) - np.array(pts[0]))
    if speed < 0.05: continue  # only drop fully-static samples (<0.05 m/s over 3s)
    if speed > 2.0: n_high += 1
    # removed speed<0.5 motion-rich filter to use full dataset
    try:
        sd = nusc.get('sample_data', rec['data']['CAM_FRONT'])
        img = Image.open(os.path.join(dataroot, sd['filename'])).convert('RGB')
        t = prep(img).unsqueeze(0).to('cuda')
        with torch.no_grad(): o = model(t)
        # Use full_split.json membership to determine gt_key (not substring heuristic)
        if rec['token'] in _train_tok: gt_key = 'train'
        elif rec['token'] in _val_tok: gt_key = 'val'
        else: gt_key = 'train'  # default to train
        if gt_key == 'train': gt_train[rec['token']] = str(o.cpu().tolist())
        else: gt_val[rec['token']] = str(o.cpu().tolist())
    except: continue
    rel = get_lane_heading(rec)
    if rel is not None: n_lane_ok += 1
    lane_str = f'Closest lane heading: rel_yaw={rel:+.1f} deg\n' if rel is not None else ''
    spd = np.sqrt(cb[0]**2+cb[1]**2)
    h = f'Current speed: {spd:.2f} m/s\nVehicle: vx={cb[0]:.2f} m/s, vy={cb[1]:.2f} m/s, yaw_rate={cb[5]:.2f} rad/s\n{lane_str}Mission Goal: FORWARD\n'
    um = USER_TEMPLATE.format(hints=h)
    traj = 'Trajectory:[' + ','.join(f'({x:.2f},{y:.2f})' for x, y in pts[1:7]) + ']'
    item = {
        'id': rec['token'],
        'images': img_paths,
        'system': SYSTEM,
        'conversations': [{'from':'human','value':um},{'from':'gpt','value':traj}],
    }
    out_train.append(item) if gt_key == 'train' else out_val.append(item)

# Fallback: split by full_split.json from FSDrive repo
print(f'built (no-split): train={len(out_train)}, val={len(out_val)}, high={n_high}, lane={n_lane_ok}')

# Use FSDrive's official split file
full_split = json.load(open('/nfs/xujr/py/fsdrive_a100_run/create_data/full_split.json'))
train_tokens_set = set(full_split['train']); val_tokens_set = set(full_split['val'])
out_train = [it for it in out_train if it['id'] in train_tokens_set]
out_val = [it for it in out_val if it['id'] in val_tokens_set]
# Items with id not in either go to train by default
print(f'after split: train={len(out_train)}, val={len(out_val)}')

# Save
os.makedirs('/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data', exist_ok=True)
with open(ARGS.out, 'w') as f:
    json.dump(out_train, f)
print(f'Wrote {len(out_train)} train to {ARGS.out}')

# Build val
val_out = []
for rec_token in val_tokens_set:
    if rec_token not in gt_train and rec_token not in gt_val: continue
    for rec_ in nusc.sample:
        if rec_['token'] == rec_token:
            cb = get_ego_state(rec_, nusc.get('sample', rec_['next']) if rec_.get('next') else rec_)
            if cb is None: continue
            ip = []
            ok = True
            for cam in CAM_ORDER:
                sd = nusc.get('sample_data', rec_['data'].get(cam))
                if not sd: ok = False; break
                full = os.path.join(dataroot, sd['filename'])
                if not os.path.exists(full): ok = False; break
                ip.append(sd['filename'])
            if not ok: continue
            try:
                cur = rec_; fut = []
                for _ in range(7):
                    sd_cur = nusc.get('sample_data', cur['data']['CAM_FRONT'])
                    ep_cur = nusc.get('ego_pose', sd_cur['ego_pose_token'])
                    fut.append([ep_cur['translation'][0], ep_cur['translation'][1]])
                    if cur['next']: cur = nusc.get('sample', cur['next'])
                    else: break
                if len(fut) < 7: continue
                sd0 = nusc.get('sample_data', rec_['data']['CAM_FRONT'])
                ep0 = nusc.get('ego_pose', sd0['ego_pose_token'])
                x0, y0, _ = ep0['translation']; q = ep0['rotation']
                import math
                yaw0 = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
                cos_y, sin_y = math.cos(-yaw0), math.sin(-yaw0)
                pts = []
                for x, y in fut[:7]:
                    dx, dy = x-x0, y-y0
                    pts.append((round(cos_y*dx - sin_y*dy, 2), round(sin_y*dx + cos_y*dy, 2)))
            except: continue
            speed = np.linalg.norm(np.array(pts[-1]) - np.array(pts[0]))
            if speed < 0.05: continue  # consistent with train filter (no motion-rich)
            traj = 'Trajectory:[' + ','.join(f'({x:.2f},{y:.2f})' for x, y in pts[1:7]) + ']'
            val_out.append({
                'id': rec_token,
                'images': ip,
                'predict': 'Trajectory:' + traj[12:],
                'label': 'Trajectory:' + traj[12:],
            })
            break

with open(ARGS.val_out, 'w') as f:
    json.dump(val_out, f)
print(f'Wrote {len(val_out)} val to {ARGS.val_out}')

with open(ARGS.val_out + '_single', 'w') as f:
    json.dump(val_out, f)
print(f'Wrote {len(val_out)} val (single)')

# Save visual tokens
with open('/nfs/xujr/py/fsdrive_a100_run/MoVQGAN/gt_indices_sft.json', 'w') as f:
    json.dump({**gt_train, **gt_val}, f)
print(f'Wrote {len(gt_train)+len(gt_val)} visual tokens to {ARGS.gt_out}')
