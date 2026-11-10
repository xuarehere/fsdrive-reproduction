"""Build SFT data from full v1.0-trainval."""
import os, sys, json, re, pickle, numpy as np
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
import torch
import math
sys.path.insert(0, '/nfs/xujr/py/fsdrive_a100_run/MoVQGAN')
from movqgan import get_movqgan_model

dataroot = '/nfs/xujr/py/datasets/nuScenes'
print('Loading NuScenes...', flush=True)
nusc = NuScenes(version='v1.0-trainval', dataroot=dataroot, verbose=True)
print(f'samples: {len(nusc.sample)}', flush=True)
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
        yaw0 = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        yaw1 = math.atan2(2*(q1[0]*q1[3]+q1[1]*q1[2]), 1-2*(q1[2]*q1[2]+q1[3]*q1[3]))
        return [vx, vy, 0, 0, yaw0, (yaw1-yaw0)/dt, 0,0,0,0,0,0,0,0,0,0,0,0]
    except Exception:
        return None

def get_lane_heading(rec):
    try:
        sd = nusc.get('sample_data', rec['data']['CAM_FRONT'])
        ep = nusc.get('ego_pose', sd['ego_pose_token'])
        x0, y0, _ = ep['translation']; q = ep['rotation']
        ego_yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        log = nusc.get('log', rec['log_token'])
        nusc_map = NuScenesMap(dataroot=dataroot, map_name=log['location'])
        closest = nusc_map.get_records_in_radius(x0, y0, 10.0, ['lane'])
        if not closest['lane']: return None
        best_d, best_yaw = float('inf'), None
        for lt in closest['lane']:
            try:
                poses = nusc_map.discretize_lanes([lt], 1.0)
                if lt not in poses: continue
                for x, y, yaw in poses[lt]:
                    d2 = (x-x0)**2 + (y-y0)**2
                    if d2 < best_d:
                        best_d, best_yaw = d2, yaw
            except Exception: continue
        if best_yaw is None: return None
        rel = (best_yaw - ego_yaw + math.pi) % (2*math.pi) - math.pi
        return float(np.degrees(rel))
    except Exception:
        return None

SYSTEM = (
    'You are an autonomous-driving planner. '
    'You will see six camera views (CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT) of the ego vehicle. '
    'Predict the next 3 seconds of the ego trajectory as 6 waypoints at 0.5-second intervals. '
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

# Build SFT data
splits = json.load(open('/nfs/xujr/py/fsdrive_a100_run/create_data/full_split.json'))
train_set = set(splits['train'])
val_set = set(splits['val'])

out_train, out_val = [], []
gt_train, gt_val = {}, {}

# Process in chunks
chunk_size = 500
n_train_done = 0
n_high_train = 0
n_high_val = 0
print('Processing train split...', flush=True)
for i, rec in enumerate(tqdm(nusc.sample, desc='train')):
    if rec['token'] not in train_set:
        continue
    if not rec.get('next'): continue
    rec_next = nusc.get('sample', rec['next'])
    cb = get_ego_state(rec, rec_next)
    if cb is None: continue
    img_paths = []
    ok = True
    for cam in CAMERAS if False else ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']:
        sd = nusc.get('sample_data', rec['data'].get(cam))
        if not sd: ok = False; break
        full = os.path.join(dataroot, sd['filename'])
        if not os.path.exists(full): ok = False; break
        img_paths.append(sd['filename'])
    if not ok or len(img_paths) < 6: continue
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
        yaw0 = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        cos_y, sin_y = math.cos(-yaw0), math.sin(-yaw0)
        pts = []
        for x, y in fut[:7]:
            dx, dy = x-x0, y-y0
            pts.append((round(cos_y*dx - sin_y*dy, 2), round(sin_y*dx + cos_y*dy, 2)))
    except Exception:
        continue
    speed = np.linalg.norm(np.array(pts[-1]) - np.array(pts[0]))
    if speed < 0.5: continue  # motion-rich only
    try:
        sd = nusc.get('sample_data', rec['data']['CAM_FRONT'])
        img = Image.open(os.path.join(dataroot, sd['filename'])).convert('RGB')
        t = prep(img).unsqueeze(0).to('cuda')
        with torch.no_grad():
            o = model(t)
        gt_train[rec['token']] = str(o.cpu().tolist())
    except Exception:
        continue
    n_high_train += 1
    spd = np.sqrt(cb[0]**2+cb[1]**2)
    rel = get_lane_heading(rec)
    lane_str = ''
    if rel is not None:
        if abs(rel) < 10: lane_str = f'Closest lane heading: STRAIGHT (rel_yaw={rel:+.1f} deg)\n'
        elif rel > 0: lane_str = f'Closest lane heading: LEFT (rel_yaw={rel:+.1f} deg)\n'
        else: lane_str = f'Closest lane heading: RIGHT (rel_yaw={rel:+.1f} deg)\n'
    can_str = f'Vehicle: vx={cb[0]:.2f} m/s, vy={cb[1]:.2f} m/s, yaw_rate={cb[5]:.2f} rad/s\n'
    if rel is not None and abs(rel) > 0.3:
        goal = 'LEFT' if rel > 0 else 'RIGHT'
    else:
        goal = 'FORWARD'
    h = f'Current speed: {spd:.2f} m/s\n{can_str}{lane_str}Mission Goal: {goal}\n'
    um = USER_TEMPLATE.format(hints=h)
    traj = 'Trajectory:[' + ','.join(f'({x:.2f},{y:.2f})' for x, y in pts[1:7]) + ']'
    item = {
        'id': rec['token'],
        'images': img_paths,
        'system': SYSTEM,
        'conversations': [
            {'from': 'human', 'value': um},
            {'from': 'gpt', 'value': traj},
        ],
    }
    out_train.append(item)
    n_train_done += 1
    if n_train_done % 100 == 0:
        print(f'Train done: {n_train_done}, high-speed: {n_high_train}', flush=True)

print(f'Total train: {len(out_train)}, high-speed: {n_high_train}', flush=True)

# Build val
print('Processing val split...', flush=True)
for rec in nusc.sample:
    if rec['token'] not in val_set: continue
    if not rec.get('next'): continue
    rec_next = nusc.get('sample', rec['next'])
    cb = get_ego_state(rec, rec_next)
    if cb is None: continue
    img_paths = []
    ok = True
    for cam in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']:
        sd = nusc.get('sample_data', rec['data'].get(cam))
        if not sd: ok = False; break
        full = os.path.join(dataroot, sd['filename'])
        if not os.path.exists(full): ok = False; break
        img_paths.append(sd['filename'])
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
        yaw0 = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        cos_y, sin_y = math.cos(-yaw0), math.sin(-yaw0)
        pts = []
        for x, y in fut[:7]:
            dx, dy = x-x0, y-y0
            pts.append((round(cos_y*dx - sin_y*dy, 2), round(sin_y*dx + cos_y*dy, 2)))
    except Exception: continue
    speed = np.linalg.norm(np.array(pts[-1]) - np.array(pts[0]))
    if speed < 0.5: continue
    n_high_val += 1
    traj = 'Trajectory:[' + ','.join(f'({x:.2f},{y:.2f})' for x, y in pts[1:7]) + ']'
    out_val.append({
        'id': rec['token'],
        'images': img_paths,
        'predict': 'Trajectory:' + traj[12:],
        'label': 'Trajectory:' + traj[12:],
    })

print(f'Total val: {len(out_val)}, high-speed: {n_high_val}', flush=True)

# Save
os.makedirs('/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data', exist_ok=True)
with open('/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/train_cot_motion.json', 'w') as f:
    json.dump(out_train, f)
with open('/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/val_cot_motion_single.json', 'w') as f:
    json.dump(out_val, f)
with open('/nfs/xujr/py/fsdrive_a100_run/MoVQGAN/gt_indices_sft.json', 'w') as f:
    json.dump({**gt_train, **gt_val}, f)

# Also fix dataset_info.json
info_path = '/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/data/dataset_info.json'
info = json.load(open(info_path))
info['train_cot_motion'] = {
    'file_name': 'train_cot_motion.json',
    'formatting': 'sharegpt',
    'columns': {'messages': 'conversations', 'images': 'images'}
}
info['val_cot_motion'] = {
    'file_name': 'val_cot_motion_single.json',
    'formatting': 'sharegpt',
    'columns': {'messages': 'conversations', 'images': 'images'}
}
json.dump(info, open(info_path, 'w'), indent=2)

print(f'Done: {len(out_train)} train, {len(out_val)} val, {len(gt_train)+len(gt_val)} tokens')
