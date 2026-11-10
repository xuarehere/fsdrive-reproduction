"""Build SFT data from v1.0-mini for quick training."""
import os, json, re, pickle, numpy as np
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
from nuscenes.nuscenes import NuScenes
import torch
import math
import sys
sys.path.insert(0, '/workspace/FSDrive/MoVQGAN')
from movqgan import get_movqgan_model

dataroot = '/workspace/FSDrive/nuScenes-mini'
print('Loading NuScenes-mini...', flush=True)
nusc = NuScenes(version='v1.0-mini', dataroot=dataroot, verbose=True)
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
    except: return None

CAM_ORDER = ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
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

print('Processing samples...', flush=True)
out_train = []
gt_train = {}
out_val = []
gt_val = {}

for i, rec in enumerate(tqdm(nusc.sample, desc='build')):
    if not rec['next']: continue
    rec_next = nusc.get('sample', rec['next'])
    cb = get_ego_state(rec, rec_next)
    if cb is None: continue
    img_paths = []
    ok = True
    for cam in CAM_ORDER:
        sd = nusc.get('sample_data', rec['data'].get(cam))
        if not sd: ok = False; break
        rel = sd['filename']
        full = os.path.join(dataroot, rel)
        if not os.path.exists(full): ok = False; break
        img_paths.append(rel)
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
    except: continue
    speed = np.linalg.norm(np.array(pts[-1]) - np.array(pts[0]))
    if speed < 0.5: continue
    try:
        sd = nusc.get('sample_data', rec['data']['CAM_FRONT'])
        img = Image.open(os.path.join(dataroot, sd['filename'])).convert('RGB')
        t = prep(img).unsqueeze(0).to('cuda')
        with torch.no_grad():
            o = model(t)
        gt_train[rec['token']] = str(o.cpu().tolist())
    except: continue
    spd = np.sqrt(cb[0]**2+cb[1]**2)
    h = f'Current speed: {spd:.2f} m/s\nVehicle: vx={cb[0]:.2f} m/s, vy={cb[1]:.2f} m/s, yaw_rate={cb[5]:.2f} rad/s\nMission Goal: FORWARD\n'
    um = USER_TEMPLATE.format(hints=h)
    traj = 'Trajectory:[' + ','.join(f'({x:.2f},{y:.2f})' for x, y in pts[1:7]) + ']'
    out_train.append({
        'id': rec['token'],
        'images': img_paths,
        'system': SYSTEM,
        'conversations': [{'from':'human','value':um},{'from':'gpt','value':traj}],
    })

# Build val (motion-rich)
print('Building val...', flush=True)
val_set = set(json.load(open("/tmp/val_tokens.json")))
for rec_token in val_set:
    found = False
    for rec in nusc.sample:
        if rec['token'] != rec_token: continue
        rec_next = nusc.get('sample', rec['next']) if rec.get('next') else None
        if not rec_next: continue
        cb = get_ego_state(rec, rec_next)
        if cb is None: continue
        ip = []
        ok = True
        for cam in CAM_ORDER:
            sd = nusc.get('sample_data', rec['data'].get(cam))
            if not sd: ok = False; break
            rel = sd['filename']
            full = os.path.join(dataroot, rel)
            if not os.path.exists(full): ok = False; break
            ip.append(rel)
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
        except: continue
        speed = np.linalg.norm(np.array(pts[-1]) - np.array(pts[0]))
        if speed < 0.5: continue
        traj = 'Trajectory:[' + ','.join(f'({x:.2f},{y:.2f})' for x, y in pts[1:7]) + ']'
        out_val.append({
            'id': rec_token,
            'images': ip,
            'predict': 'Trajectory:' + traj[12:],
            'label': 'Trajectory:' + traj[12:],
        })
        try:
            sd = nusc.get('sample_data', rec['data']['CAM_FRONT'])
            img = Image.open(os.path.join(dataroot, sd['filename'])).convert('RGB')
            t = prep(img).unsqueeze(0).to('cuda')
            with torch.no_grad():
                o = model(t)
            gt_val[rec_token] = str(o.cpu().tolist())
        except: pass
        found = True
        break
    if not found: continue

os.makedirs('/workspace/FSDrive/LLaMA-Factory/data', exist_ok=True)
with open('/workspace/FSDrive/LLaMA-Factory/data/train_cot_motion.json', 'w') as f:
    json.dump(out_train, f)
print(f'Wrote {len(out_train)} train (mini)', flush=True)
with open('/workspace/FSDrive/LLaMA-Factory/data/val_cot_motion.json', 'w') as f:
    json.dump(out_val, f)
with open('/workspace/FSDrive/LLaMA-Factory/data/val_cot_motion_single.json', 'w') as f:
    json.dump(out_val, f)
print(f'Wrote {len(out_val)} val (mini)', flush=True)
with open('/workspace/FSDrive/MoVQGAN/gt_indices_sft.json', 'w') as f:
    json.dump({**gt_train, **gt_val}, f)
print(f'Wrote {len(gt_train)+len(gt_val)} visual tokens', flush=True)

# Update dataset_info.json
info_path = '/workspace/FSDrive/LLaMA-Factory/data/dataset_info.json'
info = json.load(open(info_path))
info['train_cot_motion'] = {
    'file_name': 'train_cot_motion.json',
    'formatting': 'sharegpt',
    'columns': {'messages': 'conversations', 'images': 'images'}
}
info['val_cot_motion'] = {
    'file_name': 'val_cot_motion.json',
    'formatting': 'sharegpt',
    'columns': {'messages': 'conversations', 'images': 'images'}
}
json.dump(info, open(info_path, 'w'), indent=2)
print('Updated dataset_info.json')
