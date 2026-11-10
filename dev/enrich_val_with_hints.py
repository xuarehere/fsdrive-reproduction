"""Enrich val_cot_motion_single.json with hints matching training data format.

Reads val samples (which only have id/images/predict/label), looks up the
nuScenes trainval record by image path, computes can_bus/goal/lane hints
with the SAME logic as dev/build_sft_trainval.py, and writes a new json with
`system` and `conversations` fields. The original predict/label are preserved.

This is needed because inference was passing the model a prompt without
hints (no Current speed, no Vehicle state, no Mission Goal), while training
always included those. That mismatch caused mode collapse.
"""
import os, sys, json, math, re
import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from tqdm import tqdm

DATAROOT = '<NUSCENES_ROOT>'
# Paths come from dev/env.sh (see dev/WORKFLOW.md §2) so the same script runs on
# 183 (debug) and 107 (batch) without editing.
import os as _os
_ROOT = _os.environ.get('FSDRIVE_ROOT', '<REPO>')
SINGLE = _os.environ.get('FSDRIVE_VAL_SINGLE', f'{_ROOT}/data/val_cot_motion_single.json')
OUT = _os.environ.get('FSDRIVE_VAL_ENRICHED', f'{_ROOT}/data/val_cot_motion_enriched.json')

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


def get_ego_state(nusc, r0, r1):
    try:
        s0 = nusc.get('sample_data', r0['data']['CAM_FRONT'])
        s1 = nusc.get('sample_data', r1['data']['CAM_FRONT'])
        e0 = nusc.get('ego_pose', s0['ego_pose_token'])
        e1 = nusc.get('ego_pose', s1['ego_pose_token'])
        x0, y0, _ = e0['translation']; x1, y1, _ = e1['translation']
        dt = (s1['timestamp']-s0['timestamp'])/1e6
        if dt <= 0: return None
        vx, vy = (x1-x0)/dt, (y1-y0)/dt
        q = e0['rotation']; q1 = e1['rotation']
        yaw0 = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        yaw1 = math.atan2(2*(q1[0]*q1[3]+q1[1]*q1[2]), 1-2*(q1[2]**2+q1[3]**2))
        return [vx, vy, 0, 0, yaw0, (yaw1-yaw0)/dt, 0,0,0,0,0,0,0,0,0,0,0,0]
    except Exception:
        return None


def get_lane_heading(nusc, rec):
    try:
        sd = nusc.get('sample_data', rec['data']['CAM_FRONT'])
        ep = nusc.get('ego_pose', sd['ego_pose_token'])
        x0, y0, _ = ep['translation']; q = ep['rotation']
        ego_yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]*q[2]+q[3]*q[3]))
        log = nusc.get('log', rec['log_token'])
        nusc_map = NuScenesMap(dataroot=DATAROOT, map_name=log['location'])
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
            except Exception:
                continue
        if best_yaw is None: return None
        rel = (best_yaw - ego_yaw + math.pi) % (2*math.pi) - math.pi
        return float(np.degrees(rel))
    except Exception:
        return None


def main():
    print('Loading NuScenes trainval...', flush=True)
    nusc = NuScenes(version='v1.0-trainval', dataroot=DATAROOT, verbose=False)
    print(f'samples: {len(nusc.sample)}', flush=True)

    # Build index: filename (relative) -> sample token
    print('Indexing sample_data by filename...', flush=True)
    fname_to_token = {}
    for sd in nusc.sample_data:
        fname_to_token[sd['filename']] = sd['sample_token']

    single = json.load(open(SINGLE))
    print(f'Loaded {len(single)} val samples', flush=True)

    enriched = []
    n_have_cb = 0; n_have_lane = 0; n_no_match = 0
    for item in tqdm(single, desc='enrich'):
        # Find sample token via first image
        first_img = item['images'][0]
        # Strip leading dataroot if present
        rel = first_img.replace(DATAROOT + '/', '').replace('<NUSCENES_ROOT>/', '')
        if rel not in fname_to_token:
            n_no_match += 1
            continue
        token = fname_to_token[rel]
        rec = nusc.get('sample', token)
        if not rec.get('next'):
            continue
        rec_next = nusc.get('sample', rec['next'])
        cb = get_ego_state(nusc, rec, rec_next)
        if cb is None:
            continue
        n_have_cb += 1
        rel_yaw = get_lane_heading(nusc, rec)
        if rel_yaw is not None:
            n_have_lane += 1

        spd = float(np.sqrt(cb[0]**2 + cb[1]**2))
        lane_str = ''
        if rel_yaw is not None:
            if abs(rel_yaw) < 10: lane_str = f'Closest lane heading: STRAIGHT (rel_yaw={rel_yaw:+.1f} deg)\n'
            elif rel_yaw > 0: lane_str = f'Closest lane heading: LEFT (rel_yaw={rel_yaw:+.1f} deg)\n'
            else: lane_str = f'Closest lane heading: RIGHT (rel_yaw={rel_yaw:+.1f} deg)\n'
        can_str = f'Vehicle: vx={cb[0]:.2f} m/s, vy={cb[1]:.2f} m/s, yaw_rate={cb[5]:.2f} rad/s\n'
        if rel_yaw is not None and abs(rel_yaw) > 0.3:
            goal = 'LEFT' if rel_yaw > 0 else 'RIGHT'
        else:
            goal = 'FORWARD'
        h = f'Current speed: {spd:.2f} m/s\n{can_str}{lane_str}Mission Goal: {goal}\n'
        um = USER_TEMPLATE.format(hints=h)
        traj = item.get('predict') or item.get('label') or ''
        e = {
            'id': item['id'],
            'images': item['images'],
            'predict': item.get('predict', ''),
            'label': item.get('label', ''),
            'system': SYSTEM,
            'conversations': [
                {'from': 'human', 'value': um},
                {'from': 'gpt', 'value': traj},
            ],
            # debug fields
            'debug_token': token,
            'debug_speed': spd,
            'debug_goal': goal,
            'debug_rel_yaw': rel_yaw,
        }
        enriched.append(e)

    print(f'Enriched: {len(enriched)} ({n_have_cb} have cb, {n_have_lane} have lane, {n_no_match} no-match)',
          flush=True)
    with open(OUT, 'w') as f:
        json.dump(enriched, f)
    print(f'Wrote {OUT}', flush=True)


if __name__ == '__main__':
    main()