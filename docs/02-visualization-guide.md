# Visualization Guide

## Trajectory Color Code

In all FSDrive trajectory visualizations (`vis_traj/*.jpg`, `vis_traj_a40/*.jpg`):

| Element | Color | Meaning |
|---|---|---|
| **GT line** | 🟢 **Green** (RGB 51,255,51) | Ground Truth — actual trajectory the ego vehicle followed in nuScenes |
| **Pred line** | 🔴 **Red** (RGB 255,51,51) | Prediction — trajectory the model generated |
| **Numbered dots (1-6)** | green / red | The 6 waypoints at t=0.5, 1.0, 1.5, 2.0, 2.5, 3.0 seconds |
| **Origin** | (0, 0) | Current ego position (where the trajectory starts) |
| **X axis (right)** | horizontal | Perpendicular to vehicle heading, right positive |
| **Y axis (forward)** | vertical | Along vehicle heading, forward positive |

## Header text

```
token=...                  # sample token (first 12 chars)
Endpoint L2: 1.19 m        # L2 distance between GT and Pred at 6th (final) waypoint
GT speed: 17.3 m           # |GT[6] - GT[0]| = total speed
Pred speed: 18.6 m         # |Pred[6] - Pred[0]|
```

## How to read the BEV inset

- **Red and green overlap** = model matches GT
- **Red diverges from green** = model error
- **Endpoint L2 (median)**: 1.2 m (paper) vs 2.15 m (best local) vs 6-8 m (server LoRA)

## How to generate

```bash
# On server
python3 /tmp/simple_vis2.py \
  --gt-json /workspace/FSDrive/LLaMA-Factory/data/val_cot_motion_single.json \
  --results /workspace/FSDrive/LLaMA-Factory/results.jsonl \
  --output /workspace/FSDrive/vis_traj --limit 50
```

Each image: 1600×600 px with CAM_FRONT front-view (left) and BEV (right).
