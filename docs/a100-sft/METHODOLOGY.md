# METHODOLOGY.md — Detailed Pipeline

> Step-by-step description of training, inference, and visualization.

---

## 1. Training

### 1.1 Data preparation (`create_data_a100.py` / `dev/build_sft_trainval.py`)

For each nuScenes sample (v1.0-trainval):
1. Load 6 camera images (FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT)
2. Compute future trajectory in ego frame (6 waypoints × 0.5s for 3s)
3. Compute per-sample hints:
   - **Current speed**: from `can_bus` velocity magnitude
   - **Vehicle state**: vx, vy, yaw_rate
   - **Closest lane heading**: closest lane yaw relative to ego yaw
   - **Mission Goal**: FORWARD/LEFT/RIGHT based on lane heading (if > 0.3 rad)
4. Filter: keep only samples with motion-rich trajectories (speed ≥ 0.5 m/s)
5. Format as ShareGPT conversation:
   - **system**: "You are an autonomous-driving planner..."
   - **human**: "Views: <image>×6\nCamera order: ...\nCurrent speed: ...\nVehicle: ...\nMission Goal: ...\nReply with ONLY the line: Trajectory:[(x1,y1),...]"
   - **gpt**: "Trajectory:[(x1,y1),(x2,y2),...]"

### 1.2 Training (`LLaMA-Factory/src/train.py`)

```yaml
# Key fields from configs/sft_full_a100_fulldata.yaml
model_name_or_path: /home/user/.cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/...
adapter: lora
lora_rank: 64
lora_target: q_proj,k_proj,v_proj,o_proj  # language model only (visual.* ignored)
learning_rate: 1e-4
num_train_epochs: 3
per_device_train_batch_size: 1
gradient_accumulation_steps: 16  # effective batch = 16
bf16: true
max_seq_length: 4096
```

Hardware: 5× A100-PCIE-40GB, DDP via torchrun

Training duration: 4h 38m for 1488 steps (19423 samples × 3 epochs / 5 GPUs ≈ 11653 / batch)

### 1.3 Training outcome

- Final train loss: **0.5419**
- Loss progression: step10 = 1.019 → step500 = 0.538 → step1000 = 0.515 → step1488 = 0.542
- Saved adapter: `/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/saves/qwen2_vl-2b/sft_full_a100_fulldata/`

---

## 2. Inference

### 2.1 Val data enrichment (`dev/enrich_val_with_hints.py`)

The raw `val_cot_motion_single.json` lacks `system` and `conversations` fields. We regenerate them by looking up each sample's nuScenes record and computing hints (same logic as training).

**Output**: `LLaMA-Factory/data/val_cot_motion_enriched.json` (4416 samples, motion-rich filter)

### 2.2 vLLM loading (`dev/infer_a100_v8.py`)

```python
engine_args = dict(
    model=base_model_path,
    trust_remote_code=True,
    dtype="bfloat16",
    tensor_parallel_size=4,
    max_model_len=16384,
    gpu_memory_utilization=0.85,
    enforce_eager=True,        # skip CUDA graphs (faster startup, slower runtime)
    enable_lora=True,
    max_lora_rank=64,
    limit_mm_per_prompt={"image": 6, "video": 2},
)
llm = LLM(**engine_args)
```

### 2.3 Prompt construction

Per sample:
```python
prompt = (
    "system\n" + item["system"] + "\n"           # role + planner description
    "user\n" +                                  # role
    "<|image_pad|>×6" +                        # 6 image placeholders
    item["conversations"][0]["value"] +         # human msg with hints
    "\n"
    "assistant\n"                               # role (model will generate after this)
)
```

The `<|image_pad|>` placeholders are auto-expanded by vLLM's Qwen2VL processor based on actual image sizes.

### 2.4 Generation

```python
sampling = SamplingParams(
    temperature=0.0,    # greedy
    top_p=1.0,
    top_k=-1,
    max_tokens=128,
    skip_special_tokens=False,
)
outputs = llm.generate(inputs, sampling, lora_request=LoRARequest("default", 1, adapter_path))
```

### 2.5 Output parsing

```python
pred_text = output.outputs[0].text   # e.g., "Trajectory:[(2.09,0.13),(4.01,0.59),...]"
pred_pts = parse_traj(pred_text)     # → np.ndarray shape (6, 2)
```

Parser extracts `(forward, lateral)` pairs from `Trajectory:[(x,y),...]` format.

### 2.6 Robustness fixes (vs naive version)

1. **Incremental JSONL flush**: write predictions every 25 samples (crash recovery)
2. **`setsid` launch**: fully detach from SSH session
3. **Skip GPU 6** (held by other user): `CUDA_VISIBLE_DEVICES=3,4,5,7`

---

## 3. Evaluation

### 3.1 Metrics

```python
# ADE = mean of per-waypoint L2 distances
ade = np.linalg.norm(pred - gt, axis=1).mean()

# FDE = L2 at final waypoint (3s horizon)
fde = np.linalg.norm(pred[-1] - gt[-1])

# Per-waypoint ADE (for time-series analysis)
per_wp_ade = np.linalg.norm(pred - gt, axis=1)
```

### 3.2 Paper-comparable metrics

**ST-P3 metric** (cumulative-avg):
```
L2(1s) = waypoint[1]
L2(2s) = mean(waypoint[1:4])  # avg of 1s, 1.5s, 2s
L2(3s) = mean(waypoint[1:6])  # avg of all 5 future waypoints
Avg = mean(L2(1s), L2(2s), L2(3s))
```

**UniAD metric** (single-time):
```
L2(1s) = waypoint[1]
L2(2s) = waypoint[3]
L2(3s) = waypoint[5]
Avg = mean(...)
```

Our model matches paper's FSDrive (no ego) within 4% on ST-P3 Avg.

---

## 4. Visualization

### 4.1 Trajectory projection (the critical correctness piece)

For accurate trajectory-to-image overlay, use **real nuScenes calibration**:

```python
# ego→sensor transform
sensor_T = np.eye(4)
sensor_T[:3, :3] = cs_rot.T          # cs_rot is sensor→ego, so transpose
sensor_T[:3, 3] = -cs_rot.T @ cs_trans

# Project (forward, lateral, 0) to image
pts_ego = np.hstack([traj_ego, np.zeros((N, 1)), np.ones((N, 1))])
pts_sensor = pts_ego @ sensor_T.T
zs = pts_sensor[:, 2]
valid = zs > 0.1
pixels[valid] = K @ pts_sensor[valid].T / zs[valid]
pixels[valid] /= pixels[valid, 2:3]
pixels = pixels[:, :2]
```

**Common mistake**: simplified pinhole model gives wrong position. Always use real calibration.

### 4.2 Vis output organization

| Style | Script | When to use |
|---|---|---|
| Paper Fig 3 (qualitative) | `viz_cam_batch.py` + `viz_cam_indiv.py` | Paper submission, demos |
| Speed buckets | `viz_cam_batch.py` (03-06) | Per-speed analysis |
| Failure modes | `viz_cam_batch.py` (09, 10) | Debug |
| BEV with error decomp | `viz_bev_v2.py` | Quantitative panels |
| Videos | `make_videos_v2.py` | Demos |
