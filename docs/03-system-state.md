# System State

## Hardware

### Local (1×RTX 3090)
- 24 GB VRAM
- Used for: data build, inference, base LoRA training
- Best result: ckpt-50 (LoRA, 1.2 epoch, 600 samples from trainval) → L2@3s median 2.15 m

### Server (2×A40 + 5×A100 + 8×V100)
- 92 GB / 200 GB / 256 GB
- A100s occupied by other users' vLLM workers
- A40s used for: LoRA training on 344 mini samples
- Best result: ckpt-100 (1.2 epoch) → L2@3s median 6.53 m (worse than local due to overfit/data)

## Data

### Available
- nuScenes-mini (404 samples, 6 cameras) — full mini at `/home/hdd4t/xujr/datasets/nuScenes-mini/`
- v1.0-trainval cached val (6019 samples, 1 camera) — `create_data/cached_nuscenes_info.pkl`
- MoVQGAN visual tokens (344 train + 262 val from mini)

### Missing
- Real 6-camera trainval data (would need nuScenes.org auth + ~150 GB download)
- HD map expansion files (would need nuScenes.org auth)
- Qwen2-VL-7B checkpoints (currently using 2B)

## Models

### Local
- Qwen2-VL-2B-Instruct: `hf_cache/hub/models--Qwen--Qwen2-VL-2B-Instruct/`
- MoVQGAN-270M: `MoVQGAN/`
- LLaMA-Factory best ckpt: `LLaMA-Factory/saves/qwen2_vl-2b/sft_lora_mini6cam/checkpoint-500`

### Server
- A40 LoRA ckpt: `/nfs/xujr/py/fsdrive_a100_run/LLaMA-Factory/saves/qwen2_vl-2b/sft_lora_long/`
- Qwen2-VL-2B-Instruct: `~/.cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/`
