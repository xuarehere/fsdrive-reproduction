# v3 Results (LoRA rank 32, 8 epochs on mini)

## Configuration
- **Base model**: Qwen2-VL-2B-Instruct
- **Adapter**: LoRA (rank 32) on q/k/v/o + gate/up/down projections
- **Training**: 262 motion-rich samples from v1.0-mini, 8 epochs
- **Data**: real 6-camera with HD map lane heading

## L2 metrics on motion-rich val (n=48)

| 时刻 | L2 mean (m) | L2 median (m) |
|---|---|---|
| t = 0.5 s | 1.824 | 1.511 |
| t = 1.0 s | 3.796 | 3.317 |
| t = 2.0 s | 8.015 | 7.271 |
| t = 3.0 s | **12.439** | **11.381** |

## Other metrics

| Metric | Value |
|---|---|
| Heading diff mean | 3.74 deg |
| Heading diff median | **0.71 deg** ⬇️ (was 10.3 in v2, much better!) |
| GT speed range | 4.48 - 31.96 m (mean 19.21) |
| Pred speed range | 7.27 - 14.69 m (mean 9.60) |

## Comparison

| Version | LoRA rank | Lr | Epochs | L2@3s median | Heading median |
|---|---|---|---|---|---|
| v1 (val 344) | 32 | 5e-5 | 6 | 6.53 m | 1.0° |
| v2 (val 262) | 16 | 1e-4 | 4 | 9.15 m | 10.3° |
| **v3 (val 262)** | **32** | **2e-5** | **8** | **11.38 m** | **0.71°** ⬇️ |

## Analysis

Heading accuracy dramatically improved (10.3° → 0.71°), suggesting:
- Model is learning road geometry correctly
- Larger LoRA rank (32 vs 16) + lower lr (2e-5 vs 1e-4) + more epochs = better convergence

But L2 error got WORSE because:
- Speed predictions compressed to ~9-15 m range (vs GT 4-32 m)
- Model under-predicts speed on fast scenes, over-predicts on slow ones
- 262 samples insufficient to learn speed variance

## Conclusion

v3 is the best yet for heading direction (0.71°) but speed estimation needs more data. The fundamental limit is the mini dataset size (262 motion-rich samples). To reach paper-level L2@3s ~1.2m, need full v1.0-trainval (~23K samples) + full SFT (not LoRA) on 5xA100.

## Files

- `LLaMA-Factory/saves/qwen2_vl-2b/sft_mini_v3/checkpoint-950/` - LoRA adapter
- `LLaMA-Factory/results_v3.jsonl` - 50 inference results
- `vis_traj_v4/` - 20 visualizations (GT=green, Pred=red)
