# FSDrive Documentation

This directory contains documentation, reports, and notes for the FSDrive
project (NeurIPS 2025 spotlight paper, MIV-XJTU).

## Contents

| File | Description |
|---|---|
| [01-A40-training-report.md](01-A40-training-report.md) | A40/A100 server training results and honest assessment vs paper |
| [02-visualization-guide.md](02-visualization-guide.md) | Visualization color coding and interpretation guide |
| [03-system-state.md](03-system-state.md) | Current system state: data, models, checkpoints |
| [04-next-steps.md](04-next-steps.md) | Open questions and required next actions |

## Quick Reference

**L2@3s metrics (lower = better):**
- Paper: ~1.2 m
- Local 1×RTX 3090 ckpt-50 (LoRA, 1.2 epoch, single cam): 2.15 m median
- Server 2×A40 ckpt-100 (LoRA, 1.2 epoch, single cam): 6.53 m median
- Server 2×A40 ckpt-650 (LoRA, 8 epoch, single cam, overfit): 7.86 m median

**Key insight**: Training quality is bounded by data (344 mini samples vs 23K
trainval), not GPU. Hardware scale-up alone doesn't fix this.
