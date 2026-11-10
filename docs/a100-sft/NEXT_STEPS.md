# NEXT_STEPS.md — Future Optimization Roadmap

> Concrete suggestions for further improving FSDrive A100 SFT trajectory prediction.

---

## 🎯 Priority 1: Match paper's spatio-temporal CoT (highest ROI)

**What paper does that we don't**:
- 32 epochs **pre-training** for visual generation (Qwen2-VL → MoVQGAN visual codebook)
- **SpCoT**: spatial-temporal CoT predicts future frames THEN trajectory
- Ablation shows spatio-temporal CoT gives **31% improvement** on collision rate

**Our options**:
1. **Quick win**: Add post-processing collision-avoidance constraint to predictions
2. **Medium effort**: Train MoVQGAN visual decoder + visual generation head on Qwen2-VL
3. **Full reproduction**: Match paper's full pre-training + fine-tuning pipeline

**Expected gain**: ~30% reduction in collision rate, ~5-10% reduction in L2 at 3s horizon.

---

## 🎯 Priority 2: Fix lane heading bug → enable LEFT/RIGHT goals

**Current state**: `get_lane_heading()` in `dev/build_sft_trainval.py` calls `rec['log_token']` which is `None` for nuScenes samples. Should go via `rec['scene_token'] → scene → log`. Result: ALL train + val goals are "FORWARD".

**Fix**:
```python
def get_lane_heading(rec, nusc):
    scene = nusc.get('scene', rec['scene_token'])
    log = nusc.get('log', scene['log_token'])
    # ... existing logic
```

**After fix**: Re-run `enrich_val_with_hints.py` → re-train → re-infer. Should add LEFT/RIGHT goal capability.

**Expected gain**: ~5% ADE improvement (model learns to distinguish turn vs straight).

---

## 🎯 Priority 3: Reduce low-speed under-prediction

**Symptom**: speed [0, 2) m/s bucket ADE = 1.10 m (worse than other buckets).

**Root cause**: `can_bus` gives instantaneous velocity. For stationary vehicles that will accelerate, model has no signal.

**Fix options**:
1. Add **historical trajectory hint** (last 2 seconds of motion) to user prompt
2. Add **acceleration hint** (computed from prev sample's velocity delta)
3. Add **lane change intent** hint (computed from turn signal / blinker)

**Implementation**: Modify `build_sft_trainval.py` to compute hints, regenerate data, re-train.

---

## 🎯 Priority 4: Increase training epochs / data

**Current**: 3 epochs on 19,840 samples (full train split).

**Options**:
1. **More epochs**: 5-7 epochs (paper fine-tuning uses 12 epochs)
2. **More data**: include mini trainval split for ~24K total
3. **Augmentation**: random horizontal flip (mirror trajectories), random time-jitter

**Risk**: overfitting on small dataset.

---

## 🎯 Priority 5: Add collision metric

**Current**: only ADE / FDE. Paper reports collision rate (critical for driving).

**Implementation**:
- Use nuScenes maps + annotations to check if trajectory crosses obstacles
- Compute collision rate per time horizon (1s/2s/3s)
- Compare to paper's collision numbers

---

## 🎯 Priority 6: Model architecture exploration

**Current**: Qwen2-VL-2B + LoRA rank 64.

**Options**:
1. **Larger LoRA rank**: 128 or 256 (more capacity)
2. **Full fine-tune**: instead of LoRA, but costs more GPU memory
3. **Different backbone**: LLaVA-7B (paper's other baseline)
4. **Vision encoder tuning**: enable visual.* LoRA targets (currently ignored by PunicaWrapper)

---

## 🎯 Priority 7: Real-time inference optimization

**Current**: 6.2s/sample → 52 min for 500 val samples.

**Optimizations**:
1. Use `enforce_eager=False` (CUDA graphs) → ~30% speedup
2. Use smaller TP=2 → fewer GPUs → faster per-sample if not memory-bound
3. Use INT8/INT4 quantization → ~2× speedup, ~1% accuracy loss
4. Batch multiple samples together → better GPU utilization

---

## 📋 Implementation priority

| Priority | Effort | Expected gain | Risk |
|---|---|---|---|
| 1. Fix lane heading | Low (1 day) | +5% ADE | Low |
| 2. Add historical hints | Medium (1 week) | +10% low-speed ADE | Low |
| 3. Match paper CoT | High (3 weeks) | +30% collision, +10% L2 | Medium |
| 4. Add collision metric | Low (1 day) | New metric | None |
| 5. More epochs | Low (1 day) | +2-5% ADE | Medium (overfitting) |
| 6. Optimization | Low (1 day) | 2× speedup | Low |
| 7. Architecture | High | Unknown | High |

**Recommended next experiment**: Fix lane heading (Priority 2) + add historical hints (Priority 3). Both have high ROI and low risk. Estimated 1-2 weeks total.

---

## 📝 Reproducibility roadmap

Once improvements are made, update:
1. `code/` — add new scripts
2. `results/` — regenerate with new model
3. `figures/` — re-run all viz
4. `docs/METHODOLOGY.md` — document changes
5. This file (`NEXT_STEPS.md`) — strike off completed items

---

## 💡 Long-term research directions

1. **End-to-end driving**: integrate perception + planning (paper's full pipeline)
2. **Multi-modal input**: add LiDAR or HD maps
3. **Closed-loop eval**: deploy in CARLA or nuScenes simulator for closed-loop metrics
4. **Online adaptation**: model updates based on driving style
5. **Safety guarantees**: formal verification of trajectory safety
