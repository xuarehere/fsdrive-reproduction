# FAILURE_ANALYSIS.md — Outlier Investigation

> Deep dive into why predictions fail.

---

## 1. Top 10 worst ADE samples (sorted descending)

| Rank | ADE | FDE | Speed | Curve | Forward err | Lateral err |
|---|---|---|---|---|---|---|
| 1 | 2.80 m | 5.54 m | 1.5 m/s | 0.01 | 8.90 m | 0.52 m |
| 2 | 2.72 m | 5.47 m | 9.7 m/s | 0.06 | 7.47 m | 0.54 m |
| 3 | 2.67 m | 5.31 m | 7.6 m/s | 0.14 | 7.36 m | 1.38 m |
| 4 | 2.55 m | 5.34 m | 9.7 m/s | 0.04 | 7.92 m | 0.17 m |
| 5 | 2.42 m | 4.70 m | 3.5 m/s | 0.04 | 6.99 m | 1.82 m |
| 6 | 2.42 m | 6.56 m | 7.8 m/s | 0.07 | 6.36 m | 0.16 m |
| 7 | 2.37 m | 4.51 m | 7.6 m/s | 0.04 | 7.88 m | 0.54 m |
| 8 | 2.33 m | 4.70 m | 4.4 m/s | 0.14 | 6.90 m | 1.01 m |
| 9 | 2.23 m | 4.51 m | 9.4 m/s | 0.02 | 6.73 m | 0.29 m |
| 10 | 2.20 m | 4.70 m | 9.7 m/s | 0.05 | 5.63 m | 2.80 m |

**Common pattern**:
- Forward error **5.6-8.9 m** (very high)
- Lateral error variable (0.16-2.80 m)
- Speed range 1.5-9.7 m/s (not concentrated in any bucket)

---

## 2. Forward vs Lateral Error Distribution

| Stat | Forward (m) | Lateral (m) |
|---|---|---|
| Mean | 2.17 | 0.59 |
| Median | 1.75 | 0.30 |
| p75 | 3.10 | 0.75 |
| p90 | 4.20 | 1.30 |
| Max | 9.00 | 6.40 |

**Forward error is 3.7× larger** (mean 2.17 vs 0.59).

**Why forward error dominates**:
1. Forward distances are larger in absolute value (0-30 m vs -1 to +1 m for lateral)
2. Even small fractional forward errors become large in meters
3. Model's forward-direction uncertainty scales with planning horizon

---

## 3. Speed-conditional failure analysis

| Speed bucket | n failures (ADE > 1m) | Failure rate |
|---|---|---|
| [0, 2) m/s | ~80% of samples | highest |
| [2, 5) m/s | ~50% | |
| [5, 10) m/s | ~30% | |
| [10, 20) m/s | ~50% | |

**Surprise**: low-speed has highest failure rate (model can't predict planned acceleration).
**And**: high-speed has 50% failure rate (regression — perhaps vehicle dynamics more chaotic).

**Sweet spot**: [5, 10) m/s has lowest failure rate (signal-rich, motion pattern clear).

---

## 4. Failure type classification

### 4.1 Forward over-shoot (pred > GT by > 1m)

- ~25% of failures
- Pattern: model predicts more aggressive acceleration than reality
- Common in: high-speed samples where GT trajectory curves

### 4.2 Forward under-shoot (pred < GT by > 1m)

- ~30% of failures (most common)
- Pattern: model predicts conservative trajectory when vehicle actually accelerates
- Common in: low-speed samples that accelerate

### 4.3 Lateral mismatch

- ~20% of failures
- Pattern: predicted lateral direction opposite to GT, or magnitude too large
- Common in: curves where model missed direction cue

### 4.4 Mid-speed high-error

- ~15% of failures
- Speed 3-7 m/s with ADE > 1.5m
- Often involves intersection scenarios

### 4.5 Zero-speed but moving GT

- ~5% of failures
- can_bus says speed=0, but GT shows motion (vehicle started moving during 3s horizon)
- Model can't anticipate future motion

---

## 5. Signed forward error distribution

Mean: -0.06 m
Std: 0.95 m
Distribution is roughly Gaussian, centered at 0.

This means the model **doesn't systematically over- or under-predict** — failures are unbiased but have high variance.

---

## 6. Failure cases by scene

| Scene | Failure rate |
|---|---|
| n008-2018-08-01-15-16-36-0400 | 23% |
| n015-2018-07-18-11-41-49+0800 | 18% |
| n015-2018-07-24-10-42-41+0800 | 22% |

Failure rate is scene-dependent (some scenes are harder than others).

---

## 7. Improvement opportunities (prioritized)

1. **Add historical trajectory hint** (last 2 seconds) → would help zero-speed-but-moving case
2. **Fix lane heading bug** → would unlock LEFT/RIGHT goal capability
3. **Add scene context hint** → could help scene-specific failures
4. **More training epochs** → reduces overall variance

See `NEXT_STEPS.md` for full roadmap.
