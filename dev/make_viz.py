"""Generate visualizations using qwen_pretrain env's matplotlib."""
import json, os, sys, re, numpy as np

# Parse like in infer_a100_full
def parse_traj(s):
    if s is None: return None
    last = s.rfind("Trajectory:")
    if last < 0: return None
    body = s[last + len("Trajectory:"):].lstrip()
    if body.startswith("["):
        depth = 0; end = -1
        for i, c in enumerate(body):
            if c == "[": depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0: end = i; break
        if end > 0: body = body[1:end]
    else:
        body = body.split("\n")[0]
    nums = re.findall(r"-?\d+(?:\.\d+)?", body)
    if len(nums) < 12: return None
    return np.array([(float(nums[2 * i]), float(nums[2 * i + 1])) for i in range(6)], dtype=np.float32)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

JSONL = '/nfs/xujr/py/fsdrive_a100_run/results_a100_full.jsonl'
METRICS = '/nfs/xujr/py/fsdrive_a100_run/results_a100_full.metrics.json'
OUT_DIR = '/nfs/xujr/py/fsdrive_a100_run/results_viz'
os.makedirs(OUT_DIR, exist_ok=True)

# Load predictions
preds, gts, ids = [], [], []
with open(JSONL) as f:
    for line in f:
        d = json.loads(line)
        preds.append(parse_traj(d["predict"]))
        gts.append(parse_traj(d["label"]))
        ids.append(d["id"])

print(f"loaded {len(preds)} samples; pred_parsed={sum(1 for p in preds if p is not None)}")

# Load metrics
with open(METRICS) as f:
    metrics = json.load(f)

# ============== FIG 1: Trajectory overlays ==============
# Pick samples with most diverse predictions (different by ADE)
ade_pairs = []
for i in range(len(preds)):
    if preds[i] is None or gts[i] is None: continue
    d = np.linalg.norm(preds[i] - gts[i], axis=1).mean()
    ade_pairs.append((i, d))
ade_pairs.sort(key=lambda x: x[1])
# 4 best + 4 worst
sample_idx = [p[0] for p in ade_pairs[:4]] + [p[0] for p in ade_pairs[-4:]]

fig = plt.figure(figsize=(16, 9))
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.32, wspace=0.32)
for k, i in enumerate(sample_idx):
    r, c = k // 4, k % 4
    ax = fig.add_subplot(gs[r, c])
    p = preds[i]; g = gts[i]
    if g is not None:
        ax.plot(g[:, 0], g[:, 1], "g-o", label="GT", lw=2.5, ms=6)
    if p is not None:
        ax.plot(p[:, 0], p[:, 1], "r--^", label="Pred", lw=2.5, ms=6)
    # endpoint markers
    if g is not None: ax.scatter([g[-1, 0]], [g[-1, 1]], c="g", s=80, marker="*", zorder=5)
    if p is not None: ax.scatter([p[-1, 0]], [p[-1, 1]], c="r", s=80, marker="*", zorder=5)
    ade = np.linalg.norm(p - g, axis=1).mean() if (p is not None and g is not None) else float("nan")
    rank = "best" if k < 4 else "worst"
    ax.set_title(f"#{rank} #{k%4+1}: id={ids[i][:8]}\nADE={ade:.2f} m", fontsize=10)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    if k == 0: ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3); ax.set_aspect("equal")
fig.suptitle("Trajectory predictions vs ground truth\n(Qwen2-VL-2B + LoRA, full A100 SFT, 500 val samples)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "trajectories.png"), dpi=120, bbox_inches="tight")
plt.close()
print(f"wrote {OUT_DIR}/trajectories.png")

# ============== FIG 2: Metrics bar ==============
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

times = [0.5 * (i + 1) for i in range(6)]
axes[0].bar(times, metrics["per_wp_ade"], width=0.35, color="#3b82f6")
axes[0].set_xlabel("time ahead (s)", fontsize=11)
axes[0].set_ylabel("displacement error (m)", fontsize=11)
axes[0].set_title(f"Per-waypoint ADE\n(overall ADE = {metrics['ade']:.2f} m, FDE = {metrics['fde']:.2f} m)", fontsize=12)
axes[0].grid(True, alpha=0.3)
for i, v in enumerate(metrics["per_wp_ade"]):
    axes[0].text(times[i], v + 0.05, f"{v:.2f}", ha="center", fontsize=9)

labels = ["ADE", "FDE"]
vals = [metrics["ade"], metrics["fde"]]
bars = axes[1].bar(labels, vals, color=["#3b82f6", "#ef4444"], width=0.5)
for bar, v in zip(bars, vals):
    axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")
axes[1].set_ylabel("displacement error (m)", fontsize=11)
axes[1].set_ylim(0, max(vals) * 1.15)
axes[1].set_title("Overall ADE vs FDE (500 val samples)", fontsize=12)
axes[1].grid(True, alpha=0.3, axis="y")

fig.suptitle("Trajectory error metrics on validation set", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "metrics.png"), dpi=120, bbox_inches="tight")
plt.close()
print(f"wrote {OUT_DIR}/metrics.png")

# ============== FIG 3: ADE distribution histogram ==============
ades = []
for i in range(len(preds)):
    if preds[i] is None or gts[i] is None: continue
    d = np.linalg.norm(preds[i] - gts[i], axis=1).mean()
    ades.append(d)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].hist(ades, bins=40, color="#3b82f6", edgecolor="white")
ax[0].axvline(np.mean(ades), color="red", linestyle="--", label=f"mean={np.mean(ades):.2f} m")
ax[0].axvline(np.median(ades), color="green", linestyle="--", label=f"median={np.median(ades):.2f} m")
ax[0].set_xlabel("ADE (m)"); ax[0].set_ylabel("# samples")
ax[0].set_title("ADE distribution across 500 val samples")
ax[0].legend()
ax[0].grid(True, alpha=0.3)

# Per-timestep error spread
per_wp = {f"t+{(i+1)*0.5:.1f}s": [] for i in range(6)}
for i in range(len(preds)):
    if preds[i] is None or gts[i] is None: continue
    for j in range(6):
        d = float(np.linalg.norm(preds[i][j] - gts[i][j]))
        per_wp[f"t+{(j+1)*0.5:.1f}s"].append(d)
ax[1].boxplot([per_wp[k] for k in sorted(per_wp.keys())], labels=list(sorted(per_wp.keys())))
ax[1].set_ylabel("displacement error (m)")
ax[1].set_title("Per-timestep error distribution")
ax[1].grid(True, alpha=0.3, axis="y")

fig.suptitle("Error distributions (Qwen2-VL-2B + LoRA, full A100 SFT)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "error_distributions.png"), dpi=120, bbox_inches="tight")
plt.close()
print(f"wrote {OUT_DIR}/error_distributions.png")

print("\nDONE. Files:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  {OUT_DIR}/{f}")