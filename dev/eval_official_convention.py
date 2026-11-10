#!/usr/bin/env python3
"""Evaluate trajectory predictions using the official FSDrive metric convention.

Convention (must match upstream `tools/evaluation/evaluation.py`):

  ST-P3  — cumulative average over all preceding waypoints
      L2(1s) = mean(value[0:2])
      L2(2s) = mean(value[0:4])
      L2(3s) = mean(value[0:6])
      Avg     = mean(L2(1s), L2(2s), L2(3s))

  UniAD  — single timestep
      L2(1s) = value[1],  L2(2s) = value[3],  L2(3s) = value[5]
      Avg     = mean of the three

NOTE: slicing `value[1:4]` / `value[1:6]` instead of `value[0:4]` / `value[0:6]`
excludes the t=0.5s waypoint — the smallest-error one — and inflates the ST-P3
average by roughly 0.10 m. See docs/a100-sft/METRIC_CONVENTION_FIX.md.

Trajectory format: `Trajectory:[(x1,y1),(x2,y2),...]` where x = forward (m),
y = lateral (m).
"""
import argparse, json, os, re
import numpy as np

PAT = re.compile(r"-?\d+(?:\.\d+)?")


def parse_traj(s):
    """Parse `Trajectory:[(x,y),...]` into an (N,2) array. None if unparseable."""
    if s is None:
        return None
    last = s.rfind("Trajectory:")
    if last < 0:
        return None
    body = s[last + len("Trajectory:"):].lstrip()
    if body.startswith("["):
        depth, end = 0, -1
        for i, c in enumerate(body):
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end > 0:
            body = body[1:end]
    else:
        body = body.split("\n")[0]
    nums = PAT.findall(body)
    if len(nums) < 12:
        return None
    n = len(nums) // 2
    return np.array([(float(nums[2 * i]), float(nums[2 * i + 1])) for i in range(n)],
                    dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="jsonl with 'predict' and 'label'")
    ap.add_argument("--out", default=None, help="write metrics json here")
    ap.add_argument("--jsonl_out", default=None, help="write per-sample metrics here")
    args = ap.parse_args()

    rows = []
    n_parse_fail = 0
    with open(args.results) as f:
        for line in f:
            d = json.loads(line)
            p = parse_traj(d.get("predict"))
            g = parse_traj(d.get("label"))
            if p is None or g is None:
                n_parse_fail += 1
                continue
            n = min(len(p), len(g), 6)
            p, g = p[:n], g[:n]
            rows.append({
                "id": d.get("id"),
                "l2": np.linalg.norm(p - g, axis=1),
                "speed": d.get("speed"),
            })

    if not rows:
        raise SystemExit("no parseable rows")

    # per-waypoint single-time L2, padded to 6
    L = np.full((len(rows), 6), np.nan)
    for i, r in enumerate(rows):
        L[i, :len(r["l2"])] = r["l2"]
    l2 = np.nanmean(L, axis=0)          # mean L2 at each waypoint

    # --- ST-P3: cumulative average ---
    stp = {
        "1s": float(np.nanmean(L[:, 0:2])),
        "2s": float(np.nanmean(L[:, 0:4])),
        "3s": float(np.nanmean(L[:, 0:6])),
    }
    stp["avg"] = float(np.mean([stp["1s"], stp["2s"], stp["3s"]]))

    # --- UniAD: single timestep ---
    uni = {"1s": float(l2[1]), "2s": float(l2[3]), "3s": float(l2[5])}
    uni["avg"] = float(np.mean([uni["1s"], uni["2s"], uni["3s"]]))

    # --- scalar summaries ---
    per_sample_ade = np.nanmean(L, axis=1)
    per_sample_fde = L[:, 5]
    summary = {
        "n_total": len(rows) + n_parse_fail,
        "n_parsed": len(rows),
        "n_parse_failed": n_parse_fail,
        "ade": float(np.nanmean(per_sample_ade)),
        "fde": float(np.nanmean(per_sample_fde)),
        "per_wp_l2": [float(x) for x in l2],
        "stp3": stp,
        "uniad": uni,
        "ade_percentiles": {
            str(p): float(np.percentile(per_sample_ade, p))
            for p in (10, 25, 50, 75, 90, 99)
        },
    }

    print(json.dumps(summary, indent=2))
    print()
    print("=== Official-convention comparison (ours vs paper FSDrive) ===")
    print(f"  ST-P3  1s {stp['1s']:.3f} (paper 0.280)   "
          f"2s {stp['2s']:.3f} (paper 0.520)   "
          f"3s {stp['3s']:.3f} (paper 0.800)   "
          f"Avg {stp['avg']:.3f} (paper 0.530)")
    print(f"  UniAD  1s {uni['1s']:.3f} (paper 0.400)   "
          f"2s {uni['2s']:.3f} (paper 0.890)   "
          f"3s {uni['3s']:.3f} (paper 1.600)   "
          f"Avg {uni['avg']:.3f} (paper 0.960)")
    print()
    print("  REMINDER: the reproduced model ignores the camera images")
    print("  (docs/08-model-uses-text-not-vision.md). These numbers describe an")
    print("  ego-kinematics regressor, and the comparison is directional only —")
    print("  GT equivalence and collision rate are unverified.")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nwrote {args.out}")

    if args.jsonl_out:
        with open(args.jsonl_out, "w") as f:
            for r in rows:
                f.write(json.dumps({
                    "id": r["id"], "speed": r["speed"],
                    "ade": float(np.mean(r["l2"])), "fde": float(r["l2"][-1]),
                    "per_wp_l2": [float(x) for x in r["l2"]],
                }) + "\n")
        print(f"wrote {args.jsonl_out}")


if __name__ == "__main__":
    main()
