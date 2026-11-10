#!/usr/bin/env python3
"""GT 等价性诊断：官方 gt_traj.pkl vs 本项目重建的 label GT。

背景
----
本项目有两套 GT：

  A. **本项目 label GT** —— `data/val_cot_motion_enriched.json` 里每条样本的
     `label` 字段（自车未来位姿，由 `dev/build_sft_trainval.py` 从 can_bus / ego pose
     重建），坐标系是 (x=前向, y=横向)。
  B. **官方 GT** —— `tools/data/metrics/gt_traj.pkl`（+ `gt_traj_mask.pkl`），
     坐标系是 (x=横向, y=前向)。

v9 的 ST-P3 0.447 / UniAD 0.915 是用 **A** 算的（`dev/eval_official_convention.py`
自己实现的切片口径）；官方 pipeline（`tools/match.py` + `tools/evaluation/evaluation.py`）
用 **B** 算，得到 0.487 / 0.980。两者差 ≈ 9%。

本脚本把这件事量化：同一批预测、同一套口径，只换 GT 来源，看数字怎么动。

    python dev/diagnose_gt_equivalence.py

输出
----
* 终端：4 种组合的 ST-P3 / UniAD 对照表 + GT 差异统计
* `results/official_metrics_local/gt_equivalence.json`

只读官方 pkl 与官方脚本，不改其逻辑。
"""

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

PT = re.compile(r"\((-?\d+\.?\d*),(-?\d+\.?\d*)\)")


def parse_traj(s):
    """'Trajectory:[(x,y),...]' -> (N,2) array."""
    if not s:
        return None
    pts = PT.findall(s)
    if len(pts) < 6:          # 6 个未来点 = 3 s
        return None
    return np.array([(float(a), float(b)) for a, b in pts], dtype=np.float64)


def to_official_axes(pts):
    """(前向, 横向) -> (横向, 前向)，官方评测器的坐标约定。"""
    if pts is None:
        return None
    return np.stack([-pts[:, 1], pts[:, 0]], axis=1)


def stp3(l2):
    """ST-P3 口径：累积平均。l2: (N, T) 每样本每时刻 L2。"""
    v = l2.mean(axis=0)
    a1, a2, a3 = v[:2].mean(), v[:4].mean(), v[:6].mean()
    return {"l2_1s": float(a1), "l2_2s": float(a2), "l2_3s": float(a3),
            "l2_avg": float((a1 + a2 + a3) / 3)}


def uniad(l2):
    """UniAD 口径：单时刻。l2: (N, T)。"""
    v = l2.mean(axis=0)
    a1, a2, a3 = v[1], v[3], v[5]
    return {"l2_1s": float(a1), "l2_2s": float(a2), "l2_3s": float(a3),
            "l2_avg": float((a1 + a2 + a3) / 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results/a100-sft/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="data/val_cot_motion_enriched.json")
    ap.add_argument("--gt_folder", default="tools/data/metrics")
    ap.add_argument("--n", type=int, default=0, help="0 = 全部预测")
    ap.add_argument("--out", default="results/official_metrics_local/gt_equivalence.json")
    args = ap.parse_args()

    pred_path = REPO / args.pred
    enr_path = REPO / args.enriched
    gt_dir = REPO / args.gt_folder

    preds = [json.loads(l) for l in open(pred_path) if l.strip()]
    enriched = json.load(open(enr_path))
    if args.n:
        preds = preds[: args.n]

    gt = pickle.load(open(gt_dir / "gt_traj.pkl", "rb"))
    mask = pickle.load(open(gt_dir / "gt_traj_mask.pkl", "rb"))

    variants = {
        "A_official_gt_with_mask": [],
        "B_official_gt_no_mask": [],
        "C_our_label_gt_no_mask": [],
        "D_our_label_gt_with_mask": [],
    }
    enr_by_id = {r["id"]: r for r in enriched}
    fwd_official, fwd_ours, lat_official, lat_ours = [], [], [], []
    n_skip = 0

    for p in preds:
        tok = p["id"]
        if tok not in gt or tok not in mask:
            n_skip += 1
            continue
        pred = parse_traj(p.get("predict"))
        if pred is None:
            n_skip += 1
            continue
        pred = to_official_axes(pred)          # 预测也在本项目轴上 → 转成官方轴
        g_official = np.array(gt[tok])[0]            # (T,2) 官方轴
        m = np.array(mask[tok])[0]                   # (T,2)
        row = enr_by_id.get(tok)
        if row is None:
            n_skip += 1
            continue
        label = parse_traj(row.get("label"))
        if label is None:
            n_skip += 1
            continue
        g_ours = to_official_axes(label)

        t = min(len(pred), len(g_official), len(g_ours))
        pred, g_official, g_ours, m = pred[:t], g_official[:t], g_ours[:t], m[:t]
        if len(pred) < 6:
            n_skip += 1
            continue

        d_off = pred - g_official
        d_our = pred - g_ours
        variants["A_official_gt_with_mask"].append(np.sqrt(((d_off ** 2) * m).sum(-1)))
        variants["B_official_gt_no_mask"].append(np.sqrt((d_off ** 2).sum(-1)))
        variants["C_our_label_gt_no_mask"].append(np.sqrt((d_our ** 2).sum(-1)))
        variants["D_our_label_gt_with_mask"].append(np.sqrt(((d_our ** 2) * m).sum(-1)))

        fwd_official.append(g_official[:, 1])   # 官方第 2 列 = 前向
        fwd_ours.append(g_ours[:, 1])
        lat_official.append(g_official[:, 0])
        lat_ours.append(g_ours[:, 0])

    if not variants["A_official_gt_with_mask"]:
        raise SystemExit("没有可用的样本对（检查 --pred / --enriched 是否对得上）")

    out = {
        "source": {
            "pred": str(pred_path),
            "enriched": str(enr_path),
            "gt_folder": str(gt_dir),
            "n_pred": len(preds),
            "n_paired": len(variants["A_official_gt_with_mask"]),
            "n_skipped": n_skip,
        },
        "note": "同一批预测、同一套 ST-P3/UniAD 切片口径，只换 GT 来源。",
        "variants": {},
    }
    for k, v in variants.items():
        arr = np.stack(v)
        out["variants"][k] = {"stp3": stp3(arr), "uniad": uniad(arr)}

    fo = np.concatenate(fwd_official)
    fu = np.concatenate(fwd_ours)
    lo = np.concatenate(lat_official)
    lu = np.concatenate(lat_ours)
    scale = float(np.sum(fo * fu) / max(np.sum(fu * fu), 1e-12))
    out["gt_difference"] = {
        "forward_mean_abs_diff_m": float(np.abs(fo - fu).mean()),
        "forward_max_abs_diff_m": float(np.abs(fo - fu).max()),
        "forward_signed_bias_m": float((fo - fu).mean()),
        "forward_scale_official_over_ours": scale,
        "lateral_mean_abs_diff_m": float(np.abs(lo - lu).mean()),
        "lateral_max_abs_diff_m": float(np.abs(lo - lu).max()),
        "lateral_signed_bias_m": float((lo - lu).mean()),
    }

    # ---- 打印 ----
    print(f"\n样本：{out['source']['n_paired']} 对（跳过 {n_skip}）\n")
    hdr = f"{'GT 来源':<30}{'ST-P3 1s':>10}{'2s':>8}{'3s':>8}{'Avg':>9}   {'UniAD 1s':>10}{'2s':>8}{'3s':>8}{'Avg':>9}"
    print(hdr)
    print("-" * len(hdr))
    labels = {
        "A_official_gt_with_mask": "官方 gt_traj.pkl (+mask)",
        "B_official_gt_no_mask": "官方 gt_traj.pkl (无 mask)",
        "C_our_label_gt_no_mask": "本项目 label GT (无 mask)",
        "D_our_label_gt_with_mask": "本项目 label GT (+mask)",
    }
    for k, v in out["variants"].items():
        s, u = v["stp3"], v["uniad"]
        print(f"{labels[k]:<30}{s['l2_1s']:>10.3f}{s['l2_2s']:>8.3f}{s['l2_3s']:>8.3f}"
              f"{s['l2_avg']:>9.4f}   {u['l2_1s']:>10.3f}{u['l2_2s']:>8.3f}{u['l2_3s']:>8.3f}{u['l2_avg']:>9.4f}")

    d = out["gt_difference"]
    print("\n两套 GT 的差异（官方 gt_traj.pkl 减 本项目 label GT）：")
    print(f"  前向  平均 |Δ| = {d['forward_mean_abs_diff_m']:.4f} m   最大 = {d['forward_max_abs_diff_m']:.4f} m"
          f"   有符号均值 = {d['forward_signed_bias_m']:+.4f} m")
    print(f"        前向尺度比 (官方/本项目) = {d['forward_scale_official_over_ours']:.4f}"
          f"  → {'存在系统性尺度差' if abs(d['forward_scale_official_over_ours'] - 1) > 0.01 else '不是尺度差，是逐样本偏移'}")
    print(f"  横向  平均 |Δ| = {d['lateral_mean_abs_diff_m']:.4f} m   最大 = {d['lateral_max_abs_diff_m']:.4f} m"
          f"   有符号均值 = {d['lateral_signed_bias_m']:+.4f} m")

    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=2)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()
