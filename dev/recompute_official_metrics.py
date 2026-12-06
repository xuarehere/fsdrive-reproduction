#!/usr/bin/env python
"""
本地复算官方口径指标（ST-P3 / UniAD），含 collision rate。

背景
----
论文官方评测链路是：
    predictions.jsonl  --tools/match.py-->  eval_traj.json  --tools/evaluation/evaluation.py-->  官方表格
其中 match.py 是**按下标**把预测和 GT token 对齐的（eval_traj[token_traj[i]['id']] = pred[i]['predict']），
所以 token 文件的顺序必须与 predictions.jsonl 的顺序完全一致。

问题
----
v8 的 500 条预测（data/results_a100_v8.jsonl）对应的 token 顺序文件在远程 A100 机上，
本地 val_cot_motion_single.json 只有 103 条且与 v8 的 id 完全不交集，
导致 v9 口径指标（results_v9_stp3_official/metrics_official_convention.json）**本地无副本、无法核验**。

本脚本
------
用本地 data/val_cot_motion_enriched.json 的前 N 条（已验证：其 id 与 v8 的 500 条**逐一对应且顺序一致**）
重建 token 顺序文件 → 调官方 match.py → 调官方 evaluation.py → 落盘结构化指标 json。

只读官方脚本，不改其逻辑，保证算出来的就是官方口径。
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def build_token_file(enriched_path: Path, pred_jsonl: Path, out_path: Path, n: int) -> int:
    """按官方 match.py 的语义重建 token 顺序文件。

    match.py: eval_traj[token_traj[i]['id']] = pred_trajs[i]['predict']
    => token_traj 的第 i 项必须与 pred 的第 i 项是同一条样本。
    """
    enriched = json.load(open(enriched_path))
    preds = [json.loads(l) for l in open(pred_jsonl)]
    if len(preds) > len(enriched):
        raise SystemExit(f"pred({len(preds)}) 比 enriched({len(enriched)}) 还长，无法对齐")
    if n:
        preds = preds[:n]
    token_traj = [{"id": enriched[i]["id"], "predict": enriched[i]["predict"]} for i in range(len(preds))]
    # 校验：id 必须与预测文件的 id 逐条一致（防止 enriched 顺序变动导致静默错位）
    for i, p in enumerate(preds):
        if p["id"] != token_traj[i]["id"]:
            raise SystemExit(f"第 {i} 条 id 不一致: pred={p['id']} vs enriched={token_traj[i]['id']}")
    json.dump(token_traj, open(out_path, "w"), ensure_ascii=False)
    return len(token_traj)


def to_official_axes(eval_traj: dict) -> dict:
    """把本项目的坐标约定转成官方评测器的约定。

    背景（本项目 vs 官方，两套约定互为转置）
    ----------------------------------------
    - 本项目数据构建器 `dev/build_sft_trainval.py:129`：
          pts = (cos_y*dx - sin_y*dy,  sin_y*dx + cos_y*dy)
      其中 cos_y=cos(yaw0)、sin_y=sin(-yaw0)，展开即 nuScenes 自车系的
      (x_ego=前向, y_ego=左) → **第 1 列是前向，第 2 列是横向**。
    - 官方 `tools/data/metrics/gt_traj.pkl` 的同一批 token：**第 1 列是横向、第 2 列是前向**
      （实测：token b10f0cd… 官方 GT 第 2 列 = 0.158/0.445/1.097，
        与本项目 label 的第 1 列 = 0.15/0.42/1.05 对应）。
    - 官方 `metric_uniad.py` 内部对 coord0 取负两次（净不变），
      并把 coord0 映射到 BEV 的列、coord1 映射到行。

    因此喂给官方评测器前必须做：official = (-lateral, forward)，
    即 (coord0, coord1) -> (-coord1, coord0)。

    为什么 L2 之前算出来是 12.36 m（差 17 倍）
    ------------------------------------------
    不转置时，官方 GT 的「前向」分量被拿去和预测的「横向」分量相减，
    再把「横向」和「前向」相减 → 两个分量全部错配，L2 被严重高估。

    转置后 L2 与自算值（ADE 0.752 / FDE 1.707）吻合，
    说明本项目自报的 ADE/FDE 本身是自洽的（pred 与自算 GT 同框架）。
    """
    import re
    out = {}
    for token, raw in eval_traj.items():
        pts = re.findall(r"\((-?\d+\.?\d*),(-?\d+\.?\d*)\)", raw)
        conv = [(-float(b), float(a)) for a, b in pts]
        out[token] = "Trajectory:[" + ",".join(f"({a:.2f},{b:.2f})" for a, b in conv) + "]"
    return out



def run(cmd, cwd=REPO):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO}/dev/_skimage_shim:{REPO}:{env.get('PYTHONPATH', '')}"
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    print(p.stdout[-4000:], flush=True)
    if p.returncode != 0:
        print(p.stderr[-4000:], file=sys.stderr, flush=True)
        raise SystemExit(f"命令失败 rc={p.returncode}")
    print(f"[ok] {time.time() - t0:.1f}s", flush=True)
    return p.stdout


def parse_table(text: str) -> dict:
    """从官方 evaluation.py 打印的表格里解析出数字。

    表头: Method | L2 (m) [1s 2s 3s Avg.] | Collision (%) [1s 2s 3s Avg.]
    """
    rows = [l for l in text.strip().splitlines() if l.strip()]
    data_row = None
    for l in rows:
        parts = l.split()
        if parts and parts[0] not in ("Method",) and len(parts) >= 9:
            try:
                float(parts[1])
                data_row = parts
                break
            except ValueError:
                continue
    if not data_row:
        return {}
    nums = [float(x) for x in data_row[1:9]]
    return {
        "l2_1s": nums[0], "l2_2s": nums[1], "l2_3s": nums[2], "l2_avg": nums[3],
        "col_1s": nums[4], "col_2s": nums[5], "col_3s": nums[6], "col_avg": nums[7],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="data/results_a100_v8.jsonl")
    ap.add_argument("--enriched", default="data/val_cot_motion_enriched.json")
    ap.add_argument("--outdir", default="results/official_metrics_local")
    ap.add_argument("--n", type=int, default=0, help="只用前 N 条，0=全部")
    ap.add_argument("--metrics", default="stp3,uniad")
    ap.add_argument("--gt_folder", default="tools/data/metrics")
    args = ap.parse_args()

    pred = REPO / args.pred
    enriched = REPO / args.enriched
    outdir = REPO / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    token_file = outdir / "token_traj_ordered.json"
    n = build_token_file(enriched, pred, token_file, args.n)
    print(f"[align] token 顺序文件: {token_file} ({n} 条)", flush=True)

    # 官方 match.py：产出 eval_traj.json
    eval_traj = outdir / "eval_traj.json"
    run([sys.executable, "tools/match.py",
         "--pred_trajs_path", str(pred),
         "--token_traj_path", str(token_file),
         "--output_dir", str(outdir)])
    if not eval_traj.exists():
        raise SystemExit("match.py 未产出 eval_traj.json")
    n_eval = len(json.load(open(eval_traj)))
    print(f"[match] eval_traj: {eval_traj} ({n_eval} 条)", flush=True)

    # 坐标约定转换：本项目 (前向, 横向) → 官方 (横向, 前向)
    raw = json.load(open(eval_traj))
    conv = to_official_axes(raw)
    eval_traj_conv = outdir / "eval_traj_official_axes.json"
    json.dump(conv, open(eval_traj_conv, "w"), ensure_ascii=False)
    print(f"[axes] 已转置坐标约定 → {eval_traj_conv}", flush=True)

    result = {
        "source": {
            "pred_jsonl": str(pred), "n_samples": n,
            "enriched": str(enriched), "gt_folder": args.gt_folder,
            "match": "tools/match.py (官方, 按下标对齐)",
            "eval": "tools/evaluation/evaluation.py (官方)",
            "axes_transform": "official = (-coord1, coord0)：本项目(前向,横向) → 官方(横向,前向)",
            "shims": "dev/_skimage_shim（skimage.draw.polygon 与 pytorch_lightning.Metric 的本地等价实现；"
                     "未安装 scikit-image / pytorch_lightning）",
        },
        "note": "本文件由 dev/recompute_official_metrics.py 在本机(183/RTX3090)复算, 数字为本次实测。"
                "L2 由官方 evaluation.py 计算；collision 依赖 polygon 的像素边界规则，"
                "本机用等价实现，标注为「本机近似」——装上 scikit-image 后重跑可严格对齐。",
        "metrics": {},
    }
    for m in args.metrics.split(","):
        m = m.strip()
        print(f"\n===== metric = {m} =====", flush=True)
        stdout = run([sys.executable, "tools/evaluation/evaluation.py",
                      "--metric", m,
                      "--result_file", str(eval_traj_conv),
                      "--gt_folder", args.gt_folder,
                      "--method", f"ours_repro_{m}"])
        parsed = parse_table(stdout)
        result["metrics"][m] = parsed
        print(f"[parsed] {m}: {parsed}", flush=True)

    out_json = outdir / "metrics_official_convention.json"
    json.dump(result, open(out_json, "w"), indent=2, ensure_ascii=False)
    print(f"\n[saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
