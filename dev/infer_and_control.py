"""FSDrive 端到端在线推理与工业控车闭环引擎 (Stage 1 -> Stage 2 -> Stage 3 -> Stage 4)。

将分散在 debug_infer_local.py / debug_lifecycle_teardown.py (阶段1~3) 与
debug_downstream_control.py (阶段4) 的逻辑统一封装为可直接工程应用的
FSDriveEndToEndPlanner，支持：
  1. 在线传感器输入模式：传入 6 路环视图像 + 动力学状态 (speed, vx, vy, yaw_rate)
     直接推理输出 (6, 2) 轨迹、Pure Pursuit / 2D 自行车 MPC 控制律与 CAN 总线帧；
  2. 验证集抽样与消融对照模式：支持 --index / --ablation (none/swap/black/drop_hints)
     与 --adapter (p4/fulldata/base)，可选附带离线 GT 误差对比（绝不喂给模型）。

用法示例：
  python dev/infer_and_control.py --index 35 --adapter p4
  python dev/infer_and_control.py --index 35 --adapter p4 --ablation swap
"""
import argparse
import gc
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from PIL import Image

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

# 默认启用仓库内置离线 HF 缓存，避免无网环境报错
os.environ.setdefault("HF_HOME", os.path.join(REPO_ROOT, "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from debug_downstream_control import (  # noqa: E402
    compute_pure_pursuit_steering,
    evaluate_safety_and_can,
    fit_continuous_trajectory,
    solve_kinematic_mpc,
)
from debug_infer_local import (  # noqa: E402
    LOCAL_ADAPTER,
    LOCAL_IMAGE_ROOT,
    LOCAL_MODEL,
    LOCAL_VAL,
    PROMPT_TEMPLATE,
    load_model,
    parse_traj,
    remap_images,
)

LOCAL_ADAPTER_P4 = os.path.join(REPO_ROOT, "models", "adapter_p4_visual_grounded")
LOCAL_CACHED_NUSCENES = os.path.join(REPO_ROOT, "create_data", "cached_nuscenes_info.pkl")
LOCAL_CALIB_CACHE = os.path.join(THIS_DIR, "val_scene_calib_cache.json")

DEFAULT_CAM_FRONT_CALIB = {
    "cam_intrinsic": [
        [1266.4172, 0.0, 816.26702],
        [0.0, 1266.4172, 491.507066],
        [0.0, 0.0, 1.0],
    ],
    "sensor2ego_rotation": [0.4998015430569128, -0.5030316162024876, 0.4997798114386805, -0.49737083824542755],
    "sensor2ego_translation": [1.70079118954, 0.0159456324149, 1.51095763913],
}

ADAPTER_REGISTRY = {
    "p4": ("adapter_p4_visual_grounded (视觉接地修复版)", LOCAL_ADAPTER_P4),
    "fulldata": ("adapter_fulldata (全量运动学基线版)", LOCAL_ADAPTER),
    "base": ("Qwen2-VL-2B-Instruct (裸基座无LoRA)", None),
}

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous-driving planner. You will see six camera views "
    "(CAM_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT) of the ego vehicle. "
    "Predict the next 3 seconds of the ego trajectory as 6 waypoints at 0.5-second intervals. "
    "Coordinates: x is perpendicular (right positive), y is parallel (forward positive). "
    "Output format MUST be exactly one line: Trajectory:[(x1,y1),(x2,y2),(x3,y3),(x4,y4),(x5,y5),(x6,y6)]"
)

CAMERA_NAMES = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

PROMPT_CAMERA_LABELS = [
    "CAM_FRONT",
    "FRONT_LEFT",
    "FRONT_RIGHT",
    "BACK",
    "BACK_LEFT",
    "BACK_RIGHT",
]


def extract_kinematics_from_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """从验证集样本中提取动力学先验与任务指令（纯输入侧信息，不含 label）。"""
    text = item["conversations"][0]["value"]
    m_spd = re.search(r"Current speed:\s*([-\d.]+)\s*m/s", text)
    m_veh = re.search(
        r"Vehicle:\s*vx=([-\d.]+)\s*m/s,\s*vy=([-\d.]+)\s*m/s,\s*yaw_rate=([-\d.]+)\s*rad/s",
        text,
    )
    m_goal = re.search(r"Mission Goal:\s*(\w+)", text)
    vx = float(m_veh.group(1)) if m_veh else 0.0
    vy = float(m_veh.group(2)) if m_veh else 0.0
    yaw_rate = float(m_veh.group(3)) if m_veh else 0.0
    speed = float(item.get("debug_speed")) if item.get("debug_speed") is not None else (
        float(m_spd.group(1)) if m_spd else math.hypot(vx, vy)
    )
    return {
        "speed_mps": round(speed, 4),
        "vx_mps": vx,
        "vy_mps": vy,
        "yaw_rate_rad_s": yaw_rate,
        "mission_goal": m_goal.group(1) if m_goal else "FORWARD",
    }


def build_online_prompt(
    speed_mps: float,
    vx: float,
    vy: float,
    yaw_rate: float,
    mission_goal: str = "FORWARD",
    n_images: int = 6,
    drop_hints: bool = False,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """构造与训练/推理完全一致的 ChatML 输入文本（支持去除 Hint 消融）。"""
    images_str = "".join(["<|image_pad|>"] * n_images)
    views_line = "Views: " + " ".join(["<image>"] * n_images)
    lines = [
        views_line,
        "Camera order: " + ", ".join(PROMPT_CAMERA_LABELS[:n_images]),
    ]
    if not drop_hints:
        lines.append(f"Current speed: {speed_mps:.2f} m/s")
        lines.append(f"Vehicle: vx={vx:.2f} m/s, vy={vy:.2f} m/s, yaw_rate={yaw_rate:.2f} rad/s")
    lines.append(f"Mission Goal: {mission_goal}")
    lines.append("Reply with ONLY the line: Trajectory:[(x1,y1),(x2,y2),(x3,y3),(x4,y4),(x5,y5),(x6,y6)]")
    return PROMPT_TEMPLATE.format(system=system_prompt, images_str=images_str, user="\n".join(lines))


def _quat_to_rot_matrix(q: Sequence[float]) -> np.ndarray:
    """将 nuScenes [w, x, y, z] 四元数转为 3x3 旋转矩阵。"""
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def load_or_build_val_calib_cache(
    val_data: Optional[List[Dict[str, Any]]] = None,
    val_path: str = LOCAL_VAL,
    pkl_path: str = LOCAL_CACHED_NUSCENES,
    cache_path: str = LOCAL_CALIB_CACHE,
) -> Dict[str, Dict[str, Any]]:
    """读取或一次性提取 4,416 条验证集样本的 CAM_FRONT 真实标定与连续场景元数据。"""
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    import pickle
    if val_data is None:
        with open(val_path, "r", encoding="utf-8") as f:
            val_data = json.load(f)
    if not os.path.exists(pkl_path):
        return {}

    print(f"[calib] building lightweight val calibration cache from {pkl_path} ...", flush=True)
    with open(pkl_path, "rb") as f:
        info = pickle.load(f)

    out: Dict[str, Dict[str, Any]] = {}
    for item in val_data:
        sid = item["id"]
        rec = info.get(sid)
        if not rec or "cams" not in rec or "CAM_FRONT" not in rec["cams"]:
            continue
        cf = rec["cams"]["CAM_FRONT"]
        K = np.asarray(cf["cam_intrinsic"], dtype=np.float64).tolist()
        rot = np.asarray(cf["sensor2ego_rotation"], dtype=np.float64).tolist()
        trans = np.asarray(cf["sensor2ego_translation"], dtype=np.float64).tolist()
        out[sid] = {
            "scene_token": rec.get("scene_token", ""),
            "frame_idx": int(rec.get("frame_idx", 0)),
            "map_location": rec.get("map_location", "unknown"),
            "cam_intrinsic": [[round(v, 5) for v in row] for row in K],
            "sensor2ego_rotation": [round(v, 7) for v in rot],
            "sensor2ego_translation": [round(v, 6) for v in trans],
        }

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"[calib] cached {len(out)} samples to {cache_path}", flush=True)
    return out


def _project_ego_pts(pts_xy: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, z_ground: float = 0.0):
    """将车体局部系 (N, 2) (forward, left) 地面点投影到 CAM_FRONT 1600x900 像素平面。"""
    pts_xy = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    pts_ego = np.hstack([pts_xy, np.full((len(pts_xy), 1), z_ground, dtype=np.float64)])
    pts_cam = (pts_ego - t) @ R
    zs = pts_cam[:, 2]
    uv = np.full((len(pts_xy), 2), np.nan, dtype=np.float64)
    valid = zs > 0.5
    if np.any(valid):
        norm = pts_cam[valid] / zs[valid, None]
        uvw = norm @ K.T
        uv[valid] = uvw[:, :2] / uvw[:, 2:3]
    return uv, zs


def project_trajectory_to_cam_front(
    waypoints_fl: np.ndarray,
    traj_dense: Dict[str, np.ndarray],
    mpc_steps: List[Dict[str, Any]],
    pp_target_xy: Sequence[float],
    calib: Optional[Dict[str, Any]] = None,
    gt_waypoints_fl: Optional[np.ndarray] = None,
    half_width_m: float = 0.88,
) -> Dict[str, Any]:
    """基于 nuScenes 真实内外参将规划轨迹与 1.8m 车身宽度路面光带平铺投影到 CAM_FRONT。"""
    c = calib if (calib and "cam_intrinsic" in calib) else DEFAULT_CAM_FRONT_CALIB
    K = np.asarray(c["cam_intrinsic"], dtype=np.float64)
    R = _quat_to_rot_matrix(c["sensor2ego_rotation"])
    t = np.asarray(c["sensor2ego_translation"], dtype=np.float64)

    xs = np.asarray(traj_dense["x"], dtype=np.float64)
    ys = np.asarray(traj_dense["y"], dtype=np.float64)
    yaws = np.asarray(traj_dense["yaw"], dtype=np.float64)
    center_xy = np.stack([xs, ys], axis=1)

    # 沿切线法向构造左右车轮边缘，形成真实透视路面平铺光带
    left_xy = np.stack([xs - half_width_m * np.sin(yaws), ys + half_width_m * np.cos(yaws)], axis=1)
    right_xy = np.stack([xs + half_width_m * np.sin(yaws), ys - half_width_m * np.cos(yaws)], axis=1)

    c_uv, c_z = _project_ego_pts(center_xy, R, t, K)
    l_uv, l_z = _project_ego_pts(left_xy, R, t, K)
    r_uv, r_z = _project_ego_pts(right_xy, R, t, K)

    # 过滤相机前方过近点 (z_cam >= 1.6m)，避免画面下方透视发散
    mask_ribbon = (c_z >= 1.6) & (l_z >= 1.4) & (r_z >= 1.4) & np.isfinite(c_uv[:, 0])
    spline_center_px = np.round(c_uv[mask_ribbon], 1).tolist()
    carpet_left_px = np.round(l_uv[mask_ribbon], 1).tolist()
    carpet_right_px = np.round(r_uv[mask_ribbon], 1).tolist()

    # 6 个规划路点
    wp_uv, wp_z = _project_ego_pts(waypoints_fl, R, t, K)
    pred_waypoints_px = []
    for k in range(len(waypoints_fl)):
        vis = bool(wp_z[k] > 0.8 and np.isfinite(wp_uv[k, 0]) and -200 <= wp_uv[k, 0] <= 1800 and -100 <= wp_uv[k, 1] <= 1100)
        pred_waypoints_px.append({
            "t": round(0.5 * (k + 1), 1),
            "u": round(float(wp_uv[k, 0]), 1) if np.isfinite(wp_uv[k, 0]) else None,
            "v": round(float(wp_uv[k, 1]), 1) if np.isfinite(wp_uv[k, 1]) else None,
            "visible": vis,
        })

    # MPC 跟踪轨迹
    mpc_xy = np.array([[0.0, 0.0]] + [[r["x_fwd"], r["y_left"]] for r in mpc_steps], dtype=np.float64)
    mpc_dense = fit_continuous_trajectory(mpc_xy[1:], dt_sim=0.1)
    mpc_c_xy = np.stack([mpc_dense["x"], mpc_dense["y"]], axis=1)
    mpc_uv, mpc_z = _project_ego_pts(mpc_c_xy, R, t, K)
    mpc_center_px = np.round(mpc_uv[(mpc_z >= 1.6) & np.isfinite(mpc_uv[:, 0])], 1).tolist()

    # Pure Pursuit 前瞻目标点
    pp_uv, pp_z = _project_ego_pts(np.array([pp_target_xy], dtype=np.float64), R, t, K)
    pp_vis = bool(pp_z[0] > 0.8 and np.isfinite(pp_uv[0, 0]))
    pp_target_px = {
        "u": round(float(pp_uv[0, 0]), 1) if pp_vis else None,
        "v": round(float(pp_uv[0, 1]), 1) if pp_vis else None,
        "visible": pp_vis,
    }

    # 可选离线 GT 曲线投影
    gt_center_px = None
    gt_waypoints_px = None
    if gt_waypoints_fl is not None:
        gt_dense = fit_continuous_trajectory(gt_waypoints_fl, dt_sim=0.1)
        gt_c_xy = np.stack([gt_dense["x"], gt_dense["y"]], axis=1)
        gt_c_uv, gt_c_z = _project_ego_pts(gt_c_xy, R, t, K)
        gt_center_px = np.round(gt_c_uv[(gt_c_z >= 1.6) & np.isfinite(gt_c_uv[:, 0])], 1).tolist()
        gt_w_uv, gt_w_z = _project_ego_pts(gt_waypoints_fl, R, t, K)
        gt_waypoints_px = [
            {
                "t": round(0.5 * (k + 1), 1),
                "u": round(float(gt_w_uv[k, 0]), 1) if np.isfinite(gt_w_uv[k, 0]) else None,
                "v": round(float(gt_w_uv[k, 1]), 1) if np.isfinite(gt_w_uv[k, 1]) else None,
                "visible": bool(gt_w_z[k] > 0.8 and np.isfinite(gt_w_uv[k, 0])),
            }
            for k in range(len(gt_waypoints_fl))
        ]

    return {
        "native_size": [1600, 900],
        "calibrated": bool(calib and "cam_intrinsic" in calib),
        "spline_center_px": spline_center_px,
        "carpet_left_px": carpet_left_px,
        "carpet_right_px": carpet_right_px,
        "mpc_center_px": mpc_center_px,
        "pred_waypoints_px": pred_waypoints_px,
        "pp_target_px": pp_target_px,
        "gt_center_px": gt_center_px,
        "gt_waypoints_px": gt_waypoints_px,
    }


def compute_compliance_audit(
    mpc_rows: List[Dict[str, Any]],
    mean_track_err_m: float,
    dt_wp: float = 0.5,
) -> Dict[str, Any]:
    """对标 UN R79 / ISO 11270 / ISO 15622 计算 6 项客观运动学与舒适度合规核验指标（无主观打分）。"""
    accels = [float(r["accel_mps2"]) for r in mpc_rows]
    deltas_deg = [float(r["delta_deg"]) for r in mpc_rows]
    a_lats = [abs(float(r["a_lat_mps2"])) for r in mpc_rows]

    max_alat = max(a_lats) if a_lats else 0.0
    min_a = min(accels) if accels else 0.0
    max_a = max(accels) if accels else 0.0
    max_delta = max((abs(d) for d in deltas_deg), default=0.0)
    jerks = [abs(accels[i + 1] - accels[i]) / dt_wp for i in range(len(accels) - 1)]
    max_jerk = max(jerks) if jerks else 0.0
    steer_rates = [abs(deltas_deg[i + 1] - deltas_deg[i]) / dt_wp for i in range(len(deltas_deg) - 1)]
    max_steer_rate = max(steer_rates) if steer_rates else 0.0

    checks = [
        {
            "key": "un_r79_alat",
            "name": "过弯侧向舒适度",
            "standard": "UN R79 / ISO 11270",
            "measured": f"{max_alat:.2f} m/s²",
            "limit": "≤ 3.00 m/s²",
            "pass": bool(max_alat <= 3.00),
            "margin_pct": round(max(0.0, (1.0 - max_alat / 3.00) * 100.0), 1),
        },
        {
            "key": "friction_04g",
            "name": "防侧滑抓地安全",
            "standard": "0.4g 侧向摩擦圆",
            "measured": f"{max_alat:.2f} m/s²",
            "limit": "≤ 3.92 m/s²",
            "pass": bool(max_alat <= 3.92),
            "margin_pct": round(max(0.0, (1.0 - max_alat / 3.92) * 100.0), 1),
        },
        {
            "key": "iso15622_accel",
            "name": "加速与制动幅度",
            "standard": "ISO 15622 (ACC)",
            "measured": f"[{min_a:+.2f}, {max_a:+.2f}] m/s²",
            "limit": "[-5.00, +3.00] m/s²",
            "pass": bool(min_a >= -5.00 and max_a <= 3.00),
            "margin_pct": round(max(0.0, (1.0 - max(abs(min(0.0, min_a)) / 5.0, max(0.0, max_a) / 3.0)) * 100.0), 1),
        },
        {
            "key": "iso15622_jerk",
            "name": "行驶平顺度（防顿挫）",
            "standard": "ISO 15622 舒适参考",
            "measured": f"{max_jerk:.2f} m/s³",
            "limit": "≤ 3.00 m/s³",
            "pass": bool(max_jerk <= 3.00),
            "margin_pct": round(max(0.0, (1.0 - max_jerk / 3.00) * 100.0), 1),
        },
        {
            "key": "steer_kinematics",
            "name": "转向幅度与快慢",
            "standard": "阿克曼执行器约束",
            "measured": f"{max_delta:.2f}° / {max_steer_rate:.1f}°/s",
            "limit": "≤ 35° / ≤ 30°/s",
            "pass": bool(max_delta <= 35.0 and max_steer_rate <= 30.0),
            "margin_pct": round(max(0.0, (1.0 - max(max_delta / 35.0, max_steer_rate / 30.0)) * 100.0), 1),
        },
        {
            "key": "mpc_consistency",
            "name": "规划与控车吻合度",
            "standard": "运动学跟踪一致性",
            "measured": f"{mean_track_err_m * 1000.0:.1f} mm",
            "limit": "≤ 150.0 mm",
            "pass": bool(mean_track_err_m <= 0.15),
            "margin_pct": round(max(0.0, (1.0 - mean_track_err_m / 0.15) * 100.0), 1),
        },
    ]
    n_pass = sum(1 for c in checks if c["pass"])
    return {
        "n_pass": n_pass,
        "n_total": len(checks),
        "all_pass": bool(n_pass == len(checks)),
        "max_jerk_mps3": round(max_jerk, 3),
        "max_steer_rate_dps": round(max_steer_rate, 2),
        "checks": checks,
    }


def compute_control_and_projection(
    pred_fl: np.ndarray,
    speed_mps: float,
    wheelbase: float = 2.588,
    steer_ratio: float = 15.0,
    calib: Optional[Dict[str, Any]] = None,
    gt_waypoints_fl: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """统一执行阶段四电控解算 (CubicSpline + Pure Pursuit + MPC + CAN) 与 CAM_FRONT 3D 平铺投影。"""
    traj_dense = fit_continuous_trajectory(pred_fl, dt_sim=0.05)
    pp = compute_pure_pursuit_steering(traj_dense, speed_mps, wheelbase=wheelbase)
    pp["steer_wheel_deg"] = round(pp["delta_deg"] * steer_ratio, 2)

    states, accels, deltas, opt_res = solve_kinematic_mpc(pred_fl, speed_mps, wheelbase=wheelbase)
    track_err = np.linalg.norm(states[:, :2] - pred_fl, axis=1)
    mpc_rows, can_packet = evaluate_safety_and_can(
        states, accels, deltas, steer_ratio=steer_ratio, wheelbase=wheelbase
    )
    mean_err = float(track_err.mean())
    compliance_audit = compute_compliance_audit(mpc_rows, mean_track_err_m=mean_err)

    cam_front_proj = project_trajectory_to_cam_front(
        waypoints_fl=pred_fl,
        traj_dense=traj_dense,
        mpc_steps=mpc_rows,
        pp_target_xy=pp["target_xy"],
        calib=calib,
        gt_waypoints_fl=gt_waypoints_fl,
    )

    return {
        "wheelbase_m": wheelbase,
        "steer_ratio": steer_ratio,
        "dense_spline": {
            "x_fwd": np.round(traj_dense["x"], 3).tolist(),
            "y_left": np.round(traj_dense["y"], 3).tolist(),
        },
        "cam_front_proj": cam_front_proj,
        "pure_pursuit": {
            "lookahead_dist_m": round(pp["lookahead_dist_m"], 3),
            "target_xy": [round(pp["target_xy"][0], 3), round(pp["target_xy"][1], 3)],
            "alpha_deg": round(pp["alpha_deg"], 2),
            "kappa_1pm": round(pp["kappa_1pm"], 4),
            "delta_deg": round(pp["delta_deg"], 2),
            "steer_wheel_deg": pp["steer_wheel_deg"],
        },
        "mpc": {
            "success": bool(opt_res.success),
            "mean_track_err_m": round(mean_err, 4),
            "steps": mpc_rows,
        },
        "can_packet": can_packet,
        "compliance_audit": compliance_audit,
    }


def _load_pil_images(
    images_or_paths: Sequence[Union[str, Image.Image]],
    corrupt: str = "none",
) -> List[Image.Image]:
    """加载并按需要构造受控图像干预（none / black）。"""
    out: List[Image.Image] = []
    for src in images_or_paths:
        if isinstance(src, Image.Image):
            im = src.convert("RGB")
        else:
            if not os.path.exists(src):
                raise FileNotFoundError(f"缺少相机图像: {src}")
            im = Image.open(src).convert("RGB")
        if corrupt == "black":
            im = Image.new("RGB", im.size, (0, 0, 0))
        out.append(im)
    return out


class FSDriveEndToEndPlanner:
    """FSDrive 端到端多模态规划与底盘控制推理器（支持热切换 LoRA 适配器）。"""

    def __init__(
        self,
        model_path: str = LOCAL_MODEL,
        adapter_key: str = "p4",
        attn_impl: str = "sdpa",
        max_pixels: int = 262144,
        min_pixels: int = 3136,
    ):
        self.model_path = model_path
        self.attn_impl = attn_impl
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.adapter_key: Optional[str] = None
        self.processor = None
        self.model = None
        self.switch_adapter(adapter_key)

    def switch_adapter(self, adapter_key: str) -> None:
        """切换并无损合并指定 LoRA 适配器（若已加载相同适配器则直接复用）。"""
        if adapter_key not in ADAPTER_REGISTRY:
            raise ValueError(f"未知适配器 '{adapter_key}'，可选: {list(ADAPTER_REGISTRY.keys())}")
        if self.adapter_key == adapter_key and self.model is not None:
            return

        if self.model is not None:
            import torch
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        _, adapter_path = ADAPTER_REGISTRY[adapter_key]
        if adapter_path and not os.path.exists(adapter_path):
            raise FileNotFoundError(f"未找到适配器目录: {adapter_path}")

        self.processor, self.model = load_model(
            self.model_path,
            adapter_path,
            dtype="bfloat16",
            attn_impl=self.attn_impl,
            max_pixels=self.max_pixels,
            min_pixels=self.min_pixels,
        )
        # 贪心解码模式下清理采样字段，消除 transformers 冗余 UserWarning
        if getattr(self.model, "generation_config", None) is not None:
            gc_cfg = self.model.generation_config
            gc_cfg.do_sample = False
            gc_cfg.temperature = None
            gc_cfg.top_p = None
            gc_cfg.top_k = None
        self.adapter_key = adapter_key

    def predict_and_control(
        self,
        images_or_paths: Sequence[Union[str, Image.Image]],
        speed_mps: float,
        vx: float,
        vy: float,
        yaw_rate: float,
        mission_goal: str = "FORWARD",
        wheelbase: float = 2.588,
        steer_ratio: float = 15.0,
        max_new_tokens: int = 128,
        ablation: str = "none",
        swap_images_or_paths: Optional[Sequence[Union[str, Image.Image]]] = None,
        gt_waypoints_fl: Optional[np.ndarray] = None,
        calib: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """执行完整四阶段推理：输入张量化 -> VLA 自回归 -> 轨迹解析 -> Pure Pursuit & MPC 控车。"""
        import torch

        t_start = time.perf_counter()
        if len(images_or_paths) != 6:
            raise ValueError(f"需要 6 路环视图像，实际收到 {len(images_or_paths)} 路")

        use_swap = ablation == "swap" and swap_images_or_paths is not None
        active_srcs = swap_images_or_paths if use_swap else images_or_paths
        corrupt = "black" if ablation == "black" else "none"
        drop_hints = ablation == "drop_hints"

        images = _load_pil_images(active_srcs, corrupt=corrupt)
        prompt_text = build_online_prompt(
            speed_mps=speed_mps,
            vx=vx,
            vy=vy,
            yaw_rate=yaw_rate,
            mission_goal=mission_goal,
            n_images=len(images),
            drop_hints=drop_hints,
        )

        # Stage 1: Processor 张量化
        t_prep0 = time.perf_counter()
        inputs = self.processor(text=[prompt_text], images=images, return_tensors="pt").to(self.model.device)
        image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        n_image_tokens = int((inputs["input_ids"] == image_token_id).sum().item())
        preprocess_ms = (time.perf_counter() - t_prep0) * 1000.0

        # Stage 2: Prefill Top-5 Logits 可解释性探针 + 自回归解码
        t_inf0 = time.perf_counter()
        with torch.inference_mode():
            prefill_out = self.model(**inputs, use_cache=True)
            probs = torch.softmax(prefill_out.logits[0, -1, :].float(), dim=-1)
            top5_p, top5_id = torch.topk(probs, k=5)

            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t_inf0) * 1000.0

        prefill_top5 = [
            {
                "token_id": int(tid),
                "token": self.processor.tokenizer.decode([int(tid)]),
                "prob": round(float(p), 6),
            }
            for tid, p in zip(top5_id.tolist(), top5_p.tolist())
        ]

        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)

        # Stage 3: 输出解析与（可选）离线参考真值误差
        pred_fl = parse_traj(raw_text)
        parsed_ok = pred_fl is not None
        fallback_used = False
        if not parsed_ok:
            # 工程安全兜底：解析失败时按当前车速保守直行减速，绝不崩溃
            fallback_used = True
            t_arr = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float32)
            v_safe = max(0.0, float(speed_mps))
            dist = np.maximum(0.0, v_safe * t_arr - 0.5 * 1.5 * (t_arr ** 2))
            pred_fl = np.stack([dist, np.zeros_like(dist)], axis=1)

        waypoints_fl = np.round(pred_fl, 4).tolist()
        waypoints_official = np.round(np.stack([-pred_fl[:, 1], pred_fl[:, 0]], axis=1), 4).tolist()

        offline_eval = None
        if gt_waypoints_fl is not None:
            l2 = np.linalg.norm(pred_fl - gt_waypoints_fl, axis=1)
            offline_eval = {
                "gt_waypoints_fl": np.round(gt_waypoints_fl, 4).tolist(),
                "per_waypoint_l2_m": np.round(l2, 4).tolist(),
                "ade_m": round(float(l2.mean()), 4),
                "fde_m": round(float(l2[-1]), 4),
            }

        # Stage 4: 下游电控解算 (CubicSpline + Pure Pursuit + 2D Bicycle MPC + 0.4g 安全校验) + CAM_FRONT 3D 平铺投影
        t_ctrl0 = time.perf_counter()
        stage4_control = compute_control_and_projection(
            pred_fl=pred_fl,
            speed_mps=speed_mps,
            wheelbase=wheelbase,
            steer_ratio=steer_ratio,
            calib=calib,
            gt_waypoints_fl=gt_waypoints_fl,
        )
        control_ms = (time.perf_counter() - t_ctrl0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        adapter_label, _ = ADAPTER_REGISTRY[self.adapter_key]
        return {
            "meta": {
                "adapter_key": self.adapter_key,
                "adapter_label": adapter_label,
                "ablation": ablation,
                "max_pixels": self.max_pixels,
                "preprocess_ms": round(preprocess_ms, 1),
                "inference_ms": round(inference_ms, 1),
                "control_ms": round(control_ms, 1),
                "total_ms": round(total_ms, 1),
            },
            "stage1_input": {
                "kinematics": {
                    "speed_mps": round(float(speed_mps), 4),
                    "speed_kmh": round(float(speed_mps) * 3.6, 2),
                    "vx_mps": round(float(vx), 4),
                    "vy_mps": round(float(vy), 4),
                    "yaw_rate_rad_s": round(float(yaw_rate), 4),
                    "mission_goal": mission_goal,
                },
                "input_ids_shape": list(inputs["input_ids"].shape),
                "pixel_values_shape": list(inputs["pixel_values"].shape),
                "image_grid_thw": inputs["image_grid_thw"].tolist(),
                "n_image_tokens": n_image_tokens,
                "prompt_text": prompt_text,
            },
            "stage2_inference": {
                "generated_tokens": int(len(gen_ids)),
                "raw_text": raw_text,
                "prefill_top5": prefill_top5,
            },
            "stage3_trajectory": {
                "parsed_ok": parsed_ok,
                "fallback_used": fallback_used,
                "waypoints_fl": waypoints_fl,
                "waypoints_official": waypoints_official,
                "offline_eval": offline_eval,
            },
            "stage4_control": stage4_control,
        }


def main():
    ap = argparse.ArgumentParser(description="FSDrive 端到端推理与底盘控制闭环 CLI")
    ap.add_argument("--val_data", default=LOCAL_VAL)
    ap.add_argument("--image_root", default=LOCAL_IMAGE_ROOT)
    ap.add_argument("--index", type=int, default=35, help="从验证集选取现场输入 (默认 #35)")
    ap.add_argument("--adapter", default="p4", choices=list(ADAPTER_REGISTRY.keys()))
    ap.add_argument("--ablation", default="none", choices=["none", "swap", "black", "drop_hints"])
    ap.add_argument("--swap_index", type=int, default=172, help="ablation=swap 时的对调样本下标")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--json_out", default=None, help="可选：保存结构化 JSON 结果")
    args = ap.parse_args()

    with open(args.val_data, "r", encoding="utf-8") as f:
        val = json.load(f)
    item = val[args.index]
    kin = extract_kinematics_from_item(item)
    img_paths = remap_images(item["images"], args.image_root)
    swap_paths = remap_images(val[args.swap_index]["images"], args.image_root) if args.ablation == "swap" else None
    gt = parse_traj(item.get("label"))

    planner = FSDriveEndToEndPlanner(adapter_key=args.adapter, max_pixels=args.max_pixels)
    res = planner.predict_and_control(
        images_or_paths=img_paths,
        speed_mps=kin["speed_mps"],
        vx=kin["vx_mps"],
        vy=kin["vy_mps"],
        yaw_rate=kin["yaw_rate_rad_s"],
        mission_goal=kin["mission_goal"],
        ablation=args.ablation,
        swap_images_or_paths=swap_paths,
        gt_waypoints_fl=gt,
    )

    print("=" * 84)
    print(f"[FSDrive E2E] index={args.index} id={item['id']} | adapter={args.adapter} | ablation={args.ablation}")
    print(f"[Timing] preprocess={res['meta']['preprocess_ms']}ms | infer={res['meta']['inference_ms']}ms | "
          f"control={res['meta']['control_ms']}ms | total={res['meta']['total_ms']}ms")
    s1_kin = res['stage1_input']['kinematics']
    print(f"[Stage1] input_ids={res['stage1_input']['input_ids_shape']} | pixel_values={res['stage1_input']['pixel_values_shape']} | "
          f"v0={s1_kin['speed_mps']:.2f} m/s ({s1_kin['speed_kmh']:.1f} km/h)")
    print(f"[Stage2] Top-1={res['stage2_inference']['prefill_top5'][0]} | tokens={res['stage2_inference']['generated_tokens']}")
    print(f"[Stage3] {res['stage2_inference']['raw_text']}")
    if res["stage3_trajectory"]["offline_eval"]:
        ev = res["stage3_trajectory"]["offline_eval"]
        print(f"         Offline GT ADE={ev['ade_m']:.4f}m | FDE={ev['fde_m']:.4f}m")
    pp = res["stage4_control"]["pure_pursuit"]
    mpc = res["stage4_control"]["mpc"]
    print(f"[Stage4] PurePursuit Ld={pp['lookahead_dist_m']}m delta={pp['delta_deg']:+.2f}° (SW={pp['steer_wheel_deg']:+.1f}°) | "
          f"MPC err={mpc['mean_track_err_m']}m")
    print(f"[CAN TX] {json.dumps(res['stage4_control']['can_packet'], ensure_ascii=False)}")
    print("=" * 84)

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"[ok] wrote {args.json_out}")


if __name__ == "__main__":
    main()
