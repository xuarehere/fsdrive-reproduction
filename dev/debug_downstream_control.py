"""FSDrive 下游工业级底盘电控解算与安全校验单步调试脚本 (纯 CPU, 0 显存)。

演示核心闭环：
  VLA 输出 (6, 2) 离散路点  ──►  坐标系规范校验 (forward, left)
                            ──►  CubicSpline 连续轨迹插值 (20Hz)
                            ──►  Pure Pursuit 几何前瞻转向角解算
                            ──►  2D 运动学自行车模型 MPC 纵横联合优化
                            ──►  物理极限/摩擦圆校验与底盘 CAN 帧封包

用法：
  python dev/debug_downstream_control.py --index 35
  python dev/debug_downstream_control.py --index 35 --source p4
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from debug_infer_local import LOCAL_V8, LOCAL_VAL, REPO_ROOT, load_v8_map, parse_traj  # noqa: E402

LOCAL_P4_PREDS = os.path.join(REPO_ROOT, "results", "val_p4_grounded_4416", "preds.jsonl")


def load_p4_map(path):
    """读取 P4 视觉接地模型预测结果字典。"""
    return load_v8_map(path)


def fit_continuous_trajectory(waypoints_fl, dt_sim=0.05):
    """将 0.5s 间隔的 6 个 (forward, left) 路点插值为高频连续参考曲线。

    参数:
      waypoints_fl: shape=(6, 2), 列0为车头前向 forward (m), 列1为车左向 left (m)
    """
    t_pts = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)
    pts_with_origin = np.vstack([np.zeros((1, 2), dtype=np.float64), waypoints_fl.astype(np.float64)])

    # BREAKPOINT-PHASE-4A: 检查局部坐标系 pts_with_origin (0.0s 到 3.0s 的前向与左向位移)
    cs_x = CubicSpline(t_pts, pts_with_origin[:, 0], bc_type="natural")
    cs_y = CubicSpline(t_pts, pts_with_origin[:, 1], bc_type="natural")

    t_dense = np.arange(0.0, 3.0 + 1e-9, dt_sim)
    x_dense = cs_x(t_dense)
    y_dense = cs_y(t_dense)
    vx_dense = cs_x(t_dense, 1)
    vy_dense = cs_y(t_dense, 1)
    v_dense = np.hypot(vx_dense, vy_dense)
    yaw_dense = np.arctan2(vy_dense, vx_dense)
    return {
        "t": t_dense,
        "x": x_dense,
        "y": y_dense,
        "v": v_dense,
        "yaw": yaw_dense,
        "cs_x": cs_x,
        "cs_y": cs_y,
    }


def compute_pure_pursuit_steering(traj_dense, v0, wheelbase=2.588):
    """基于动态前瞻距离计算 Pure Pursuit 曲率与阿克曼前轮转角。"""
    # 前瞻距离随当前车速自适应放缩 (nuScenes 采集车轴距约 2.588 m)
    lookahead_dist = max(3.0, 0.8 * v0)
    dists = np.hypot(traj_dense["x"], traj_dense["y"])
    cand = np.where(dists >= lookahead_dist)[0]
    target_idx = int(cand[0]) if len(cand) > 0 else len(dists) - 1

    tx = float(traj_dense["x"][target_idx])
    ty = float(traj_dense["y"][target_idx])
    ld = max(math.hypot(tx, ty), 1e-3)
    alpha = math.atan2(ty, tx)
    kappa = 2.0 * math.sin(alpha) / ld
    delta_rad = math.atan(kappa * wheelbase)

    # BREAKPOINT-PHASE-4B: 观察前瞻目标点 (tx, ty)、航向偏差 alpha、曲率 kappa 与阿克曼转角 delta_rad
    return {
        "lookahead_dist_m": ld,
        "target_xy": (tx, ty),
        "alpha_deg": math.degrees(alpha),
        "kappa_1pm": kappa,
        "delta_deg": math.degrees(delta_rad),
    }


def bicycle_rollout(controls, v0, wheelbase=2.588, dt_wp=0.5, substeps=5):
    """利用 2D 运动学自行车模型沿 6 个 0.5s 区间前向推演车辆位姿。"""
    n_steps = len(controls) // 2
    accels = controls[:n_steps]
    deltas = controls[n_steps:]

    x, y, psi, v = 0.0, 0.0, 0.0, float(v0)
    dt_sub = dt_wp / substeps
    states = []
    for k in range(n_steps):
        a = float(accels[k])
        delta = float(deltas[k])
        for _ in range(substeps):
            x += v * math.cos(psi) * dt_sub
            y += v * math.sin(psi) * dt_sub
            psi += (v / wheelbase) * math.tan(delta) * dt_sub
            v = max(0.0, v + a * dt_sub)
        states.append((x, y, psi, v))
    return np.array(states, dtype=np.float64), accels, deltas


def solve_kinematic_mpc(waypoints_fl, v0, wheelbase=2.588, max_delta_deg=35.0):
    """求解 6 步运动学自行车 MPC，得到每 0.5s 区间最优加速度 a(t) 与前轮转角 delta(t)。"""
    n_steps = len(waypoints_fl)
    max_delta_rad = math.radians(max_delta_deg)
    ref = waypoints_fl.astype(np.float64)

    def cost_fn(u):
        states, accels, deltas = bicycle_rollout(u, v0, wheelbase=wheelbase)
        pos_err = np.sum((states[:, :2] - ref) ** 2)
        effort = 0.02 * np.sum(accels ** 2) + 0.25 * np.sum(deltas ** 2)
        smooth = 0.08 * np.sum(np.diff(accels) ** 2) + 0.6 * np.sum(np.diff(deltas) ** 2)
        return float(10.0 * pos_err + effort + smooth)

    u0 = np.zeros(2 * n_steps, dtype=np.float64)
    bounds = [(-5.0, 3.0)] * n_steps + [(-max_delta_rad, max_delta_rad)] * n_steps
    res = minimize(cost_fn, u0, method="L-BFGS-B", bounds=bounds)
    states, accels, deltas = bicycle_rollout(res.x, v0, wheelbase=wheelbase)

    # BREAKPOINT-PHASE-4C: 观察 MPC 收敛误差、6步轨迹跟踪残差与最优控制量 accels / deltas
    return states, accels, deltas, res


def evaluate_safety_and_can(states, accels, deltas, steer_ratio=15.0, wheelbase=2.588, a_lat_limit=3.92):
    """执行摩擦圆/舒适度极限检查并生成首帧底盘 CAN 控制指令。"""
    rows = []
    all_safe = True
    for k in range(len(states)):
        x, y, psi, v = states[k]
        a = float(accels[k])
        d_rad = float(deltas[k])
        d_deg = math.degrees(d_rad)
        sw_deg = d_deg * steer_ratio
        kappa = math.tan(d_rad) / wheelbase
        a_lat = (v ** 2) * kappa
        safe = (abs(a_lat) <= a_lat_limit) and (-5.0 <= a <= 3.0)
        all_safe = all_safe and safe
        rows.append({
            "t": 0.5 * (k + 1),
            "x_fwd": float(x),
            "y_left": float(y),
            "v_mps": float(v),
            "accel_mps2": a,
            "delta_deg": d_deg,
            "steer_wheel_deg": sw_deg,
            "a_lat_mps2": float(a_lat),
            "safe": safe,
        })

    cmd0 = rows[0]
    throttle_pct = max(0.0, min(100.0, (cmd0["accel_mps2"] / 3.0) * 100.0))
    brake_pct = max(0.0, min(100.0, (-cmd0["accel_mps2"] / 5.0) * 100.0))
    can_packet = {
        "steer_wheel_angle_deg": round(cmd0["steer_wheel_deg"], 2),
        "throttle_pedal_pct": round(throttle_pct, 1),
        "brake_pressure_pct": round(brake_pct, 1),
        "safety_envelope_pass": all_safe,
    }
    # BREAKPOINT-PHASE-4D: 查看底盘 CAN 控制报文 can_packet 与全时域安全核验表 rows
    return rows, can_packet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_data", default=LOCAL_VAL)
    ap.add_argument("--v8_results", default=LOCAL_V8)
    ap.add_argument("--p4_results", default=LOCAL_P4_PREDS)
    ap.add_argument("--index", type=int, default=35)
    ap.add_argument("--source", default="v8", choices=["gt", "v8", "p4"])
    ap.add_argument("--wheelbase", type=float, default=2.588, help="nuScenes 采集车轴距 (m)")
    ap.add_argument("--steer_ratio", type=float, default=15.0, help="方向盘传动比")
    args = ap.parse_args()

    val = json.load(open(args.val_data, "r", encoding="utf-8"))
    item = val[args.index]
    v0 = float(item.get("debug_speed") or 0.0)

    if args.source == "gt":
        traj = parse_traj(item.get("label"))
    elif args.source == "v8":
        v8_map = load_v8_map(args.v8_results)
        traj = parse_traj(v8_map[item["id"]]["predict"]) if item["id"] in v8_map else parse_traj(item.get("label"))
    else:
        p4_map = load_p4_map(args.p4_results)
        traj = parse_traj(p4_map[item["id"]]["predict"]) if item["id"] in p4_map else parse_traj(item.get("label"))

    print("=" * 84)
    print(f"[STAGE 4 · DOWNSTREAM CHASSIS CONTROL] sample index={args.index} id={item['id']}")
    print(f"轨迹来源={args.source} | 初始车速 v0={v0:.2f} m/s ({v0 * 3.6:.1f} km/h) | 轴距={args.wheelbase} m")
    print("  [目标 Goal]    弥合离散几何坐标与实车机械执行器鸿沟，算出满足安全极限的控制律")
    print("  [输入 Input]   0.5s离散路点(6,2) (forward,left) + 车速v0 + 轴距2.588m/转向比15:1")
    print("  [处理 Process] CubicSpline插值(20Hz) -> Pure Pursuit几何前瞻 -> 2D自行车MPC -> 摩擦圆校验")
    print("  [输出 Output]  连续前轮转角δ(t)、方向盘转角δ_sw(t)、加速度a(t)与模拟底盘CAN控制帧")
    print("=" * 84)

    traj_dense = fit_continuous_trajectory(traj)
    pp = compute_pure_pursuit_steering(traj_dense, v0, wheelbase=args.wheelbase)
    print("\n[4.1 Pure Pursuit 单步前瞻控制]")
    print(f"     前瞻距离 Ld={pp['lookahead_dist_m']:.2f} m -> 目标点 (fwd={pp['target_xy'][0]:.2f}m, left={pp['target_xy'][1]:.2f}m)")
    print(f"     航向偏差 alpha={pp['alpha_deg']:+.2f} deg -> 曲率 kappa={pp['kappa_1pm']:+.4f} 1/m")
    print(f"     前轮转角 delta={pp['delta_deg']:+.2f} deg (方向盘转角={pp['delta_deg'] * args.steer_ratio:+.1f} deg)")

    states, accels, deltas, opt_res = solve_kinematic_mpc(traj, v0, wheelbase=args.wheelbase)
    track_err = np.linalg.norm(states[:, :2] - traj, axis=1)
    rows, can_packet = evaluate_safety_and_can(states, accels, deltas, steer_ratio=args.steer_ratio, wheelbase=args.wheelbase)

    print(f"\n[4.2 2D 运动学自行车 MPC 跟踪结果] (优化成功={opt_res.success}, 平均跟踪误差={track_err.mean():.4f} m)")
    print(f"  {'t(s)':>5} | {'参考(fwd,left)':>18} | {'MPC跟踪(fwd,left)':>19} | {'v(m/s)':>7} | {'a(m/s2)':>8} | {'前轮δ(°)':>8} | {'方向盘(°)':>9} | {'横向a(m/s2)':>11}")
    print("  " + "-" * 102)
    for k, r in enumerate(rows):
        ref_str = f"({traj[k,0]:5.2f},{traj[k,1]:5.2f})"
        mpc_str = f"({r['x_fwd']:5.2f},{r['y_left']:5.2f})"
        print(f"  {r['t']:5.1f} | {ref_str:>18} | {mpc_str:>19} | {r['v_mps']:7.2f} | "
              f"{r['accel_mps2']:+8.2f} | {r['delta_deg']:+8.2f} | {r['steer_wheel_deg']:+9.1f} | {r['a_lat_mps2']:+11.2f}")

    print("\n[4.3 模拟下发到底盘 CAN 总线的即刻执行帧 (t=0)]")
    print("     " + json.dumps(can_packet, ensure_ascii=False))


if __name__ == "__main__":
    main()
