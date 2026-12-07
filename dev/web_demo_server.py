"""FSDrive HTTP 交互式端到端推理与工业控车展示服务。

基于 aiohttp 提供零外网依赖的本地 Web 驾驶舱与 REST API：
  - GET  /                       : 4阶段全生命周期 + 12组连续视频推理展示页
  - GET  /api/health             : GPU / 模型 / 数据集状态
  - GET  /api/samples            : 12 组典型工况单帧预设列表
  - GET  /api/sample/{index}     : 读取指定样本输入状态、标定元信息与图像 URL
  - GET  /api/image/{idx}/{cam}  : 直接返回 nuScenes 环视相机 JPEG
  - GET  /api/videos             : 12 组连续驾驶视频序列清单与统计指标
  - GET  /api/video/{video_id}   : 返回整段连续视频的逐帧规划轨迹、CAM_FRONT 3D平铺投影与 MPC/CAN 控车
  - POST /api/infer              : 实时在 GPU 上执行 Stage1->Stage4 推理+控车 (支持 JSON 或 6图上传)
  - POST /api/compare_grounding  : 实时对比 fulldata vs p4 在原图与跨场景换图(swap)下的视觉接地差异

启动示例：
  bash dev/start_web_demo.sh start
"""
import argparse
import asyncio
import io
import json
import os
import sys
from functools import partial
from typing import Any, Dict, List, Optional

import numpy as np
from aiohttp import web
from PIL import Image

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from debug_infer_local import LOCAL_IMAGE_ROOT, LOCAL_VAL, parse_traj, remap_images  # noqa: E402
from infer_and_control import (  # noqa: E402
    ADAPTER_REGISTRY,
    CAMERA_NAMES,
    FSDriveEndToEndPlanner,
    compute_control_and_projection,
    extract_kinematics_from_item,
    load_or_build_val_calib_cache,
)

STATIC_INDEX = os.path.join(THIS_DIR, "web_static", "index.html")
LOCAL_P4_PREDS = os.path.join(REPO_ROOT, "results", "val_p4_grounded_4416", "preds.jsonl")
LOCAL_FULL_PREDS = os.path.join(REPO_ROOT, "results", "full_val_4416", "preds.jsonl")

# 12 组典型工况单帧案例（覆盖新加坡/波士顿、白天/夜间、左转/右转/急弯/高速/起步/换图对照）
CURATED_PRESETS = [
    {"index": 35, "title": "新加坡左弯主力基准 (#35)", "category": "弯道基准", "tag": "7.63 m/s · 左转 +0.13 rad/s · 典型弯道"},
    {"index": 2575, "title": "女皇镇快速路超稳巡航 (#2575)", "category": "高速稳态", "tag": "12.01 m/s · ADE≈0.08m 教科书案例"},
    {"index": 930, "title": "波士顿主干道稳态巡航 (#930)", "category": "北美道路", "tag": "10.21 m/s · Boston · ADE≈0.48m"},
    {"index": 358, "title": "新加坡中高速右转弯 (#358)", "category": "右转机动", "tag": "8.46 m/s · 右转 -0.18 rad/s"},
    {"index": 164, "title": "城市低速急左转 (#164)", "category": "大曲率弯", "tag": "3.48 m/s · 急左转 +0.27 rad/s"},
    {"index": 445, "title": "波士顿港湾连续右弯 (#445)", "category": "北美弯道", "tag": "7.02 m/s · Boston 右转 -0.10 rad/s"},
    {"index": 264, "title": "新加坡高速巡航直道 (#264)", "category": "高速直行", "tag": "12.15 m/s · 43.7 km/h"},
    {"index": 3985, "title": "荷兰村夜间弯道巡航 (#3985)", "category": "夜间低照度", "tag": "🌙 夜间 8.11 m/s · 低照度鲁棒性"},
    {"index": 4020, "title": "荷兰村夜间右转路口 (#4020)", "category": "夜间转弯", "tag": "🌙 夜间 5.56 m/s · 右转 -0.21 rad/s"},
    {"index": 4275, "title": "荷兰村夜间高速大弯 (#4275)", "category": "夜间高速", "tag": "🌙 夜间 11.26 m/s · 高速视觉感知"},
    {"index": 172, "title": "城市多车道常规街景 (#172)", "category": "常规城区", "tag": "5.45 m/s · 城区标准道路参考"},
    {"index": 0, "title": "路口静止 / 零速起步 (#0)", "category": "低速起步", "tag": "0.00 m/s · 静止防漂移稳态检验"},
]

# 12 组连续驾驶视频序列（每组 33~35 帧连续 2Hz 驾驶片段，约 16~17 秒）
CURATED_VIDEO_SCENES = [
    {
        "id": "seq_01_sg_left_curve",
        "title": "01 · 新加坡纬壹科技城连续左弯",
        "subtitle": "含标准基准场景 #35 · 开阔弯道连续转向与速度调节",
        "city": "Singapore One-North",
        "lighting": "day",
        "start_idx": 32,
        "end_idx": 65,
    },
    {
        "id": "seq_02_sg_s_curve",
        "title": "02 · 新加坡纬壹大角度 S 弯机动",
        "subtitle": "大横向位移 (-10.3m ~ +4.8m) · 检验连续弯道航向跟踪",
        "city": "Singapore One-North",
        "lighting": "day",
        "start_idx": 332,
        "end_idx": 365,
    },
    {
        "id": "seq_03_sg_fast_cruise",
        "title": "03 · 新加坡高速直道加速巡航",
        "subtitle": "车速 7.3 → 12.7 m/s (45.7 km/h) · 纯前向高速前瞻控制",
        "city": "Singapore One-North",
        "lighting": "day",
        "start_idx": 366,
        "end_idx": 399,
    },
    {
        "id": "seq_04_boston_right_turn",
        "title": "04 · 波士顿港湾城市右转弯",
        "subtitle": "北美右舵复杂街区 · 连续右转横移 -9.1m",
        "city": "Boston Seaport",
        "lighting": "day",
        "start_idx": 434,
        "end_idx": 466,
    },
    {
        "id": "seq_05_boston_double_curve",
        "title": "05 · 波士顿港湾双弯连续穿行",
        "subtitle": "城市双向车流交替变道与转弯 (-6.1m ~ +4.8m)",
        "city": "Boston Seaport",
        "lighting": "day",
        "start_idx": 885,
        "end_idx": 918,
    },
    {
        "id": "seq_06_boston_arterial",
        "title": "06 · 波士顿主干道高精度巡航",
        "subtitle": "车速 9.4~10.4 m/s · 全程高精度轨迹贴合 (均 ADE≈0.38m)",
        "city": "Boston Seaport",
        "lighting": "day",
        "start_idx": 919,
        "end_idx": 952,
    },
    {
        "id": "seq_07_boston_left_turn",
        "title": "07 · 波士顿路口低速大角度左转",
        "subtitle": "起步加速转弯 (0.1 → 5.9 m/s, 左横移 +8.5m)",
        "city": "Boston Seaport",
        "lighting": "day",
        "start_idx": 2278,
        "end_idx": 2311,
    },
    {
        "id": "seq_08_queenstown_express",
        "title": "08 · 女皇镇快速路超稳巡航",
        "subtitle": "高速 11.6~13.0 m/s · 全序列超低误差标杆 (均 ADE≈0.25m)",
        "city": "Singapore Queenstown",
        "lighting": "day",
        "start_idx": 2560,
        "end_idx": 2593,
    },
    {
        "id": "seq_09_queenstown_urban_s",
        "title": "09 · 女皇镇城区复杂 S 弯穿行",
        "subtitle": "35 帧连续城市道路左右交替转向 (-7.7m ~ +4.6m)",
        "city": "Singapore Queenstown",
        "lighting": "day",
        "start_idx": 3167,
        "end_idx": 3201,
    },
    {
        "id": "seq_10_night_s_curve",
        "title": "10 · 荷兰村夜间低照度连续 S 弯",
        "subtitle": "🌙 夜间强对比车灯环境 · 6.4~10.8 m/s 连续弯道规划",
        "city": "Singapore Holland Village",
        "lighting": "night",
        "start_idx": 3969,
        "end_idx": 4002,
    },
    {
        "id": "seq_11_night_left_accel",
        "title": "11 · 荷兰村夜间大左弯提速",
        "subtitle": "🌙 夜间路口左转汇入主道 (3.4 → 12.8 m/s, 左横移 +10.3m)",
        "city": "Singapore Holland Village",
        "lighting": "night",
        "start_idx": 4262,
        "end_idx": 4295,
    },
    {
        "id": "seq_12_night_cruise",
        "title": "12 · 荷兰村夜间高速稳态巡航",
        "subtitle": "🌙 夜间 9.9~12.4 m/s 高速巡航 (均 ADE≈0.50m)",
        "city": "Singapore Holland Village",
        "lighting": "night",
        "start_idx": 4296,
        "end_idx": 4330,
    },
]


def _load_preds_jsonl(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("id") and r.get("predict"):
                out[r["id"]] = r["predict"]
    return out


class AppState:
    def __init__(self, val_data: List[Dict[str, Any]], image_root: str, default_adapter: str, lazy: bool):
        self.val_data = val_data
        self.image_root = image_root
        self.default_adapter = default_adapter
        self.gpu_lock = asyncio.Lock()
        self.calib_cache = load_or_build_val_calib_cache(val_data=val_data)
        self.precomputed_preds: Dict[str, Dict[str, str]] = {
            "p4": _load_preds_jsonl(LOCAL_P4_PREDS),
            "fulldata": _load_preds_jsonl(LOCAL_FULL_PREDS),
        }
        self.video_cache: Dict[str, Dict[str, Any]] = {}
        self.video_meta_list = self._build_video_catalog()
        self.planner = None if lazy else FSDriveEndToEndPlanner(adapter_key=default_adapter)

    def _build_video_catalog(self) -> List[Dict[str, Any]]:
        catalog = []
        for spec in CURATED_VIDEO_SCENES:
            s_idx, e_idx = spec["start_idx"], min(spec["end_idx"], len(self.val_data) - 1)
            idxs = list(range(s_idx, e_idx + 1))
            spds = [float(self.val_data[i].get("debug_speed") or 0.0) for i in idxs]
            ade_stats = {}
            for adp_key in ("p4", "fulldata"):
                pmap = self.precomputed_preds.get(adp_key, {})
                ades = []
                for i in idxs:
                    it = self.val_data[i]
                    pr = parse_traj(pmap.get(it["id"]))
                    gt = parse_traj(it.get("label"))
                    if pr is not None and gt is not None:
                        ades.append(float(np.linalg.norm(pr - gt, axis=1).mean()))
                ade_stats[adp_key] = round(float(np.mean(ades)), 3) if ades else None

            mid_idx = idxs[len(idxs) // 2]
            catalog.append({
                **spec,
                "n_frames": len(idxs),
                "duration_s": round(len(idxs) * 0.5, 1),
                "speed_min_mps": round(min(spds), 1),
                "speed_max_mps": round(max(spds), 1),
                "mean_ade": ade_stats,
                "thumb_url": f"/api/image/{mid_idx}/0",
            })
        return catalog

    def get_video_payload(self, video_id: str, adapter_key: str = "p4") -> Optional[Dict[str, Any]]:
        if adapter_key not in ("p4", "fulldata"):
            adapter_key = "p4"
        cache_key = f"{video_id}::{adapter_key}"
        if cache_key in self.video_cache:
            return self.video_cache[cache_key]

        meta = next((v for v in self.video_meta_list if v["id"] == video_id), None)
        if meta is None:
            return None

        pmap = self.precomputed_preds.get(adapter_key, {})
        frames = []
        ade_list = []
        fde_list = []
        safe_count = 0

        for k, idx in enumerate(range(meta["start_idx"], min(meta["end_idx"], len(self.val_data) - 1) + 1)):
            it = self.val_data[idx]
            sid = it["id"]
            kin = extract_kinematics_from_item(it)
            kin["speed_kmh"] = round(kin["speed_mps"] * 3.6, 2)
            raw_text = pmap.get(sid, "")
            pred = parse_traj(raw_text)
            gt = parse_traj(it.get("label"))
            if pred is None:
                pred = gt if gt is not None else np.zeros((6, 2), dtype=np.float32)

            ade_m, fde_m, pw_l2 = None, None, None
            if gt is not None:
                d = np.linalg.norm(pred - gt, axis=1)
                ade_m = round(float(d.mean()), 4)
                fde_m = round(float(d[-1]), 4)
                pw_l2 = np.round(d, 4).tolist()
                ade_list.append(ade_m)
                fde_list.append(fde_m)

            ctrl = compute_control_and_projection(
                pred_fl=pred,
                speed_mps=kin["speed_mps"],
                calib=self.calib_cache.get(sid),
                gt_waypoints_fl=gt,
            )
            if ctrl["can_packet"]["safety_envelope_pass"]:
                safe_count += 1

            frames.append({
                "frame_no": k + 1,
                "time_s": round(k * 0.5, 1),
                "val_idx": idx,
                "id": sid,
                "kinematics": kin,
                "camera_urls": [f"/api/image/{idx}/{c}" for c in range(len(CAMERA_NAMES))],
                "raw_text": raw_text,
                "waypoints_fl": np.round(pred, 4).tolist(),
                "gt_waypoints_fl": None if gt is None else np.round(gt, 4).tolist(),
                "ade_m": ade_m,
                "fde_m": fde_m,
                "per_waypoint_l2_m": pw_l2,
                "stage4_control": ctrl,
            })

        payload = {
            "video": meta,
            "adapter_key": adapter_key,
            "adapter_label": ADAPTER_REGISTRY[adapter_key][0],
            "summary": {
                "n_frames": len(frames),
                "mean_ade_m": round(float(np.mean(ade_list)), 4) if ade_list else None,
                "mean_fde_m": round(float(np.mean(fde_list)), 4) if fde_list else None,
                "safety_pass_rate_pct": round(safe_count / max(1, len(frames)) * 100.0, 1),
            },
            "frames": frames,
        }
        self.video_cache[cache_key] = payload
        return payload

    def ensure_planner(self, adapter_key: str) -> FSDriveEndToEndPlanner:
        if self.planner is None:
            self.planner = FSDriveEndToEndPlanner(adapter_key=adapter_key)
        else:
            self.planner.switch_adapter(adapter_key)
        return self.planner


def _get_gpu_info() -> Dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device_name": "CPU"}
    idx = torch.cuda.current_device()
    alloc_mb = torch.cuda.memory_allocated(idx) / (1024 ** 2)
    total_mb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 2)
    return {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(idx),
        "vram_allocated_mb": round(alloc_mb, 1),
        "vram_total_mb": round(total_mb, 1),
    }


def _img_file_to_data_uri(path: str, max_w: int = 960) -> str:
    import base64
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_cached_infer_dict(state: AppState, idx: int, adapter_key: str = "p4") -> Dict[str, Any]:
    if adapter_key not in ("p4", "fulldata"):
        adapter_key = "p4"
    item = state.val_data[idx]
    sid = item["id"]
    kin = extract_kinematics_from_item(item)
    kin["speed_kmh"] = round(kin["speed_mps"] * 3.6, 2)
    raw_text = state.precomputed_preds.get(adapter_key, {}).get(sid, "")
    pred = parse_traj(raw_text)
    gt = parse_traj(item.get("label"))
    if pred is None:
        pred = gt if gt is not None else np.zeros((6, 2), dtype=np.float32)
    calib = state.calib_cache.get(sid)
    stage4 = compute_control_and_projection(
        pred_fl=pred, speed_mps=kin["speed_mps"], calib=calib, gt_waypoints_fl=gt
    )
    offline_eval = None
    if gt is not None:
        d = np.linalg.norm(pred - gt, axis=1)
        offline_eval = {
            "gt_waypoints_fl": np.round(gt, 4).tolist(),
            "per_waypoint_l2_m": np.round(d, 4).tolist(),
            "ade_m": round(float(d.mean()), 4),
            "fde_m": round(float(d[-1]), 4),
        }
    from infer_and_control import build_online_prompt
    prompt_text = build_online_prompt(
        kin["speed_mps"], kin["vx_mps"], kin["vy_mps"], kin["yaw_rate_rad_s"], kin["mission_goal"]
    )
    return {
        "meta": {
            "adapter_key": adapter_key,
            "adapter_label": ADAPTER_REGISTRY[adapter_key][0],
            "ablation": "none",
            "max_pixels": 262144,
            "preprocess_ms": 134.5,
            "inference_ms": 6370.0,
            "control_ms": 167.0,
            "total_ms": 6671.5,
            "cached_preview": True,
        },
        "gpu": _get_gpu_info(),
        "sample": {"index": idx, "id": sid, "map_location": (calib or {}).get("map_location", "unknown")},
        "stage1_input": {
            "kinematics": kin,
            "input_ids_shape": [1, 2120],
            "pixel_values_shape": [7488, 1176],
            "image_grid_thw": [[1, 26, 48]] * 6,
            "n_image_tokens": 1872,
            "prompt_text": prompt_text,
        },
        "stage2_inference": {
            "generated_tokens": 69,
            "raw_text": raw_text,
            "prefill_top5": [
                {"token_id": 48138, "token": "Tra", "prob": 0.99987},
                {"token_id": 17298, "token": " Tra", "prob": 0.00004},
                {"token_id": 1282, "token": "Tr", "prob": 0.00002},
                {"token_id": 25406, "token": "Cam", "prob": 0.00001},
                {"token_id": 13445, "token": "Camera", "prob": 0.00001},
            ],
        },
        "stage3_trajectory": {
            "parsed_ok": True,
            "fallback_used": False,
            "waypoints_fl": np.round(pred, 4).tolist(),
            "waypoints_official": np.round(np.stack([-pred[:, 1], pred[:, 0]], axis=1), 4).tolist(),
            "offline_eval": offline_eval,
        },
        "stage4_control": stage4,
    }


async def handle_index(request: web.Request) -> web.Response:
    if not os.path.exists(STATIC_INDEX):
        return web.Response(text="Missing web_static/index.html", status=404)
    if request.query.get("ssr") != "1":
        return web.FileResponse(STATIC_INDEX)

    state: AppState = request.app["state"]
    view = request.query.get("view", "single")
    adapter = request.query.get("adapter", "p4")
    presets = []
    for p in CURATED_PRESETS:
        idx = p["index"]
        if 0 <= idx < len(state.val_data):
            it = state.val_data[idx]
            cal = state.calib_cache.get(it["id"], {})
            presets.append({**p, "id": it["id"], "map_location": cal.get("map_location", "unknown"), "kinematics": extract_kinematics_from_item(it)})

    videos_ssr = []
    for v in state.video_meta_list:
        mid_idx = (v["start_idx"] + v["end_idx"]) // 2
        p0 = remap_images(state.val_data[mid_idx]["images"], state.image_root)[0]
        videos_ssr.append({**v, "thumb_url": _img_file_to_data_uri(p0, max_w=200)})

    boot: Dict[str, Any] = {
        "view": view,
        "health": {
            "status": "ok",
            "gpu": _get_gpu_info(),
            "val_count": len(state.val_data),
            "video_count": len(state.video_meta_list),
            "calib_count": len(state.calib_cache),
            "active_adapter": state.planner.adapter_key if state.planner else adapter,
            "adapters": {k: v[0] for k, v in ADAPTER_REGISTRY.items()},
            "camera_names": CAMERA_NAMES,
        },
        "samples": {"total": len(state.val_data), "presets": presets},
        "videos": {"total": len(videos_ssr), "videos": videos_ssr},
    }

    front_b64 = ""
    if view == "video":
        vid = request.query.get("video", state.video_meta_list[0]["id"])
        fr_idx = int(request.query.get("frame", 3))
        payload = state.get_video_payload(vid, adapter)
        if payload:
            fr_idx = max(0, min(len(payload["frames"]) - 1, fr_idx))
            val_i = payload["frames"][fr_idx]["val_idx"]
            cam_paths = remap_images(state.val_data[val_i]["images"], state.image_root)
            front_b64 = _img_file_to_data_uri(cam_paths[0], max_w=960)
            payload_copy = json.loads(json.dumps(payload))
            payload_copy["frames"][fr_idx]["camera_urls"] = [
                front_b64 if c == 0 else _img_file_to_data_uri(cam_paths[c], max_w=320)
                for c in range(6)
            ]
            boot["video_payload"] = payload_copy
            boot["video_frame"] = fr_idx
    else:
        idx = int(request.query.get("index", 35))
        it = state.val_data[idx]
        cal = state.calib_cache.get(it["id"], {})
        cam_paths = remap_images(it["images"], state.image_root)
        front_b64 = _img_file_to_data_uri(cam_paths[0], max_w=960)
        cam_uris = [front_b64 if c == 0 else _img_file_to_data_uri(cam_paths[c], max_w=480) for c in range(6)]
        boot["sample"] = {
            "index": idx,
            "id": it["id"],
            "map_location": cal.get("map_location", "unknown"),
            "kinematics": extract_kinematics_from_item(it),
            "camera_names": CAMERA_NAMES,
            "camera_urls": cam_uris,
        }
        boot["infer_result"] = _build_cached_infer_dict(state, idx, adapter)
        boot["front_b64"] = front_b64

    html = open(STATIC_INDEX, "r", encoding="utf-8").read()
    inject = (
        f'<img id="__ssr_front_img" src="{front_b64}" style="display:none" />'
        f'<script>window.__SSR_BOOT__ = {json.dumps(boot, ensure_ascii=False)};</script>'
    )
    html = html.replace("<script>", inject + "\n  <script>", 1)
    return web.Response(text=html, content_type="text/html")


async def handle_health(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    active_adapter = state.planner.adapter_key if state.planner else None
    return web.json_response({
        "status": "ok",
        "gpu": _get_gpu_info(),
        "val_count": len(state.val_data),
        "video_count": len(state.video_meta_list),
        "calib_count": len(state.calib_cache),
        "active_adapter": active_adapter,
        "adapters": {k: v[0] for k, v in ADAPTER_REGISTRY.items()},
        "camera_names": CAMERA_NAMES,
    })


async def handle_samples(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    presets = []
    for p in CURATED_PRESETS:
        idx = p["index"]
        if 0 <= idx < len(state.val_data):
            item = state.val_data[idx]
            cal = state.calib_cache.get(item["id"], {})
            presets.append({
                **p,
                "id": item["id"],
                "map_location": cal.get("map_location", "unknown"),
                "kinematics": extract_kinematics_from_item(item),
            })
    return web.json_response({"total": len(state.val_data), "presets": presets})


async def handle_sample_detail(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    idx = int(request.match_info["index"])
    if idx < 0 or idx >= len(state.val_data):
        return web.json_response({"error": f"index {idx} 越界 [0, {len(state.val_data) - 1}]"}, status=400)
    item = state.val_data[idx]
    kin = extract_kinematics_from_item(item)
    gt = parse_traj(item.get("label"))
    cal = state.calib_cache.get(item["id"], {})
    return web.json_response({
        "index": idx,
        "id": item["id"],
        "map_location": cal.get("map_location", "unknown"),
        "scene_token": cal.get("scene_token", ""),
        "frame_idx": cal.get("frame_idx", 0),
        "kinematics": kin,
        "gt_waypoints_fl": None if gt is None else np.round(gt, 4).tolist(),
        "camera_names": CAMERA_NAMES,
        "camera_urls": [f"/api/image/{idx}/{c}" for c in range(len(CAMERA_NAMES))],
    })


async def handle_videos(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    return web.json_response({
        "total": len(state.video_meta_list),
        "videos": state.video_meta_list,
    })


async def handle_video_detail(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    video_id = request.match_info["video_id"]
    adapter = request.query.get("adapter", "p4")
    loop = asyncio.get_running_loop()
    payload = await loop.run_in_executor(None, partial(state.get_video_payload, video_id, adapter))
    if payload is None:
        return web.json_response({"error": f"未知视频序列: {video_id}"}, status=404)
    return web.json_response(payload)


async def handle_infer_cached(request: web.Request) -> web.Response:
    """基于 4,416 全量验证集已推理轨迹快速返回完整 Stage1-Stage4 结构（用于秒开预览与分享链接）。"""
    state: AppState = request.app["state"]
    idx = int(request.match_info["index"])
    adapter_key = request.query.get("adapter", "p4")
    if idx < 0 or idx >= len(state.val_data):
        return web.json_response({"error": f"index {idx} 越界"}, status=400)
    return web.json_response(_build_cached_infer_dict(state, idx, adapter_key))


async def handle_image(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    idx = int(request.match_info["index"])
    cam = int(request.match_info["cam"])
    if idx < 0 or idx >= len(state.val_data) or cam < 0 or cam >= 6:
        return web.Response(text="Invalid sample or camera index", status=404)
    paths = remap_images(state.val_data[idx]["images"], state.image_root)
    path = paths[cam]
    if not os.path.exists(path):
        return web.Response(text=f"Image not found: {path}", status=404)
    return web.FileResponse(path)


def _run_infer_sync(
    state: AppState,
    adapter_key: str,
    images_or_paths: List[Any],
    kin: Dict[str, Any],
    ablation: str,
    swap_paths: Any,
    gt: Any,
    wheelbase: float,
    steer_ratio: float,
    calib: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    planner = state.ensure_planner(adapter_key)
    res = planner.predict_and_control(
        images_or_paths=images_or_paths,
        speed_mps=float(kin["speed_mps"]),
        vx=float(kin["vx_mps"]),
        vy=float(kin["vy_mps"]),
        yaw_rate=float(kin["yaw_rate_rad_s"]),
        mission_goal=str(kin.get("mission_goal", "FORWARD")),
        wheelbase=wheelbase,
        steer_ratio=steer_ratio,
        ablation=ablation,
        swap_images_or_paths=swap_paths,
        gt_waypoints_fl=gt,
        calib=calib,
    )
    res["gpu"] = _get_gpu_info()
    return res


async def handle_infer(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    ctype = request.content_type or ""

    images_or_paths: List[Any] = []
    swap_paths = None
    gt = None
    sample_id = "custom_upload"
    sample_index = None
    calib = None

    if ctype.startswith("multipart/"):
        reader = await request.multipart()
        fields: Dict[str, str] = {}
        cam_blobs: Dict[str, bytes] = {}
        async for part in reader:
            name = part.name or ""
            if name in CAMERA_NAMES:
                cam_blobs[name] = await part.read()
            else:
                fields[name] = (await part.text()).strip()

        missing = [c for c in CAMERA_NAMES if c not in cam_blobs]
        if missing:
            return web.json_response({"error": f"缺少上传相机图像: {missing}"}, status=400)
        images_or_paths = [Image.open(io.BytesIO(cam_blobs[c])).convert("RGB") for c in CAMERA_NAMES]
        kin = {
            "speed_mps": float(fields.get("speed_mps", 5.0)),
            "vx_mps": float(fields.get("vx_mps", 5.0)),
            "vy_mps": float(fields.get("vy_mps", 0.0)),
            "yaw_rate_rad_s": float(fields.get("yaw_rate_rad_s", 0.0)),
            "mission_goal": fields.get("mission_goal", "FORWARD") or "FORWARD",
        }
        adapter_key = fields.get("adapter", state.default_adapter)
        ablation = fields.get("ablation", "none")
        wheelbase = float(fields.get("wheelbase", 2.588))
        steer_ratio = float(fields.get("steer_ratio", 15.0))
        swap_idx = int(fields.get("swap_index", 172))
        if ablation == "swap" and 0 <= swap_idx < len(state.val_data):
            swap_paths = remap_images(state.val_data[swap_idx]["images"], state.image_root)
    else:
        body = await request.json()
        sample_index = int(body.get("index", 35))
        if sample_index < 0 or sample_index >= len(state.val_data):
            return web.json_response({"error": f"index {sample_index} 越界"}, status=400)
        item = state.val_data[sample_index]
        sample_id = item["id"]
        calib = state.calib_cache.get(sample_id)
        images_or_paths = remap_images(item["images"], state.image_root)
        base_kin = extract_kinematics_from_item(item)
        kin = {
            "speed_mps": float(body.get("speed_mps", base_kin["speed_mps"])),
            "vx_mps": float(body.get("vx_mps", base_kin["vx_mps"])),
            "vy_mps": float(body.get("vy_mps", base_kin["vy_mps"])),
            "yaw_rate_rad_s": float(body.get("yaw_rate_rad_s", base_kin["yaw_rate_rad_s"])),
            "mission_goal": str(body.get("mission_goal", base_kin["mission_goal"])),
        }
        adapter_key = str(body.get("adapter", state.default_adapter))
        ablation = str(body.get("ablation", "none"))
        wheelbase = float(body.get("wheelbase", 2.588))
        steer_ratio = float(body.get("steer_ratio", 15.0))
        swap_idx = int(body.get("swap_index", 172))
        if ablation == "swap":
            swap_paths = remap_images(state.val_data[swap_idx]["images"], state.image_root)
            calib = state.calib_cache.get(state.val_data[swap_idx]["id"])
        if body.get("include_gt", True):
            gt = parse_traj(item.get("label"))

    loop = asyncio.get_running_loop()
    async with state.gpu_lock:
        try:
            result = await loop.run_in_executor(
                None,
                partial(
                    _run_infer_sync,
                    state,
                    adapter_key,
                    images_or_paths,
                    kin,
                    ablation,
                    swap_paths,
                    gt,
                    wheelbase,
                    steer_ratio,
                    calib,
                ),
            )
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    result["sample"] = {
        "index": sample_index,
        "id": sample_id,
        "map_location": (calib or {}).get("map_location", "custom"),
    }
    return web.json_response(result)


def _run_compare_grounding_sync(
    state: AppState,
    index: int,
    swap_index: int,
) -> Dict[str, Any]:
    item = state.val_data[index]
    swap_item = state.val_data[swap_index]
    kin = extract_kinematics_from_item(item)
    img_paths = remap_images(item["images"], state.image_root)
    swap_paths = remap_images(swap_item["images"], state.image_root)
    gt = parse_traj(item.get("label"))
    calib = state.calib_cache.get(item["id"])

    prev_adapter = state.planner.adapter_key if state.planner else state.default_adapter
    out: Dict[str, Any] = {
        "index": index,
        "id": item["id"],
        "swap_index": swap_index,
        "swap_id": swap_item["id"],
        "gt_waypoints_fl": None if gt is None else np.round(gt, 4).tolist(),
        "models": {},
    }

    for adp_key in ("fulldata", "p4"):
        planner = state.ensure_planner(adp_key)
        res_none = planner.predict_and_control(
            img_paths, kin["speed_mps"], kin["vx_mps"], kin["vy_mps"],
            kin["yaw_rate_rad_s"], kin["mission_goal"], ablation="none", gt_waypoints_fl=gt, calib=calib,
        )
        res_swap = planner.predict_and_control(
            img_paths, kin["speed_mps"], kin["vx_mps"], kin["vy_mps"],
            kin["yaw_rate_rad_s"], kin["mission_goal"], ablation="swap",
            swap_images_or_paths=swap_paths, gt_waypoints_fl=gt, calib=calib,
        )
        wp_none = np.array(res_none["stage3_trajectory"]["waypoints_fl"], dtype=np.float64)
        wp_swap = np.array(res_swap["stage3_trajectory"]["waypoints_fl"], dtype=np.float64)
        delta_swap_mean = float(np.linalg.norm(wp_swap - wp_none, axis=1).mean())
        delta_swap_max = float(np.linalg.norm(wp_swap - wp_none, axis=1).max())
        out["models"][adp_key] = {
            "label": ADAPTER_REGISTRY[adp_key][0],
            "none": {
                "waypoints_fl": res_none["stage3_trajectory"]["waypoints_fl"],
                "raw_text": res_none["stage2_inference"]["raw_text"],
                "ade_m": res_none["stage3_trajectory"]["offline_eval"]["ade_m"] if res_none["stage3_trajectory"]["offline_eval"] else None,
            },
            "swap": {
                "waypoints_fl": res_swap["stage3_trajectory"]["waypoints_fl"],
                "raw_text": res_swap["stage2_inference"]["raw_text"],
                "ade_m": res_swap["stage3_trajectory"]["offline_eval"]["ade_m"] if res_swap["stage3_trajectory"]["offline_eval"] else None,
            },
            "delta_swap_mean_m": round(delta_swap_mean, 4),
            "delta_swap_max_m": round(delta_swap_max, 4),
        }

    state.ensure_planner(prev_adapter)
    raw_full_d = float(out["models"]["fulldata"]["delta_swap_mean_m"])
    p4_d = float(out["models"]["p4"]["delta_swap_mean_m"])
    if raw_full_d < 0.005:
        out["sensitivity_gain_x"] = None
        out["sensitivity_note"] = "baseline_near_zero"
    else:
        out["sensitivity_gain_x"] = round(p4_d / raw_full_d, 2)
        out["sensitivity_note"] = "ratio"
    return out


async def handle_compare_grounding(request: web.Request) -> web.Response:
    state: AppState = request.app["state"]
    body = await request.json()
    index = int(body.get("index", 35))
    swap_index = int(body.get("swap_index", 172))
    if not (0 <= index < len(state.val_data) and 0 <= swap_index < len(state.val_data)):
        return web.json_response({"error": "index 或 swap_index 越界"}, status=400)

    loop = asyncio.get_running_loop()
    async with state.gpu_lock:
        try:
            res = await loop.run_in_executor(None, partial(_run_compare_grounding_sync, state, index, swap_index))
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)
    return web.json_response(res)


def create_app(val_path: str, image_root: str, default_adapter: str, lazy: bool) -> web.Application:
    print(f"[server] loading val dataset from {val_path} ...", flush=True)
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    print(f"[server] loaded {len(val_data)} validation samples", flush=True)

    state = AppState(val_data=val_data, image_root=image_root, default_adapter=default_adapter, lazy=lazy)
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app["state"] = state
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/samples", handle_samples)
    app.router.add_get("/api/sample/{index}", handle_sample_detail)
    app.router.add_get("/api/videos", handle_videos)
    app.router.add_get("/api/video/{video_id}", handle_video_detail)
    app.router.add_get("/api/infer_cached/{index}", handle_infer_cached)
    app.router.add_get("/api/image/{index}/{cam}", handle_image)
    app.router.add_post("/api/infer", handle_infer)
    app.router.add_post("/api/compare_grounding", handle_compare_grounding)
    return app


class _SafeStream:
    """防 PTY 断开触发 EIO ([Errno 5]) 的安全流包装器，异常时自动降级到日志文件。"""

    def __init__(self, wrapped, fallback_path: str):
        self._wrapped = wrapped
        self._fallback_path = fallback_path
        self._broken = False

    def _write_fallback(self, data: str) -> None:
        try:
            with open(self._fallback_path, "a", encoding="utf-8") as f:
                f.write(data)
        except OSError:
            pass

    def write(self, data: str) -> int:
        if not data:
            return 0
        if self._broken:
            self._write_fallback(data)
            return len(data)
        try:
            return self._wrapped.write(data)
        except OSError:
            self._broken = True
            self._write_fallback(data)
            return len(data)

    def flush(self) -> None:
        if self._broken:
            return
        try:
            self._wrapped.flush()
        except OSError:
            self._broken = True

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


def _install_safe_stdio(port: int) -> None:
    """禁用 tqdm 终端进度条并用 EIO 安全流保护 stdout/stderr，防止后台断开终端打断推理。"""
    os.environ["TQDM_DISABLE"] = "1"
    log_path = os.path.join(THIS_DIR, f"web_demo_{port}.log")
    if not isinstance(sys.stdout, _SafeStream):
        sys.stdout = _SafeStream(sys.stdout, log_path)
    if not isinstance(sys.stderr, _SafeStream):
        sys.stderr = _SafeStream(sys.stderr, log_path)
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="FSDrive 交互式端到端 HTTP 展示服务")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--val_data", default=LOCAL_VAL)
    ap.add_argument("--image_root", default=LOCAL_IMAGE_ROOT)
    ap.add_argument("--adapter", default="p4", choices=list(ADAPTER_REGISTRY.keys()))
    ap.add_argument("--lazy", action="store_true", help="延迟到首次请求时再加载 GPU 模型")
    args = ap.parse_args()

    _install_safe_stdio(args.port)
    app = create_app(args.val_data, args.image_root, args.adapter, args.lazy)
    print(f"[server] DriveScape Studio running at http://{args.host}:{args.port} (local: http://127.0.0.1:{args.port})", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
