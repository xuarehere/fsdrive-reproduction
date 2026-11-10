# 可视化投影修正 — 技术文档

> 修正日期：2026-10-10 ~ 2026-10-12
> 影响范围：FSDrive A100 复现项目全部相机叠加图与 6 相机视频
> 结论：**7 个脚本使用了不含内参/外参的简化 pinhole，导致轨迹坍缩成地平线附近的一团。
> 已全部改为 nuScenes 真实标定。共 149 张图 + 7 段视频重新生成。**

---

## 1. 背景

用户报告 `01_real_cam_overlay.png` 中"轨迹打到真实图片上，全部拧到了一起"。

### 1.1 排查中的一个陷阱

初查时对比了 `results_viz_v8_full/01_real_cam_overlay.png`（简化投影）与新生成的同名文件，
两者同样坍缩，遂得出"没有 bug，只是图高差 5px"的错误结论。

实际上仓库里有**两个同名不同源**的相机叠加图：

| 文件 | 来源脚本 | 投影方式 | 当时状态 |
|---|---|---|---|
| `results_viz_v8_full/01_real_cam_overlay.png` | `viz_suite.py` | 简化 pinhole | ❌ 同样错误 |
| `results_viz_v8_paper/fig_cam_proper.png` | `viz_cam_*.py` | 真标定 | ✅ 用户记忆中"正确"的那张 |

**对照物选错导致漏判**。正确参照是 `fig_cam_proper.png`。

---

## 2. 根因

投影逻辑在仓库中被复制成 6 份**逐字节相同**的简化 pinhole：

```python
cx = img_w / 2
cy = img_h * 0.45      # 固定地平线
y_ref = 10.0
v_alpha = 220.0        # 硬编码垂直缩放
u_alpha = 100.0        # 硬编码水平缩放
v = cy + v_alpha * (1.0 / d - 1.0 / y_ref)
u = cx - u_alpha * lateral / d
```

该实现**既不含内参 `K`，也不含外参 `cs_rot` / `cs_trans`**，落点与真实相机几何无关。

后果可量化：`d ∈ [1, 40]` 时 `v ∈ [405, 425]` —— **40 m 的轨迹被压缩进约 20 px 的窄带**，
且悬在 `img_h * 0.45` 的假地平线上。这就是"拧成一团"的成因。

---

## 3. 四个 Bug

### Bug #1 — `viz_suite.py`（首轮修复）

`viz_real_camera_overlay` 与 `viz_6camera_mosaic` 使用简化投影。

- **新增** `NuSceneCamCalib` 类：`K @ (cs_rot.T @ (p_ego - cs_trans))`
- 两处调用改用真标定，并补 `w/img.size[0]`、`h/img.size[1]` 的 native→rendered 缩放
- 旧函数保留并标记 `DEPRECATED`（零调用）

### Bug #2 — 5 个同源脚本未被波及（本次主体）

修 `viz_suite.py` 时未审计其余持有相同缺陷副本的脚本：

| 脚本 | 调用点 | 受影响产出 |
|---|---|---|
| `viz_paper_style.py` | 3 处 | `fig3_qualitative_gallery` / `fig_speed_gallery` / `fig_scene_diversity` |
| `viz_poster.py` | 1 处 | `fig_poster_summary` |
| `viz_more_qualitative.py` | 1 处（`fig3_gallery` 单一入口驱动全部）| 43 张 |
| `infer_focused.py` | 2 处 | 48 张（24 `cam_*` + 24 `surround_*`）|
| `make_video.py` | 1 处 | 1 段 MP4 |

**根因是流程而非代码**：逻辑被复制 6 份，修 1 份漏 5 份。

### Bug #3 — `make_videos_v2.py` 两个独立缺陷

1. `get_cam_params` 硬编码 `sample['data']['CAM_FRONT']`，`project_ego_to_image` 无 `cam` 参数，
   但 `video_scene_progression` 渲染 6 个带 `CAM_*` 标题的面板 ——
   **前视投影被原样画到后视相机上**（后视本应看不到前向轨迹）
2. 把 native 像素直接画在已缩放到 height=800 的图上，**缺 native→rendered 缩放**

另：`viz_bev_v2.py` 的 `load_nuscenes_calib` 与 `proj_traj_to_cam_front_proper`
无条件返回 `None` 且从未被调用，但 docstring 声称"已改用真实标定" —— 已删除并改正声明。

### Bug #4 — 画图外点导致坐标轴溢出（修好投影后才显形）

验收 `01_real_cam_overlay.png` 时发现版式损坏：图像被压缩到面板上半部，下半部留白，
并飘着几个孤立标记点。

**投影本身是对的**（轨迹贴合路面、透视正确），问题出在旧代码的这段：

```python
if (~m).sum() >= 1:
    ax.plot(pts[~m, 0], pts[~m, 1], ...)   # 把图外的点也画上去
```

真标定下 t=0.5s 的点常常落在 v ≈ 1573（native 1600×900），远超画面高度。
把这些图外点画上去会触发 matplotlib autoscale，把坐标轴撑大到画面范围之外，
`imshow` 于是只占面板一部分。旧简化投影因为所有点都挤在地平线附近，**反而不会暴露此问题** ——
缺陷是被前一次修复"唤醒"的。

修法：不再绘制图外点，并显式锁定画面范围：

```python
ax.set_xlim(0, w); ax.set_ylim(h, 0)
```

涉及 `viz_suite.py`（`01_real_cam_overlay.png`）与
`viz_more_qualitative.py`（43 张 gallery）。其余脚本本就有 `set_xlim`
或只有单个叠加层，不受影响。

---

## 4. 修正方案

各脚本内嵌 `NuSceneCamCalib`（沿用仓库既有的"每脚本自带副本"惯例），调用点统一替换为：

```python
calib = get_cam_calib()          # 置于循环外，避免每帧重建 nuScenes 索引
native = calib.project_ego_to_image(traj, sample_token, cam)   # cam 默认 'CAM_FRONT'
sx, sy = w / float(img.size[0]), h / float(img.size[1])       # 按实际加载图缩放
pix = np.column_stack([native[:, 0] * sx, native[:, 1] * sy])
```

两个易漏点：

- **缩放一律用 `img.size`**，不可写死 1600×900 —— 5 个侧/后视相机原生分辨率与前视不同
- **NaN 防护**：`project_ego_to_image` 对相机背后的点返回 NaN。原代码多数 `ax.plot`
  完全无 NaN 判断，会静默丢线段。已在全部调用点补掩码。

**六相机场景**：`cam` 从**图片路径**解析而非按列表索引：

```python
cam = os.path.basename(img_path).split('__')[1]   # n015-...__CAM_FRONT__1533...jpg
```

---

## 5. 验证

### 5.1 投影等价性（强校验）

`viz_suite.py` 的 `NuSceneCamCalib` 与早已标定的 `viz_cam_v6.py::NuSceneHelper`
在同一批样本上的投影像素：

| 样本 | spd | maxdiff | v 跨度 | u 跨度 | v[0] → v[5] |
|---|---|---|---|---|---|
| 88a090c5 | 6.9 | **0.000000000** | 989.6 px | 170.9 px | 1573 → 583 |
| 5ee110d0 | 7.2 | **0.000000000** | 902.0 px | 176.0 px | 1482 → 580 |
| a6261bd8 | 7.4 | **0.000000000** | 1416.5 px | 184.9 px | 1993 → 577 |
| 684acda1 | 7.6 | **0.000000000** | 816.2 px | 175.1 px | 1388 → 572 |
| 20a871df | 7.8 | **0.000000000** | 779.3 px | 181.9 px | 1347 → 568 |

**投影像素逐位相同**，证明粘贴的实现与既有正确实现行为一致。

> 计划阶段曾设定"重生成图 MD5 == `fig_cam_proper.png`"作为闸门，
> 该判据**错误**：两脚本版式（710×2071 vs 788×2735）与选样策略（best+worst vs
> best+curved）不同，不可能逐字节一致。已改为投影像素级比对。

### 5.2 量化判据

| 判据 | 简化 pinhole | 真标定 |
|---|---|---|
| 40 m 轨迹的纵向跨度 | ~20 px | **780–1416 px** |
| 近点 → 远点的 v 变化 | 几乎不变 | **单调上升至地平线** |
| 透视收敛 | 线性（明显失真）| 远端横向更窄 |

### 5.3 目视验收

轨迹贴合路面、由近及远按透视收缩。低速度样本（spd<2）轨迹几不可见 —— 这是正确的：
该速度下 3 s 位移极小，部分点落到相机 FOV 之外或车身下方，经掩码正确过滤。

---

## 6. 解释器要求 ⚠️

`REPRODUCIBILITY.md` 与 `docs/VISUALIZATION_CATALOG.md` 原先指定：

```
/home/user/miniconda3/envs/qwen_pretrain/bin/python3
```

实测该解释器**无 nuscenes**：

```
ModuleNotFoundError: No module named 'nuscenes'
```

修正后所有相机叠加脚本需要：

```
/usr/bin/python3        # nuscenes OK, torch 2.4.1+cu121, matplotlib 3.5.3
```

本机 `/home/hdd4t/xujr/install/bin/python3.6` 有 numpy/matplotlib/PIL 但**无 nuscenes**，
因此标定图只能在服务器生成；本地仅能做语法检查（`py_compile`）。

---

## 7. 产出物

### 7.1 修改的代码

| 文件 | 改动 |
|---|---|
| `code/viz_suite.py` | 新增 `NuSceneCamCalib`；2 处改真标定；旧函数标 DEPRECATED |
| `code/viz_paper_style.py` | 3 处改真标定 + NaN 掩码 |
| `code/viz_poster.py` | 1 处 |
| `code/viz_more_qualitative.py` | 1 处（驱动全部 43 张）|
| `code/infer_focused.py` | 2 处，含 6 相机按路径取 cam |
| `code/make_video.py` | 6 相机按路径取 cam + 记录 native 尺寸 |
| `code/make_videos_v2.py` | 加 `cam` 参数 + 补缩放 + 删死代码 `update()` |
| `code/viz_bev_v2.py` | 删虚假标定声明与两个空壳函数 |

Bug #4 追加改动：`viz_suite.py` 与 `viz_more_qualitative.py` 停止绘制图外点，
并以 `set_xlim(0, w)` / `set_ylim(h, 0)` 锁定画面范围。

### 7.2 重新生成的图

| 目录 | 数量 |
|---|---|
| `results_v9_stp3_official/` | 34 PNG + 1 JSON |
| `results_viz_v8_more/` | 43 |
| `results_focused_viz/` | 73 |

### 7.3 服务器备份

`/nfs/xujr/py/fsdrive_a100_run/dev_backup_preprojfix`（修正前 `dev/` 的完整拷贝）

---

## 8. 后续建议

1. **抽取 `cam_calib.py` 公共模块。** 当前 `NuSceneCamCalib` 已在 6 个文件内重复。
   本次刻意不抽：若只把新增的 5 份改为公共模块，会形成"6 份内联 + 1 份公共 + 3 份旧副本"
   三套并存，比全改或全不改都糟。应作为独立提交统一迁移全部 14 个脚本。
2. ~~**加 CI 守卫。**~~ **已实施**：`sync_to_github.sh` 现会拒绝推送
   若 `code/*.py` 中出现 `v_alpha = 220.0` / `u_alpha = 100.0`；
   同时删除了 `viz_suite.py` 中那个标记 DEPRECATED 的零调用旧函数 ——
   留着缺陷的副本正是引发本次问题的陷阱。
3. **审查其他复制粘贴式修复。** 本次根因是"复制逻辑 + 局部修复"，
   建议排查仓库中是否还有同类"修一处漏 N 处"的情况。

---

## 9. 经验教训

1. **验证要选对参照物。** 拿"同样有 bug 的旧产物"当正确基线，会得出"没 bug"的假阴性结论。
   应交叉比对多个候选参照物，尤其是那些由**不同脚本**产出、但**语义相同**的图。
2. **视觉断言要有量化锚点。** "看起来拧成一团"若配上"纵向跨度 ~20px vs 780px"
   这类数字，就能迅速区分参数错误与投影错误。
3. **复制粘贴的代价是可预测的。** 同一逻辑存在 N 份副本时，修 1 份就必然漏 N−1 份。
   修完必须做全仓审计，而不是相信"我已经修好了"。
