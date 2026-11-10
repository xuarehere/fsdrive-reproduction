# VISUALIZATION_CATALOG.md — Index of All Figures and Videos

> Every figure and video generated for this project, with index and brief description.

---

## 📊 Figure Index (110+ files)

### A. Original `results_viz_v8_full/` (7 files from `viz_suite.py`)

| File | Description |
|------|------|
| `01_real_cam_overlay.png` | CAM_FRONT overlay, real nuScenes K + extrinsics (corrected 2026-10-10, see `docs/PROJECTION_FIX.md`) |
| `02_6camera_mosaic.png` | 6-camera surround view |
| `03_birdseye.png` | 16 BEV trajectories (best + worst) |
| `04_per_waypoint.png` | Per-waypoint L2, cumulative-avg, distribution |
| `05_speed_analysis.png` | Speed vs ADE scatter, pred vs GT, speed buckets |
| `06_paper_comparison.png` | ST-P3 + UniAD vs paper |
| `07_failure_modes.png` | Top 8 worst ADE + top 8 worst FDE |

### B. Paper-style `results_viz_v8_paper/` (26 files from `viz_paper_style.py` + `viz_extended.py` + `viz_individual.py`)

#### Paper-style figures (8 from viz_paper_style.py)
| File | Description |
|------|------|
| `fig3_qualitative_gallery.png` | Paper Fig 3 style: best/median/worst ADE |
| `fig_speed_gallery.png` | Speed-bucketed best ADE gallery |
| `fig_scene_diversity.png` | 6 different scenes best ADE |
| `fig_bev_detailed.png` | BEV with error decomposition (initial version) |
| `fig_error_cdf.png` | ADE/FDE cumulative distributions |
| `fig_error_decomposition.png` | Forward vs lateral error analysis |
| `fig_trajectory_shapes.png` | 24 BEV trajectory shapes by speed |
| `fig_executive_dashboard.png` | 6-panel dashboard |

#### Extended analysis (5 from viz_extended.py)
| File | Description |
|------|------|
| `fig_heatmap_speed_scene.png` | Scene × speed ADE heatmap |
| `fig_speed_accuracy.png` | Speed-conditional accuracy analysis |
| `fig_per_waypoint_ci.png` | Per-waypoint with 95% CI |
| `fig_correlation_matrix.png` | 13-metric correlation matrix |
| `fig_directional_error.png` | Direction-of-error analysis |

#### Individual figures (7 from viz_individual.py)
| File | Description |
|------|------|
| `individual_per_waypoint.png` | Per-waypoint alone |
| `individual_speed_bucket.png` | Speed bucket alone |
| `individual_paper_stp3.png` | ST-P3 vs paper alone |
| `individual_paper_uniad.png` | UniAD vs paper alone |
| `individual_speed_ade.png` | Speed vs ADE alone |
| `individual_error_cdf.png` | Error CDF alone |
| `individual_pred_vs_gt.png` | Pred vs GT displacement alone |

#### Fixed error analysis (5 from viz_error_fix.py)
| File | Description |
|------|------|
| `fix1_per_wp_axis.png` | Per-waypoint forward/lateral separately |
| `fix2_speed_bucket_axis.png` | Speed bucket × axis-error |
| `fix3_outliers.png` | Top-10 outliers + correlation analysis |
| `fix4_speed_error_scaling.png` | Speed vs absolute + relative error |
| `fix5_pred_bias.png` | Forward/lateral prediction bias |

#### Poster-style
| File | Description |
|------|------|
| `fig_poster_summary.png` | 4×6 poster-format executive summary |

### C. Multi-type galleries `results_viz_v8_more/` (43 files from `viz_more_qualitative.py`)

#### Best ADE galleries (10 files)
`best_ade_01.png` through `best_ade_10.png` — top 100 best ADE samples split into 10 groups of 12

#### Worst ADE galleries (10 files)
`worst_ade_01.png` through `worst_ade_10.png`

#### Speed galleries (10 files)
`speed_gallery_01.png` through `speed_gallery_10.png` — different bucket definitions

#### Scene galleries (4 files)
`scene_01.png` through `scene_04.png`

#### Failure mode galleries (9 files)
`failure_01_over_shoot_fwd.png`
`failure_02_under_shoot_fwd.png`
`failure_03_lateral_mismatch.png`
`failure_05_high_speed_driving.png`
`failure_06_shape_curve.png`
`failure_07_pred_bigger_than_gt.png`
`failure_08_pred_smaller_than_gt.png`
`failure_09_zero_speed_moving_gt.png`
`failure_10_mid_speed_high_error.png`

### D. CAM_FRONT batch `results_viz_cam_batch/` (104 files)

#### Combined galleries (10 files at root)
| File | Description | Samples |
|------|------|------|
| `01_best_ade_combined.png` | best ADE | 10 |
| `02_worst_ade_combined.png` | worst ADE | 10 |
| `03_speed_slow_combined.png` | speed < 2 m/s | 10 |
| `04_speed_medium_combined.png` | speed 2-5 m/s | 10 |
| `05_speed_fast_combined.png` | speed 5-10 m/s | 10 |
| `06_speed_veryfast_combined.png` | speed >= 10 m/s | 10 |
| `07_curved_combined.png` | high curvature | 10 |
| `08_scene_diversity_combined.png` | 10 different scenes | 4 |
| `09_over_shoot_combined.png` | forward over-shoot failures | 10 |
| `10_lateral_mismatch_combined.png` | curve direction errors | 10 |

#### Individual subdirectories (94 files)
Each type has a subdirectory with 10 (or 4 for scene_diversity) high-resolution 1600×900 PNGs.

Filename pattern: `{idx:02d}_id{sample_id[:8]}_ADE{ade:.2f}.png`

Examples:
- `01_best_ade/01_id0b478581_ADE0.06.png`
- `02_worst_ade/01_idc0869412_ADE2.55.png`
- `03_speed_slow/01_id02651ca2_ADE0.09.png`
- `07_curved/01_idc0869412_ADE0.42.png`

---

## 🎬 Video Index (7 files in `results_videos/`)

| File | Duration | Frames | Content |
|------|------|------|------|
| `video_bev_evolution.mp4` | 15s @ 2fps | 30 | BEV trajectory evolution through one scene (cumulative history) |
| `video_6camera_evolution.mp4` | 20s @ 1fps | 20 | 6-camera surround view through consecutive samples |
| `video_scene_progression.mp4` | 30s @ 1fps | 30 | 6-camera surround through 30 consecutive samples of largest scene |
| `video_speed_progression.mp4` | 12.5s @ 2fps | 25 | Samples sorted by speed: 0 → 12 m/s |
| `video_error_progression.mp4` | 12.5s @ 2fps | 25 | Samples sorted by ADE (best → worst) |
| `video_failure_progression.mp4` | 4s @ 1fps | 4 | 16 highest-ADE samples in 4 frames |
| `video_curve_progression.mp4` | 12.5s @ 2fps | 25 | Samples sorted by curvature: straight → turning |

---

## 🎯 How to choose the right figure

| Use case | Best figure |
|---|---|
| Paper submission (qualitative) | `results_viz_cam_batch/01_best_ade/*` |
| Paper submission (quantitative) | `results_viz_v8_paper/individual_paper_stp3.png` |
| Tech report (dashboard) | `results_viz_v8_paper/fig_executive_dashboard.png` |
| Failure investigation | `results_viz_cam_batch/09_over_shoot/*` |
| Speed-specific analysis | `results_viz_cam_batch/03-06_*/` |
| Demo video | `results_videos/video_scene_progression.mp4` |
| Quick overview | `results_viz_v8_paper/fig_poster_summary.png` |
| Latency check | `results_viz_v8_paper/individual_per_waypoint.png` |

---

## 🔄 How to regenerate any subset

```bash
cd /nfs/xujr/py/fsdrive_a100_run

# All figures (regenerates everything)
/usr/bin/python3 dev/viz_cam_indiv.py
/usr/bin/python3 dev/viz_suite.py
/usr/bin/python3 dev/viz_paper_style.py
/usr/bin/python3 dev/viz_extended.py
/usr/bin/python3 dev/viz_more_qualitative.py
/usr/bin/python3 dev/viz_poster.py
/usr/bin/python3 dev/viz_individual.py
/usr/bin/python3 dev/viz_error_fix.py
/usr/bin/python3 dev/viz_bev_v2.py

# All videos
/usr/bin/python3 dev/make_video.py
/usr/bin/python3 dev/make_videos_v2.py
```
