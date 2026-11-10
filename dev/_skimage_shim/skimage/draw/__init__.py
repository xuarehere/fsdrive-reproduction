"""skimage.draw.polygon 的本地等价实现（不改动官方脚本）。

为什么需要
----------
官方评测脚本 `tools/evaluation/metric_stp3.py` / `metric_uniad.py` 顶层
`from skimage.draw import polygon`，而本机与远程环境都没装 scikit-image，
导致官方 `evaluation.py` 无法运行（v9 指标当时是用自写脚本算的 L2，
collision 因此从未计算）。

语义对齐
--------
skimage.draw.polygon 的行为是：
  1. 先把多边形顶点四舍五入（round-half-to-even）到整数像素坐标；
  2. 在顶点的包围盒内，对每个整数 (row, col) 做 even-odd 射线法判断，
     **边界上的像素算作在多边形内**。

本实现按上述语义复刻。对本仓库的场景（ego box 在 BEV 像素空间里是
轴对齐矩形），两者结果完全一致。

用途边界
--------
- **L2 类指标**：与 skimage 无关，本实现的正确性不影响 L2 数字；
- **collision 指标**：依赖像素边界规则，理论上与官方 skimage 可能存在
  个别边界像素差异 → 本地产出的 collision 数字标注为「本机近似」。
  若需要严格对齐，装上 scikit-image 后重跑即可（脚本 `dev/recompute_official_metrics.py`）。

用法
----
    PYTHONPATH=dev/_skimage_shim python dev/recompute_official_metrics.py
"""

import numpy as np

__all__ = ["polygon"]


def _round_half_to_even(a):
    """numpy.round 本身就是 round-half-to-even，与 skimage 的 _round_half_to_even 一致。"""
    return np.round(np.asarray(a, dtype=np.float64))


def _on_segment(px, py, x0, y0, x1, y1):
    """点 (px,py) 是否在线段 (x0,y0)-(x1,y1) 上（含端点）。"""
    cross = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)
    if abs(cross) > 1e-9:
        return False
    return (min(x0, x1) - 1e-9 <= px <= max(x0, x1) + 1e-9
            and min(y0, y1) - 1e-9 <= py <= max(y0, y1) + 1e-9)


def _point_in_polygon(r, c, pr, pc):
    """整数点 (r, c) 是否在多边形内（边界算在内）。"""
    n = len(pr)
    if n < 3:
        return False
    # 边界判定
    for i in range(n):
        j = (i - 1) % n
        if _on_segment(r, c, pr[j], pc[j], pr[i], pc[i]):
            return True
    # even-odd 射线法
    inside = False
    for i in range(n):
        j = (i - 1) % n
        if (pc[i] > c) != (pc[j] > c):
            x_int = (pr[j] - pr[i]) * (c - pc[i]) / (pc[j] - pc[i]) + pr[i]
            if r < x_int:
                inside = not inside
    return inside


def polygon(r, c, shape=None):
    """生成多边形内像素的坐标，返回 (rr, cc)。

    参数
    ----
    r, c : array_like
        多边形顶点的行/列坐标（可为浮点，会先 round-half-to-even 到整数像素）。
    shape : tuple, optional
        图像形状，用于裁剪输出范围。

    返回
    ----
    rr, cc : ndarray
        多边形内像素的行/列坐标。
    """
    pr = _round_half_to_even(r)
    pc = _round_half_to_even(c)

    if len(pr) < 3:
        empty = np.array([], dtype=np.intp)
        return empty, empty.copy()

    minr, maxr = int(pr.min()), int(pr.max())
    minc, maxc = int(pc.min()), int(pc.max())

    rr_list = []
    cc_list = []
    for rr in range(minr, maxr + 1):
        for cc in range(minc, maxc + 1):
            if _point_in_polygon(float(rr), float(cc), pr, pc):
                rr_list.append(rr)
                cc_list.append(cc)

    rr = np.array(rr_list, dtype=np.intp)
    cc = np.array(cc_list, dtype=np.intp)

    if shape is not None:
        rr = rr[(rr >= 0) & (rr < shape[0])]
        cc = cc[(cc >= 0) & (cc < shape[1])]
    return rr, cc
