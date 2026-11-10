"""pytorch_lightning.metrics.metric.Metric 的本地最小实现。

为什么需要
----------
官方评测脚本 `tools/evaluation/metric_stp3.py` / `metric_uniad.py` 继承自
`pytorch_lightning.metrics.metric.Metric`，而本机/远程环境没装 pytorch_lightning，
导致官方 `evaluation.py` 无法运行（collision 指标因此从未被计算过）。

语义对齐
--------
本仓库用到的 Lightning Metric 语义只有三件事：
  1. `add_state(name, default, dist_reduce_fx="sum")` 注册一个累加型状态；
  2. 状态属性可以直接 `+=` 累加（单进程下 dist_reduce_fx="sum" 就是普通求和）；
  3. `compute()` 由子类自己实现，本类不参与。

本实现保留 `Metric` 为 `torch.nn.Module` 的子类 —— 这是必须的，因为
`metric_stp3.py` 里 `self.dx = nn.Parameter(...)` 依赖 nn.Module 的属性注册机制。

**数值等价性**：单进程下 Lightning 的 dist_reduce_fx="sum" 与本实现的
普通累加完全等价；官方脚本中 `update()` 被子类重写并直接对状态做 `+=`，
绕过了 Lightning 的内部缓存机制，因此本 shim 不改变任何数值。

用法
----
    PYTHONPATH=dev/_skimage_shim python dev/recompute_official_metrics.py
"""

import torch
from torch import nn

__all__ = ["Metric"]


class Metric(nn.Module):
    """Metric 的最小本地实现，仅覆盖本仓库用到的部分。"""

    def __init__(self, **kwargs):
        super().__init__()
        # 兼容 Lightning 的构造参数（本仓库只传 compute_on_step）
        self._defaults = {}

    def add_state(self, name, default=None, dist_reduce_fx=None, persistent=False):
        """注册一个累加型状态。"""
        value = default if default is not None else torch.tensor(0)
        if isinstance(value, torch.Tensor):
            value = value.clone().detach()
        self._defaults[name] = value
        # nn.Module.__setattr__ 对普通 tensor 走 object.__setattr__，安全
        setattr(self, name, value)
        return None

    def forward(self, *args, **kwargs):
        """与 Lightning 的 Metric.forward 一致：调用 update() 再返回 compute()。"""
        self.update(*args, **kwargs)
        return self.compute()

    def reset(self):
        for name, value in self._defaults.items():
            setattr(self, name, value.clone().detach() if isinstance(value, torch.Tensor) else value)
