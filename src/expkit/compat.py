"""Vá tương thích cho RecBole 1.2.1 với torch/numpy mới.

Import module này ĐẦU TIÊN ở mọi entrypoint (trước khi import recbole):

    import expkit.compat  # noqa: F401

Các bản vá đều idempotent và chỉ áp dụng khi cần.
"""
from __future__ import annotations

import functools

import numpy as np
import torch

_APPLIED = False


def _torch_version() -> tuple[int, int]:
    major, minor = torch.__version__.split("+")[0].split(".")[:2]
    return int(major), int(minor)


def _patch_torch_load() -> None:
    """torch >= 2.6 đổi mặc định weights_only=True, làm RecBole không nạp lại
    được checkpoint (lưu cả config/dict). Đặt mặc định False khi lời gọi không
    truyền tham số này; lời gọi có truyền thì giữ nguyên."""
    if _torch_version() < (2, 6) or getattr(torch.load, "_expkit_patched", False):
        return
    original = torch.load

    @functools.wraps(original)
    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    load._expkit_patched = True
    torch.load = load


def _patch_numpy_aliases() -> None:
    """numpy >= 1.24 bỏ np.float/np.int/np.bool… mà RecBole 1.2.1 còn dùng."""
    for name, value in {
        "float": float,
        "int": int,
        "bool": bool,
        "long": int,
        "complex": complex,
        "object": object,
        "str": str,
    }.items():
        if name not in np.__dict__:
            setattr(np, name, value)


def _stub_ray() -> None:
    """recbole/quick_start/quick_start.py có `from ray import tune` ở đầu file,
    nhưng chỉ dùng cho tuning bằng ray (không dùng ở đây). Không cài ray thì
    đăng ký module giả để import qua được."""
    import importlib.util
    import sys
    import types

    if "ray" in sys.modules or importlib.util.find_spec("ray") is not None:
        return
    ray = types.ModuleType("ray")
    ray.tune = types.ModuleType("ray.tune")
    sys.modules["ray"] = ray
    sys.modules["ray.tune"] = ray.tune


def apply() -> None:
    global _APPLIED
    if _APPLIED:
        return
    _patch_torch_load()
    _patch_numpy_aliases()
    _stub_ray()
    _APPLIED = True


apply()
