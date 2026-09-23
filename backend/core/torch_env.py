"""
Guards around Ultralytics' global CUDA side effects.

Ultralytics' `select_device()` writes `os.environ["CUDA_VISIBLE_DEVICES"]`, and for
device='cpu' it sets it to `""` and never restores it. That is process-wide and sticky:

    torch.cuda.is_available()   → still True   (it is memoised)
    torch.cuda.device_count()   → 0            (the env var now hides every GPU)

so the next *auto* or GPU call still takes the CUDA branch and dies inside
`torch.cuda.get_device_properties(0)` with `AssertionError: Invalid device id`.

In a long-running server this means a single CPU-side operation — an ONNX/OpenVINO
inference, or an ONNX export (Ultralytics exports on CPU by default) — silently
disables the GPU for everything afterwards, until a restart.

Every call into Ultralytics that might land on CPU should therefore run inside
`preserve_cuda_env()`, and every device choice should go through `cuda_usable()`
rather than trusting `is_available()` alone.
"""
from __future__ import annotations

import contextlib
import os


@contextlib.contextmanager
def preserve_cuda_env():
    """Snapshot CUDA_VISIBLE_DEVICES and restore it afterwards."""
    had = "CUDA_VISIBLE_DEVICES" in os.environ
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        yield
    finally:
        if had:
            os.environ["CUDA_VISIBLE_DEVICES"] = old
        else:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)


def cuda_usable() -> bool:
    """True only if a GPU is genuinely usable.

    `is_available()` on its own is not enough — it can be True while `device_count()`
    is 0 (a poisoned CUDA_VISIBLE_DEVICES, hidden Optimus GPU, broken driver).
    """
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False
