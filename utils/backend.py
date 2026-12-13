"""三后端抽象：CPU (numpy) / CUDA (CuPy) / MPS (MLX, Apple Silicon).

提供统一的数组库接口，在 NumPy、CuPy、MLX 之间切换。

典型使用：

    from utils.backend import get_xp, cpu_xp, to_numpy, to_backend

    xp = get_xp()                          # 当前后端的数组模块
    M = xp.zeros((D, D), dtype=xp.complex128)

    # 刻意走 CPU 的场景（eigvals / QR，数值稳定性考虑）
    np_xp = cpu_xp()                       # 永远是 numpy
    eigs = np_xp.linalg.eigvals(to_numpy(M))

    # 后端选择
    from utils.backend import enable_backend, detect_backend
    enable_backend("auto")                 # 自动检测
    enable_backend("cuda")                 # 强制 CUDA
    enable_backend("mps")                  # 强制 Apple Silicon
"""

from __future__ import annotations

import platform
import subprocess
import sys
import warnings
from importlib.util import find_spec
from typing import Any, Optional

import numpy as np

# ── Module-level state ──
BACKEND: str = "cpu"                  # "cpu" | "cuda" | "mps"
_precision: str = "f64"               # "f32" | "f64"  (仅 CUDA 生效)

# CuPy availability
_cupy_available: bool = False
try:
    import cupy as cp  # type: ignore
    _cupy_available = True
except ImportError:
    cp = None  # type: ignore

# MLX availability. Do not import mlx.core at module import time: on some
# headless/sandboxed macOS sessions the native Metal initialization aborts the
# whole process before Python can catch an exception.
# find_spec("mlx.core") raises if the parent package is missing, so test it first.
_mlx_available: bool = (find_spec("mlx") is not None
                        and find_spec("mlx.core") is not None)
_mlx_complex_ok: bool = False
_mlx_checked: bool = False
mx = None  # type: ignore

# MLX shim module (lazy import)
_mlx_shim = None


def _probe_mlx_complex_support() -> bool:
    """Check MLX support in a subprocess so native init failures are isolated."""
    global _mlx_checked, _mlx_complex_ok
    if _mlx_checked:
        return _mlx_complex_ok
    _mlx_checked = True
    if not _mlx_available:
        return False
    probe = (
        "import mlx.core as mx; "
        "a = mx.zeros((2, 2), dtype=mx.complex64); "
        "mx.eval(a)"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except Exception:
        _mlx_complex_ok = False
    else:
        _mlx_complex_ok = result.returncode == 0
    return _mlx_complex_ok


def is_cupy_available() -> bool:
    return _cupy_available


def is_mlx_available() -> bool:
    return _mlx_available


def detect_backend() -> str:
    """自动检测最优后端：mps > cuda > cpu."""
    system = platform.system()
    machine = platform.machine()
    if system == "Darwin" and machine == "arm64" and _probe_mlx_complex_support():
        return "mps"
    if _cupy_available:
        try:
            cp.cuda.runtime.getDeviceCount()
            return "cuda"
        except Exception:
            pass
    return "cpu"


def enable_backend(name: str = "auto") -> str:
    """启用指定后端。返回实际启用的后端名。

    name: "cpu" | "cuda" | "mps" | "auto"
    """
    global BACKEND, _mlx_shim, mx

    if name == "auto":
        name = detect_backend()

    if name == "cuda":
        if not _cupy_available:
            raise RuntimeError(
                "CUDA backend requested but CuPy is not installed.\n"
                "  pip install cupy-cuda12x   (see requirements-cuda.txt)"
            )
        cp.cuda.Device(0).use()
        _ = cp.array([1.0])  # warm up CUDA context
        BACKEND = "cuda"
    elif name == "mps":
        if not _mlx_available:
            raise RuntimeError(
                "MPS backend requested but MLX is not installed.\n"
                "  pip install mlx   (see requirements-mps.txt)"
            )
        if not _probe_mlx_complex_support():
            raise RuntimeError(
                "MPS backend requested but MLX could not initialize safely.\n"
                "  Try running with --backend cpu, or verify Metal/MLX in this shell."
            )
        if not _mlx_complex_ok:
            warnings.warn(
                "MLX installation lacks complex64 support — MPS backend will "
                "fall back to numpy on complex hot paths. Upgrade MLX for full speed.",
                RuntimeWarning,
                stacklevel=2,
            )
        from utils import backend_mlx as _shim  # lazy import
        _mlx_shim = _shim
        mx = _shim.mx
        BACKEND = "mps"
    elif name == "cpu":
        BACKEND = "cpu"
    else:
        raise ValueError(f"Unknown backend: {name!r}. Choose cpu/cuda/mps/auto.")

    return BACKEND


# ── Back-compat shim: old enable_gpu(bool) ──
def enable_gpu(flag: bool = True) -> None:
    """Deprecated: use enable_backend('cuda') instead."""
    enable_backend("cuda" if flag else "cpu")


def is_gpu_enabled() -> bool:
    """True when any non-CPU backend is active."""
    return BACKEND != "cpu"


def get_backend() -> str:
    return BACKEND


def set_precision(p: str) -> None:
    """Set float precision: 'f32' or 'f64'. Only CUDA honors f32."""
    global _precision
    if p not in ("f32", "f64"):
        raise ValueError(f"precision must be 'f32' or 'f64', got {p!r}")
    _precision = p


def get_precision() -> str:
    return _precision


def complex_dtype():
    """Active complex dtype based on current backend + precision."""
    xp = get_xp()
    if BACKEND == "cuda" and _precision == "f32":
        return xp.complex64
    return xp.complex128


# ── Array-module dispatch ──
def get_xp():
    """Active array module for the current backend."""
    if BACKEND == "cuda":
        return cp
    if BACKEND == "mps":
        return _mlx_shim
    return np


def cpu_xp():
    """Always returns numpy — for ops that must stay on CPU (eigvals, QR)."""
    return np


# ── Cross-backend conversion ──
def to_numpy(a) -> np.ndarray:
    """Convert any array to numpy. Near-zero cost for MLX (unified memory)."""
    if a is None:
        return None
    if BACKEND == "cuda" and cp is not None and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    if BACKEND == "mps" and mx is not None:
        # MLX → numpy: unified memory, essentially memcpy-free
        try:
            if isinstance(a, mx.array):  # type: ignore[attr-defined]
                mx.eval(a)
                return np.array(a, copy=False)
        except Exception:
            pass
    return np.asarray(a)


def to_backend(a):
    """Convert a numpy array to the active backend."""
    if a is None:
        return None
    if BACKEND == "cuda" and cp is not None:
        # Use pinned host buffer for large transfers
        if isinstance(a, np.ndarray) and a.nbytes > (1 << 20):
            try:
                pinned = cp.cuda.alloc_pinned_memory(a.nbytes)
                src = np.frombuffer(pinned, dtype=a.dtype, count=a.size).reshape(a.shape)
                np.copyto(src, a)
                return cp.asarray(src)
            except Exception:
                return cp.asarray(a)
        return cp.asarray(a)
    if BACKEND == "mps" and mx is not None:
        if isinstance(a, np.ndarray):
            return mx.array(a)  # type: ignore[attr-defined]
        return a
    return np.asarray(a)


# ── MLX helpers (no-op on other backends) ──
def mlx_eval(*arrays) -> None:
    """Force MLX lazy evaluation. No-op for cpu/cuda."""
    if BACKEND == "mps" and mx is not None:
        mx.eval(*arrays)


def mem_info() -> Optional[tuple]:
    """Return (free_bytes, total_bytes) for GPU, or None for CPU/MPS."""
    if BACKEND == "cuda" and cp is not None:
        try:
            return cp.cuda.Device().mem_info
        except Exception:
            return None
    return None
