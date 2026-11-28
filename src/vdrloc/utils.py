"""Small shared helpers: logging, seeding, devices, JSON I/O, batching."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch

T = TypeVar("T")


def get_logger(name: str = "vdrloc") -> logging.Logger:
    """Loggers under ``vdrloc.*`` share one handler on the package logger (no duplicate lines)."""
    root = logging.getLogger("vdrloc")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        root.addHandler(handler)
        root.propagate = False
        root.setLevel(os.environ.get("VDRLOC_LOG_LEVEL", "INFO"))
    return logging.getLogger(name if name.startswith("vdrloc") else f"vdrloc.{name}")


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds legacy global RNG used by some libraries
    torch.manual_seed(seed)


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if _has_xpu():
        return torch.device("xpu")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    """``auto``: bf16 on CUDA GPUs that support it (L4, A100), fp16 on older ones (T4) and on Intel
    XPUs, fp32 on CPU/MPS.

    On an Arc A370M, ColSmol in fp16 stays closer to the fp32 CPU embeddings than bf16 does (min
    token cosine 0.9999 vs. 0.980), and fp32 does not fit in its 4 GB (see docs/DECISIONS.md).
    """
    if dtype != "auto":
        return getattr(torch, dtype)
    if device.type == "cuda":
        # Not torch.cuda.is_bf16_supported(): recent PyTorch counts emulated bf16, so it is True
        # on a T4 (compute capability 7.5). Native bf16 starts with Ampere (8.0).
        native_bf16 = torch.cuda.get_device_capability(device) >= (8, 0)
        return torch.bfloat16 if native_bf16 else torch.float16
    if device.type == "xpu":
        return torch.float16
    return torch.float32


def _has_xpu() -> bool:
    return getattr(torch, "xpu", None) is not None and torch.xpu.is_available()


def device_name(device: torch.device) -> str:
    """Hardware name to record next to timings, e.g. ``Tesla L4``."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "xpu":
        return torch.xpu.get_device_name(device)
    return f"{device.type} ({platform.processor() or platform.machine()})"


def reset_peak_memory(device: torch.device) -> None:
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).reset_peak_memory_stats()


def peak_memory_gb(device: torch.device) -> float | None:
    """Peak memory allocated on a CUDA / XPU device since the last reset; ``None`` elsewhere."""
    if device.type in ("cuda", "xpu"):
        return getattr(torch, device.type).max_memory_allocated() / 2**30
    return None


def batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    if size <= 0:
        raise ValueError("batch size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False, default=_json_default)
    os.replace(tmp, path)


def read_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def write_jsonl(rows: Sequence[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, default=_json_default) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
