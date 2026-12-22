"""Torch device selection shared by the detectors (CUDA, Apple Silicon MPS, or CPU).

``auto`` prefers CUDA, then Apple's Metal Performance Shaders backend (M1/M2/M3
Macs), then the CPU. ``torch`` is imported lazily so this module stays importable
without the optional machine-learning dependencies.
"""

from __future__ import annotations

import os
from typing import Any

DEVICE_CHOICES = "auto, cpu, cuda, cuda:N, or mps"


def validate_device(name: str) -> str:
    """Reject device strings that no supported backend understands."""

    if name in {"auto", "cpu", "mps", "cuda"}:
        return name
    if name.startswith("cuda:") and name.removeprefix("cuda:").isdigit():
        return name
    raise ValueError(f"device must be {DEVICE_CHOICES}, got {name!r}")


def enable_mps_fallback() -> None:
    """Let PyTorch run operators that MPS lacks on the CPU instead of raising.

    Must run before the first MPS operator; harmless on other platforms.
    """

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def mps_available(torch: Any) -> bool:
    backend = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(backend is not None and backend.is_available())


def resolve_device(requested: str = "auto", *, torch: Any | None = None) -> str:
    """Return a concrete device string such as ``cuda:0``, ``mps``, or ``cpu``."""

    validate_device(requested)
    if torch is None:
        import torch as torch_module

        torch = torch_module
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if mps_available(torch):
            return "mps"
        return "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device {requested!r} requested but CUDA is not available")
    if requested == "mps" and not mps_available(torch):
        raise RuntimeError("device 'mps' requested but the MPS backend is not available")
    return "cuda:0" if requested == "cuda" else requested


def describe_device(device: str, *, torch: Any | None = None) -> dict[str, object]:
    if torch is None:
        import torch as torch_module

        torch = torch_module
    name: str | None = None
    if device.startswith("cuda"):
        name = str(torch.cuda.get_device_name(device))
    elif device == "mps":
        name = "Apple Metal Performance Shaders"
    return {"device": device, "accelerator": name, "torch_version": torch.__version__}
