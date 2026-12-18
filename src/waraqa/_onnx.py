"""Execution provider policy shared by all Waraqa ONNX models."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

import onnxruntime as ort

Device = Literal["cpu", "cuda"]
DEVICES = get_args(Device)
CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


def check_device(device: Device) -> None:
    if device not in DEVICES:
        raise ValueError(f"Unknown device {device!r}. Choose 'cpu' or 'cuda'.")
    if device == "cuda" and CUDA not in ort.get_available_providers():
        raise RuntimeError(
            "CUDA requested but CUDAExecutionProvider is unavailable. "
            "Use onnxruntime-gpu in a separate environment without onnxruntime (see the README)."
        )


def session(model_path: str | Path, threads: int | None = None, *, device: Device = "cpu") -> ort.InferenceSession:
    check_device(device)
    options = ort.SessionOptions()
    options.log_severity_level = 3  # Some exported graphs carry harmless unused initializers.
    if threads:
        options.intra_op_num_threads = threads
    if device == "cpu":
        return ort.InferenceSession(str(model_path), options, providers=[CPU])

    # CUDA libraries from NVIDIA wheels may be outside the system library path.
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    # Avoid TF32 rounding and exhaustive convolution searches for varying line widths.
    cuda = {
        "use_tf32": 0,
        "cudnn_conv_algo_search": "HEURISTIC",
        # Variable-width lines can otherwise grow each model's arena in powers of two.
        "arena_extend_strategy": "kSameAsRequested",
    }
    result = ort.InferenceSession(str(model_path), options, providers=[(CUDA, cuda), CPU], enable_fallback=False)
    # Some runtime versions accept the provider list but open a CPU session on driver/library failure.
    if result.get_providers()[:1] != [CUDA]:
        raise RuntimeError(f"CUDA failed to initialize for {model_path}. Check the NVIDIA driver, CUDA and cuDNN.")
    result.disable_fallback()
    return result
