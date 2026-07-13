from __future__ import annotations

import os

import torch


def configure_torch_runtime() -> int:
    """Apply a conservative CPU thread count unless explicitly overridden.

    Large default OpenMP pools can make small inference workloads slower and can
    cause contention in API workers. Set VISIONGUARD_TORCH_THREADS to override.
    """
    default_threads = min(4, os.cpu_count() or 1)
    threads = max(1, int(os.getenv("VISIONGUARD_TORCH_THREADS", str(default_threads))))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(2, threads)))
    except RuntimeError:
        # PyTorch only permits setting inter-op threads before parallel work starts.
        pass
    return threads
