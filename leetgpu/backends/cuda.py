"""CUDA backend (NVIDIA): compile ``.cu`` with ``nvcc``, run on the GPU.

Requirements at runtime (on the machine with the GPU):

* the CUDA toolkit (``nvcc`` on ``PATH``), and
* a CUDA-enabled PyTorch build (``torch.cuda.is_available()`` is ``True``).

PyTorch is used purely as a device-memory allocator: a device buffer is a CUDA
tensor, and ``tensor.data_ptr()`` gives the raw device address we hand to the
compiled ``solve`` as a ``void*``. This is exactly the calling convention the
LeetGPU-style ``extern "C" void solve(const float* A, ..., int N)`` expects.

Optional environment variables:

* ``NVCC``            — path to nvcc (default ``nvcc``).
* ``CUDA_ARCH``       — e.g. ``sm_86``; emitted as ``-arch=<value>``.
* ``LEETGPU_NVCCFLAGS`` — extra flags appended to the compile command.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Callable, List, Tuple

import numpy as np

from .base import Backend

# numpy dtype name -> torch dtype attribute name (resolved lazily).
_NP_TO_TORCH = {
    "float32": "float32",
    "float64": "float64",
    "float16": "float16",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "int8": "int8",
}


class CudaBackend(Backend):
    name = "cuda"
    source_suffix = ".cu"

    def __init__(self) -> None:
        self.nvcc = os.environ.get("NVCC", "nvcc")
        self._torch = None

    # -- torch is imported lazily so the package works without it installed --
    def _torch_mod(self):
        if self._torch is None:
            import torch  # noqa: PLC0415

            self._torch = torch
        return self._torch

    def _torch_dtype(self, dtype):
        torch = self._torch_mod()
        name = _NP_TO_TORCH.get(np.dtype(dtype).name)
        if name is None:
            raise TypeError(f"unsupported dtype for CUDA backend: {dtype}")
        return getattr(torch, name)

    def is_available(self) -> Tuple[bool, str]:
        if shutil.which(self.nvcc) is None:
            return False, (
                f"nvcc not found (looked for {self.nvcc!r}); install the CUDA "
                f"toolkit or set $NVCC"
            )
        try:
            torch = self._torch_mod()
        except ImportError:
            return False, "PyTorch is not installed (needed for CUDA device memory)"
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() is False (no GPU/driver visible)"
        self.device_desc = torch.cuda.get_device_name(0)
        return True, ""

    def compile(self, src_path: str, build_dir: str) -> str:
        lib_path = os.path.join(build_dir, "solution_cuda.so")
        cmd = [self.nvcc, "-O3", "-shared", "-Xcompiler", "-fPIC", "-std=c++17"]
        arch = os.environ.get("CUDA_ARCH")
        if arch:
            cmd.append(f"-arch={arch}")
        cmd += os.environ.get("LEETGPU_NVCCFLAGS", "").split()
        cmd += [src_path, "-o", lib_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "CUDA compilation failed:\n"
                f"  command: {' '.join(cmd)}\n{proc.stderr}"
            )
        return lib_path

    def upload(self, host: np.ndarray):
        torch = self._torch_mod()
        arr = np.ascontiguousarray(host)
        return torch.from_numpy(arr).to("cuda")

    def alloc_output(self, shape, dtype):
        torch = self._torch_mod()
        return torch.zeros(
            tuple(shape), dtype=self._torch_dtype(dtype), device="cuda"
        )

    def download(self, buf) -> np.ndarray:
        return buf.detach().cpu().numpy()

    def device_ptr(self, buf) -> int:
        return buf.data_ptr()

    def synchronize(self) -> None:
        self._torch_mod().cuda.synchronize()

    def time_call(self, fn: Callable[[], None], warmup: int, iters: int) -> List[float]:
        # Time on the GPU with CUDA events for accuracy (host timers include
        # launch/sync overhead and jitter).
        torch = self._torch_mod()
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times: List[float] = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) / 1000.0)  # ms -> s
        return times
