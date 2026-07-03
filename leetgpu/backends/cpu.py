"""CPU backend: compile C++ with a host compiler, run on host memory.

This backend needs no GPU and no PyTorch — only numpy and a C++ compiler
(``g++`` or ``clang++``). It exists for two reasons:

1. It makes the whole harness runnable and testable on any machine (including
   CI), so the runner mechanics can be verified without a GPU.
2. It doubles as a GPU-less practice mode: write a plain-C++ ``solve`` and get
   the same correctness/benchmark feedback loop.

A "device buffer" here is just a contiguous numpy array, and ``device_ptr`` is
its host address, which the compiled ``solve`` dereferences directly.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Tuple

import numpy as np

from .base import Backend


class CpuBackend(Backend):
    name = "cpu"
    source_suffix = ".cpp"

    def __init__(self) -> None:
        self.cxx = os.environ.get("CXX", "g++")

    def is_available(self) -> Tuple[bool, str]:
        if shutil.which(self.cxx) is None:
            fallback = "clang++" if self.cxx != "clang++" else "g++"
            if shutil.which(fallback) is not None:
                self.cxx = fallback
                return True, ""
            return False, (
                f"no C++ compiler found (looked for {self.cxx!r}); "
                f"install g++ or clang++, or set $CXX"
            )
        return True, ""

    def compile(self, src_path: str, build_dir: str) -> str:
        lib_path = os.path.join(build_dir, "solution_cpu.so")
        extra = os.environ.get("LEETGPU_CXXFLAGS", "").split()
        cmd = [
            self.cxx,
            "-O3",
            "-shared",
            "-fPIC",
            "-std=c++17",
            *extra,
            src_path,
            "-o",
            lib_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "C++ compilation failed:\n"
                f"  command: {' '.join(cmd)}\n{proc.stderr}"
            )
        return lib_path

    def upload(self, host: np.ndarray):
        # Own a contiguous copy so the pointer stays valid while solve runs.
        return np.ascontiguousarray(host).copy()

    def alloc_output(self, shape, dtype):
        return np.zeros(tuple(shape), dtype=np.dtype(dtype))

    def download(self, buf) -> np.ndarray:
        return np.asarray(buf)

    def device_ptr(self, buf) -> int:
        return buf.ctypes.data
