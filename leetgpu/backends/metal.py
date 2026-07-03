"""Apple Metal backend (experimental).

This is the reference "second device" that proves the :class:`Backend`
abstraction generalizes beyond CUDA to a genuinely different GPU API. It is
**implemented but untested on real hardware** (the author develops on Linux) —
treat it as a starting point you can refine on a Mac.

Design — how Metal differs from CUDA, and how we keep the harness uniform:

* CUDA kernels consume raw *device* pointers, so the CUDA backend allocates GPU
  tensors and passes ``data_ptr()`` to ``solve``. Metal compute kernels instead
  bind ``MTLBuffer`` objects, not raw pointers.
* To keep the harness's uniform "``solve(pointers..., scalars...)``" contract, the
  Metal backend keeps the harness/solution boundary in **host memory** (numpy),
  exactly like the CPU backend. The GPU work happens *inside* the solution: a
  solution is an Objective-C++ (``.mm``) file that, given host pointers, creates
  ``MTLBuffer``s, dispatches a Metal Shading Language kernel, and copies results
  back. A reusable host-shim template lives in each challenge's
  ``starter/starter.mm`` and in ``docs/BACKENDS.md``.

Consequently this backend needs only numpy + Apple's toolchain (no PyTorch): it
compiles ``.mm`` with ``clang++`` against the Metal and Foundation frameworks.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Tuple

import numpy as np

from .base import Backend


class MetalBackend(Backend):
    name = "metal"
    source_suffix = ".mm"
    #: Flagged so the CLI can print an "experimental" note.
    experimental = True

    def __init__(self) -> None:
        self.cxx = os.environ.get("CXX_METAL", "clang++")

    def is_available(self) -> Tuple[bool, str]:
        if platform.system() != "Darwin":
            return False, "the Metal backend only runs on macOS"
        if shutil.which(self.cxx) is None:
            return False, (
                f"{self.cxx!r} not found; install Xcode command line tools "
                f"(xcode-select --install)"
            )
        return True, ""

    def compile(self, src_path: str, build_dir: str) -> str:
        lib_path = os.path.join(build_dir, "solution_metal.dylib")
        extra = os.environ.get("LEETGPU_METALFLAGS", "").split()
        cmd = [
            self.cxx,
            "-O3",
            "-std=c++17",
            "-ObjC++",
            "-fobjc-arc",
            "-shared",
            "-fPIC",
            "-framework", "Metal",
            "-framework", "Foundation",
            *extra,
            src_path,
            "-o",
            lib_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "Metal (.mm) compilation failed:\n"
                f"  command: {' '.join(cmd)}\n{proc.stderr}"
            )
        return lib_path

    # The harness/solution boundary is host memory; the GPU offload happens
    # inside the compiled solution. These mirror the CPU backend.
    def upload(self, host: np.ndarray):
        return np.ascontiguousarray(host).copy()

    def alloc_output(self, shape, dtype):
        return np.zeros(tuple(shape), dtype=np.dtype(dtype))

    def download(self, buf) -> np.ndarray:
        return np.asarray(buf)

    def device_ptr(self, buf) -> int:
        return buf.ctypes.data
