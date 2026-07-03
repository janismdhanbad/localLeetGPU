# Backends: how they work and how to add one

A **backend** owns everything device-specific. The runner is written entirely
against the `Backend` interface, so supporting a new accelerator means writing
one subclass — no changes to challenges, the runner, comparison, or the CLI.

## The interface

`leetgpu/backends/base.py` defines `Backend`. A subclass provides:

| Member | Purpose |
|---|---|
| `name`, `source_suffix` | identity + which source extension it compiles (`.cu`, `.cpp`, ...) |
| `is_available() -> (bool, reason)` | probe the toolchain/device; explain *why not* when absent |
| `compile(src, build_dir) -> lib_path` | build a shared library exporting `extern "C" void solve(...)` |
| `load_solve(lib, signature)` | (inherited) bind `solve` via `ctypes` from the ABI |
| `upload(host) -> buf` | copy a host numpy array to the device |
| `alloc_output(shape, dtype) -> buf` | allocate a zeroed device output buffer |
| `download(buf) -> np.ndarray` | copy a device buffer back to the host |
| `device_ptr(buf) -> int` | raw device address for `ctypes.c_void_p` |
| `synchronize()` | block until device work completes |
| `time_call(fn, warmup, iters)` | (optional override) device-accurate timing |

## The data model

The key design choice: **inputs are generated host-side (numpy) and the
reference is computed host-side (numpy)**. A backend only has to move bytes and
give out a device pointer. Correctness is checked by copying the device output
back and comparing to the numpy reference. This is why one challenge definition
runs unchanged on every backend.

```
descriptor.materialize(rng)  ->  host np.ndarray
        backend.upload(host) ->  device buffer  --.
                                                  |  device_ptr()  -> c_void_p
   solve(<device ptrs>, <scalars>)  <-------------'
        backend.download(buffer)  ->  host np.ndarray  ->  compare(reference)
```

## Adding a backend: AMD ROCm / HIP (walkthrough)

HIP mirrors CUDA closely, so this is the cheapest second GPU backend. On a ROCm
system, `torch` exposes AMD GPUs through the same `"cuda"` device name and
`data_ptr()`, and `hipcc` compiles a `.hip` source that is almost identical to a
`.cu`.

Create `leetgpu/backends/hip.py`:

```python
import os, shutil, subprocess
import numpy as np
from .base import Backend

class HipBackend(Backend):
    name = "hip"
    source_suffix = ".hip"

    def is_available(self):
        if shutil.which("hipcc") is None:
            return False, "hipcc not found (install ROCm)"
        try:
            import torch
        except ImportError:
            return False, "PyTorch (ROCm build) not installed"
        if not torch.cuda.is_available():   # ROCm torch reports as 'cuda'
            return False, "no ROCm device visible to torch"
        return True, ""

    def compile(self, src_path, build_dir):
        lib = os.path.join(build_dir, "solution_hip.so")
        cmd = ["hipcc", "-O3", "-shared", "-fPIC", "-std=c++17",
               src_path, "-o", lib]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError("HIP compilation failed:\n" + p.stderr)
        return lib

    def _torch(self):
        import torch; return torch

    def upload(self, host):
        t = self._torch()
        return t.from_numpy(np.ascontiguousarray(host)).to("cuda")

    def alloc_output(self, shape, dtype):
        t = self._torch()
        return t.zeros(tuple(shape), dtype=getattr(t, np.dtype(dtype).name),
                       device="cuda")

    def download(self, buf):
        return buf.detach().cpu().numpy()

    def device_ptr(self, buf):
        return buf.data_ptr()

    def synchronize(self):
        self._torch().cuda.synchronize()
```

Register it in `leetgpu/backends/__init__.py` by adding `HipBackend` to
`_REGISTRY` and `_SUFFIX_TO_NAME`. That's it — `leetgpu run <c> -s sol.hip`
works, and every challenge is immediately available on AMD. (In practice the
CUDA reference `.cu` kernels port to `.hip` almost verbatim.)

## Apple Metal (experimental, in this repo)

Metal is the interesting case because its API is genuinely different: compute
kernels bind `MTLBuffer` objects, not raw pointers. To keep the harness's
uniform `solve(pointers..., scalars...)` contract, `backends/metal.py` keeps the
harness/solution boundary in **host memory** (like the CPU backend) and pushes
the GPU work *inside* the solution: a Metal solution is an Objective-C++ (`.mm`)
file whose `solve` creates `MTLBuffer`s from the incoming host pointers,
dispatches a Metal Shading Language kernel, and copies results back.

- Needs only numpy + Apple's toolchain (`clang++` with the Metal/Foundation
  frameworks); no PyTorch.
- `is_available()` returns false off macOS.
- **Status: implemented but untested on hardware.** The compile command and the
  host-shim structure are in place; validate and refine on a Mac. This is the
  reference for "a backend whose device API doesn't look like CUDA at all."

## Testing a new backend

The CPU backend is the template to copy for anything host-memory-based, and the
CUDA backend for anything with a separate device address space. Reuse the
existing challenges: a correct reference solution in the new source language
should pass `leetgpu run <challenge> -s reference.<suffix> -b <name>` for all
functional cases.
