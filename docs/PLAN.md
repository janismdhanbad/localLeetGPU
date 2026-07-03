# Design Plan (as built)

This is the design this repository implements. It began as the plan for the
initial build and is kept as living design documentation.

## Context

`localLeetGPU` is a local, self-hostable harness for practicing GPU-kernel
programming challenges — the LeetGPU experience, but running on your own
hardware instead of a hosted judge.

Goals:
- Run challenges locally on an **NVIDIA GPU first**, with a device abstraction so
  Apple (Metal) and AMD (ROCm/HIP) can be added later as backends.
- A **fully original problem set** — own problem statements and reference
  solutions. Nothing is vendored from the official (CC BY-NC-ND) LeetGPU repo.
- **Solutions are CUDA C++** (`.cu` with `extern "C" void solve(...)`), plus a
  **CPU C++ backend** so the harness is testable without a GPU. **Apple Metal**
  is the first fleshed-out second backend.

## Core idea

A challenge describes its inputs abstractly (shape/dtype/distribution) and
declares a C ABI for `solve`. The runner materializes inputs → compiles the
solution into a shared library → binds it with `ctypes` from the declared
signature → calls it with device pointers → copies outputs back → compares
against a host reference with per-challenge tolerances → benchmarks.

### Dependency choice: numpy-core, torch-optional

Inputs are generated **host-side as numpy arrays** and the reference is computed
**host-side in numpy**. Each backend moves bytes to/from its device and hands
out a raw device pointer; correctness is checked by copying the device output
back to the host. Consequences:

- **numpy** is the only hard dependency (tiny, installs anywhere → the harness
  and its test suite run on any machine, including CI, via the CPU backend).
- **PyTorch** is needed **only at runtime by the CUDA/Metal backends** (as a
  device-memory allocator exposing `data_ptr()`), imported lazily. It is not
  required to install, import, or test the package.

This host-reference / copy-back-to-check pattern is also what makes one
challenge definition run unchanged across every backend.

## Architecture

```
leetgpu/
├── core/
│   ├── descriptors.py   RandTensor / RandnTensor / RandIntTensor / FullTensor /
│   │                    ConstTensor / OutTensor  (host materialization)
│   ├── signature.py     ABI aliases (FLOAT_PTR, SIZE_T, ...) + validation
│   └── challenge_base.py  ChallengeBase (metadata, reference_impl, test gens)
├── backends/
│   ├── base.py          Backend ABC + ctypes binding of solve
│   ├── cpu.py           g++  -> .so, host pointers            (testable anywhere)
│   ├── cuda.py          nvcc -> .so, torch CUDA device ptrs   (primary target)
│   └── metal.py         clang++/.mm, host-memory boundary     (experimental)
├── runner.py            materialize → compile → bind → run → compare
├── compare.py           tolerance-aware comparison + diagnostics
├── benchmark.py         latency + GB/s / GFLOP/s
├── loader.py            discover & import challenges/**/challenge.py
└── cli.py               leetgpu list | run | bench | backends | new

challenges/<difficulty>/<NN>_<name>/
├── challenge.py         spec: signature, numpy reference, test generators
├── challenge.md         problem statement
├── starter/             starter.cu + starter.cpp (fill in the TODO)
└── reference/           reference.cu + reference.cpp (answer keys)
```

### Key contracts

- **`get_solve_signature()`** returns an ordered `{param: (ctype, direction)}`
  map — the single source of truth for the C ABI. Pointer params bind to
  `c_void_p` (raw device address); scalars pass by value. `direction` is
  `in` / `out` / `inout` and drives which buffers are uploaded and which are
  copied back and checked.
- **`reference_impl(**inputs)`** is pure numpy and returns the expected
  `out`/`inout` arrays (a dict, or a bare array when there is one output).
- **Backend** is the whole device-specific surface (see `docs/BACKENDS.md`).

### Benchmarking

Warmup + timed iterations. The CUDA backend times with CUDA events; others use a
host timer bracketed by `synchronize()`. Reports median latency and, when the
challenge provides `bytes_processed`/`flops`, GB/s and GFLOP/s.

## Verification

- **Any machine (CPU backend):** `pytest` compiles real C++ and runs every
  challenge's reference (must pass) and starter (must be caught), plus unit tests
  for signatures, descriptors, comparison, and the loader. This exercises the
  full runner mechanism minus CUDA-specific compilation.
- **NVIDIA machine (CUDA backend):** `leetgpu run <c> -s sol.cu` and
  `leetgpu bench <c> -s sol.cu` with the CUDA toolkit + a CUDA torch build.

## Extensibility

`docs/BACKENDS.md` documents adding a device, with a near-drop-in **AMD
ROCm/HIP** walkthrough and notes on the **Metal** design. Future work is tracked
in `ROADMAP.md`.
