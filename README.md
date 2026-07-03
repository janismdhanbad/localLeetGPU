# localLeetGPU

A **local harness for practicing GPU-kernel programming challenges** — write a
kernel, run it against generated test cases on your own hardware, and benchmark
it. Think LeetGPU-style problems, but executed on *your* GPU (or CPU) instead of
a hosted judge.

- **NVIDIA CUDA** is the primary backend: write a `.cu`, the harness compiles it
  with `nvcc`, runs it on the GPU, and checks the result.
- A **CPU** backend (plain C++) lets you use the whole workflow — and the test
  suite — without any GPU.
- An experimental **Apple Metal** backend shows how a second, very different GPU
  API plugs into the same interface. AMD/ROCm is a documented next step.

> This project is **not affiliated with leetgpu.com**. All problems and code
> here are original. See [Licensing](#licensing).

---

## Quickstart

### On an NVIDIA machine (CUDA)

Requires the CUDA toolkit (`nvcc` on `PATH`) and a CUDA-enabled PyTorch build.

```bash
git clone <this-repo> && cd localLeetGPU
pip install -e .          # installs numpy; pulls the package onto PATH
pip install torch         # a CUDA build matching your toolkit (see pytorch.org)

# Check what the harness can see:
leetgpu backends
#   cpu     available
#   cuda    available [NVIDIA GeForce RTX 4090]
#   metal   unavailable — the Metal backend only runs on macOS (experimental)

# Copy a starter, implement solve(), then run it:
cp challenges/easy/01_vector_addition/starter/starter.cu my_vecadd.cu
# ...edit my_vecadd.cu...
leetgpu run 01_vector_addition --solution my_vecadd.cu       # backend inferred from .cu
leetgpu bench 01_vector_addition --solution my_vecadd.cu
```

### On any machine (CPU, no GPU needed)

```bash
pip install -e .
leetgpu run 01_vector_addition -s challenges/easy/01_vector_addition/reference/reference.cpp -b cpu
leetgpu bench 01_vector_addition -s challenges/easy/01_vector_addition/reference/reference.cpp -b cpu
pytest        # exercises the whole harness on the CPU backend
```

---

## How a solution works

Each challenge declares a C ABI for a function you implement:

```c
// 01_vector_addition
extern "C" void solve(const float* A, const float* B, float* C, size_t N);
```

- For **CUDA** (`.cu`) the pointers are **device** pointers; your `solve`
  launches a kernel and synchronizes.
- For **CPU** (`.cpp`) they are host pointers; `solve` is a plain loop.

The harness generates inputs, calls your `solve`, copies the outputs back, and
compares them against a numpy reference with per-challenge tolerances. Starter
files compile and run but leave the answer blank — fill in the `TODO`. Full
answer keys live in each challenge's `reference/` directory.

A minimal CUDA solution:

```c
#include <cuda_runtime.h>

__global__ void vector_add(const float* A, const float* B, float* C, size_t N) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}

extern "C" void solve(const float* A, const float* B, float* C, size_t N) {
    int threads = 256, blocks = (int)((N + threads - 1) / threads);
    vector_add<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
```

---

## CLI

| Command | Description |
|---|---|
| `leetgpu list` | List available challenges. |
| `leetgpu backends` | Show backends and whether each is usable here. |
| `leetgpu run <challenge> -s <file> [-b cpu\|cuda\|metal]` | Compile a solution and run all functional tests. |
| `leetgpu bench <challenge> -s <file> [-b ...] [--iters N]` | Benchmark on the large performance case. |
| `leetgpu new <name> [--difficulty easy\|medium\|hard]` | Scaffold a new challenge. |

`<challenge>` accepts the directory name (`01_vector_addition`), the number
(`1`), or the name slug (`vector_addition`). The backend is inferred from the
solution's file extension (`.cu`→cuda, `.cpp`→cpu, `.mm`→metal) unless `-b` is
given.

Useful environment variables: `CUDA_ARCH` (e.g. `sm_86`), `NVCC`, `CXX`,
`LEETGPU_CHALLENGES` (point at a different challenges directory).

---

## Challenges included

| # | Challenge | Difficulty | Concepts |
|---|---|---|---|
| 1 | Vector Addition | easy | element-wise, 1D indexing |
| 2 | ReLU | easy | element-wise unary |
| 3 | SAXPY | easy | in-place (`inout`), scalar arg |
| 4 | Matrix Transpose | easy | 2D indexing, memory pattern |
| 5 | 1D Convolution | easy | sliding window, accumulation |
| 6 | Matrix Multiplication | medium | compute-bound, tiling opportunity |

Each lives in `challenges/<difficulty>/<NN>_<name>/` with a `challenge.md`
(problem statement), `challenge.py` (spec + reference + tests), `starter/`
(scaffolds to fill in), and `reference/` (answer keys).

---

## Architecture

```
leetgpu/
├── core/         descriptors, ABI signatures, ChallengeBase (device-independent)
├── backends/     Backend interface + cpu / cuda / metal implementations
├── runner.py     materialize inputs → compile → bind (ctypes) → run → compare
├── compare.py    tolerance-aware comparison with readable diagnostics
├── benchmark.py  latency + GB/s / GFLOP/s
├── loader.py     discover & import challenges
└── cli.py        the `leetgpu` command
```

Inputs are generated **host-side as numpy arrays** (deterministically seeded).
The active backend moves them to the device, hands raw device pointers to your
compiled `solve`, and copies outputs back for comparison against the numpy
reference. Keeping the reference and comparison host-side is what lets the exact
same challenge run unchanged on any backend. See
[`docs/BACKENDS.md`](docs/BACKENDS.md) for how to add a new device (a HIP/ROCm
walkthrough is included).

---

## Adding a challenge

```bash
leetgpu new softmax --difficulty medium
```

Then edit the generated `challenge.py` (declare the `solve` signature, write the
numpy `reference_impl`, and the test generators) and fill in the starters. Run
your reference against it with the CPU backend to check your spec, e.g.
`leetgpu run softmax -s .../reference/reference.cpp -b cpu`.

---

## Roadmap

See [`ROADMAP.md`](ROADMAP.md). Highlights: AMD ROCm/HIP backend, more
challenges, additional dtypes (fp16/bf16), and a shared-memory-tiled matmul
example.

---

## Licensing

All challenge statements, reference solutions, and harness code in this
repository are **original** and MIT-licensed (see [`LICENSE`](LICENSE)).

This project is an independent practice tool and is **not affiliated with,
endorsed by, or derived from leetgpu.com**. The official LeetGPU challenge
repository is licensed CC BY-NC-ND and is intentionally **not** vendored here.
If you want to practice the official problems locally, obtain them yourself
under their own license.
