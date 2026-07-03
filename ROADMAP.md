# Roadmap

Status of the project and what's planned next. The foundation (harness, CPU +
CUDA backends, first challenge set, tests) is in place; everything below is the
forward-looking to-do list.

## Done

- [x] Device-independent core: input descriptors, ABI signatures, `ChallengeBase`.
- [x] Backend abstraction with **CPU** (g++) and **NVIDIA CUDA** (nvcc + torch).
- [x] Runner: materialize → compile → `ctypes`-bind → run → compare → benchmark.
- [x] Tolerance-aware comparison and latency / GB/s / GFLOP/s reporting.
- [x] CLI: `list`, `run`, `bench`, `backends`, `new`.
- [x] Six original challenges (vector add, ReLU, SAXPY, transpose, 1D conv, matmul).
- [x] Test suite runnable without a GPU (CPU backend).
- [x] Experimental Apple Metal backend + design notes.

## Next

### Backends
- [ ] **AMD ROCm/HIP backend** (`backends/hip.py`) — closest to CUDA; the
      cheapest way to prove the abstraction generalizes. See `docs/BACKENDS.md`.
- [ ] Finish and validate the **Apple Metal** backend on real hardware (the
      current implementation is untested on-device).
- [ ] Optional **Triton / CuPy** solution paths for NVIDIA.

### Challenges
- [ ] Reduction / sum, softmax, dot product, 2D convolution, histogram.
- [ ] A shared-memory **tiled matmul** reference to contrast with the naive one.
- [ ] Per-challenge difficulty tags and expected-throughput hints.

### Harness features
- [ ] `fp16` / `bf16` dtypes (add pointer ctypes + backend dtype maps).
- [ ] Correctness + performance in one command (`leetgpu grade`).
- [ ] Multiple output tensors already supported; add multi-kernel timing breakdown.
- [ ] Cache compiled solutions by content hash to skip recompilation.
- [ ] Optional roofline / occupancy hints for the CUDA backend.

### Quality of life
- [ ] `leetgpu diff` to show your output vs reference on a small failing case.
- [ ] GitHub Actions CI running the CPU test suite.
- [ ] Package to PyPI once the API settles.

## Non-goals (for now)

Hosted leaderboard/web UI, multi-GPU challenges, and vendoring the official
LeetGPU problem set (licensing — see the README).
