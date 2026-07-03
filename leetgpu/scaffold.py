"""Scaffold a new challenge directory from templates (`leetgpu new`)."""

from __future__ import annotations

import re
from pathlib import Path

from .loader import challenges_root

_CHALLENGE_PY = '''\
"""{title} challenge."""

from leetgpu import ChallengeBase, RandTensor, OutTensor, FLOAT_PTR, SIZE_T


class Challenge(ChallengeBase):
    name = "{title}"
    difficulty = "{difficulty}"
    atol = 1e-5
    rtol = 1e-5

    def get_solve_signature(self):
        return {{
            "input": (FLOAT_PTR, "in"),
            "output": (FLOAT_PTR, "out"),
            "N": (SIZE_T, "in"),
        }}

    def reference_impl(self, input, N):
        # TODO: implement the reference in numpy.
        return {{"output": input.copy()}}

    def generate_example_test(self):
        return {{
            "input": RandTensor((8,), -1.0, 1.0),
            "output": OutTensor((8,)),
            "N": 8,
        }}

    def generate_functional_test(self):
        cases = []
        for n in [1, 2, 3, 16, 100, 255, 1024, 4096]:
            cases.append({{
                "input": RandTensor((n,), -10.0, 10.0),
                "output": OutTensor((n,)),
                "N": n,
            }})
        return cases

    def generate_performance_test(self):
        n = 10_000_000
        return {{
            "input": RandTensor((n,), -1.0, 1.0),
            "output": OutTensor((n,)),
            "N": n,
        }}
'''

_STARTER_CU = '''\
// input, output are device pointers (i.e. pointers to memory on the GPU).
#include <cuda_runtime.h>

__global__ void kernel(const float* input, float* output, size_t N) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // TODO
        output[i] = input[i];
    }
}

extern "C" void solve(const float* input, float* output, size_t N) {
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
'''

_STARTER_CPP = '''\
// input, output are host pointers (CPU backend, for GPU-less testing).
#include <cstddef>

extern "C" void solve(const float* input, float* output, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        // TODO
        output[i] = input[i];
    }
}
'''

_CHALLENGE_MD = '''\
# {title}

TODO: write the problem statement.

## Implementation

Implement `solve` for the signature declared in `challenge.py`.

## Constraints

- Performance is measured with `N` = 10,000,000.
'''


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def scaffold_challenge(name: str, difficulty: str, root=None) -> Path:
    base = challenges_root(root) / difficulty
    base.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in base.parent.glob("*/*") if p.is_dir()]
    numbers = [
        int(n.split("_", 1)[0])
        for n in existing
        if n.split("_", 1)[0].isdigit()
    ]
    next_num = (max(numbers) + 1) if numbers else 1
    slug = _slug(name)
    title = name.strip().title()
    dir_name = f"{next_num:02d}_{slug}"
    cdir = base / dir_name
    if cdir.exists():
        raise FileExistsError(f"{cdir} already exists")
    (cdir / "starter").mkdir(parents=True)

    (cdir / "challenge.py").write_text(
        _CHALLENGE_PY.format(title=title, difficulty=difficulty)
    )
    (cdir / "challenge.md").write_text(_CHALLENGE_MD.format(title=title))
    (cdir / "starter" / "starter.cu").write_text(_STARTER_CU)
    (cdir / "starter" / "starter.cpp").write_text(_STARTER_CPP)
    return cdir
