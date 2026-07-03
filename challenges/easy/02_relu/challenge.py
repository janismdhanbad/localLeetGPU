"""ReLU Activation — element-wise max(0, x)."""

import numpy as np

from leetgpu import (
    ChallengeBase,
    ConstTensor,
    FullTensor,
    OutTensor,
    RandTensor,
    FLOAT_PTR,
    SIZE_T,
)


class Challenge(ChallengeBase):
    name = "ReLU"
    difficulty = "easy"
    atol = 1e-5
    rtol = 1e-5

    def get_solve_signature(self):
        return {
            "input": (FLOAT_PTR, "in"),
            "output": (FLOAT_PTR, "out"),
            "N": (SIZE_T, "in"),
        }

    def reference_impl(self, input, N):
        return {"output": np.maximum(input, 0.0).astype("float32")}

    def generate_example_test(self):
        return {
            "input": ConstTensor([-2.0, -1.0, 0.0, 1.0, 2.0]),
            "output": OutTensor((5,)),
            "N": 5,
        }

    def generate_functional_test(self):
        specs = [
            RandTensor((1,), -5.0, 5.0),
            FullTensor((16,), 0.0),               # boundary: exactly zero
            RandTensor((64,), -10.0, -0.1),       # all negative -> all zero
            RandTensor((100,), 0.1, 10.0),        # all positive -> unchanged
            RandTensor((255,), -50.0, 50.0),      # mixed, non power of two
            RandTensor((1024,), -1.0, 1.0),       # power of two
            RandTensor((4096,), -1e3, 1e3),       # large range
        ]
        cases = []
        for spec in specs:
            n = spec.shape[0]
            cases.append({"input": spec, "output": OutTensor((n,)), "N": n})
        return cases

    def generate_performance_test(self):
        n = 20_000_000
        return {
            "input": RandTensor((n,), -1000.0, 1000.0),
            "output": OutTensor((n,)),
            "N": n,
        }

    def bytes_processed(self, case):
        return 2 * case["N"] * 4
