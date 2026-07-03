"""SAXPY — single-precision a*X + Y, updated in place."""

import numpy as np

from leetgpu import (
    ChallengeBase,
    ConstTensor,
    OutTensor,
    RandTensor,
    FLOAT,
    FLOAT_PTR,
    SIZE_T,
)


class Challenge(ChallengeBase):
    name = "SAXPY"
    difficulty = "easy"
    # Slightly looser than exact: a GPU may fuse a*X+Y into one FMA (one
    # rounding) while numpy rounds the multiply and add separately.
    atol = 1e-4
    rtol = 1e-4

    def get_solve_signature(self):
        # Y is read and written (in place): direction "inout".
        return {
            "X": (FLOAT_PTR, "in"),
            "Y": (FLOAT_PTR, "inout"),
            "a": (FLOAT, "in"),
            "N": (SIZE_T, "in"),
        }

    def reference_impl(self, X, Y, a, N):
        return {"Y": (np.float32(a) * X + Y).astype("float32")}

    def generate_example_test(self):
        # Y := 2*X + Y  ->  [12, 24, 36, 48]
        return {
            "X": ConstTensor([1.0, 2.0, 3.0, 4.0]),
            "Y": ConstTensor([10.0, 20.0, 30.0, 40.0]),
            "a": 2.0,
            "N": 4,
        }

    def generate_functional_test(self):
        configs = [
            (1, 1.0),
            (3, 0.0),        # a = 0 -> Y unchanged
            (16, -1.0),      # subtract
            (100, 2.5),
            (255, -3.75),
            (1024, 1.0),
            (4096, 0.1),
        ]
        cases = []
        for n, a in configs:
            cases.append({
                "X": RandTensor((n,), -10.0, 10.0),
                "Y": RandTensor((n,), -10.0, 10.0),
                "a": float(a),
                "N": n,
            })
        return cases

    def generate_performance_test(self):
        n = 20_000_000
        return {
            "X": RandTensor((n,), -1.0, 1.0),
            "Y": RandTensor((n,), -1.0, 1.0),
            "a": 2.0,
            "N": n,
        }

    def bytes_processed(self, case):
        # read X, read Y, write Y.
        return 3 * case["N"] * 4
