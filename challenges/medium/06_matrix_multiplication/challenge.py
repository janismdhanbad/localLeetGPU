"""Matrix Multiplication — C = A @ B (single precision)."""

import numpy as np

from leetgpu import ChallengeBase, ConstTensor, OutTensor, RandTensor, FLOAT_PTR, SIZE_T


class Challenge(ChallengeBase):
    name = "Matrix Multiplication"
    difficulty = "medium"
    # float32 accumulation over K terms diverges from the reference by more than
    # the elementwise ops above; allow a wider band.
    atol = 1e-2
    rtol = 1e-2

    def get_solve_signature(self):
        return {
            "A": (FLOAT_PTR, "in"),   # M x K, row-major
            "B": (FLOAT_PTR, "in"),   # K x N, row-major
            "C": (FLOAT_PTR, "out"),  # M x N, row-major
            "M": (SIZE_T, "in"),
            "K": (SIZE_T, "in"),
            "N": (SIZE_T, "in"),
        }

    def reference_impl(self, A, B, M, K, N):
        return {"C": (A @ B).astype("float32")}

    def generate_example_test(self):
        return {
            "A": ConstTensor([[1.0, 2.0], [3.0, 4.0]]),
            "B": ConstTensor([[5.0, 6.0], [7.0, 8.0]]),
            "C": OutTensor((2, 2)),
            "M": 2, "K": 2, "N": 2,
        }

    def generate_functional_test(self):
        shapes = [
            (1, 1, 1),
            (2, 2, 2),
            (1, 8, 1),      # inner product
            (4, 1, 4),      # outer product (K = 1)
            (3, 5, 2),      # rectangular
            (16, 16, 16),   # square power of two
            (17, 13, 19),   # non power of two
            (64, 32, 48),
        ]
        cases = []
        for m, k, n in shapes:
            cases.append({
                "A": RandTensor((m, k), -1.0, 1.0),
                "B": RandTensor((k, n), -1.0, 1.0),
                "C": OutTensor((m, n)),
                "M": m, "K": k, "N": n,
            })
        return cases

    def generate_performance_test(self):
        m = k = n = 1024
        return {
            "A": RandTensor((m, k), -1.0, 1.0),
            "B": RandTensor((k, n), -1.0, 1.0),
            "C": OutTensor((m, n)),
            "M": m, "K": k, "N": n,
        }

    def flops(self, case):
        return 2 * case["M"] * case["N"] * case["K"]

    def bytes_processed(self, case):
        m, k, n = case["M"], case["K"], case["N"]
        return (m * k + k * n + m * n) * 4
