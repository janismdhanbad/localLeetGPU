"""Matrix Transpose — out[j, i] = in[i, j]."""

import numpy as np

from leetgpu import ChallengeBase, ConstTensor, OutTensor, RandTensor, FLOAT_PTR, SIZE_T


class Challenge(ChallengeBase):
    name = "Matrix Transpose"
    difficulty = "easy"
    atol = 1e-5
    rtol = 1e-5

    def get_solve_signature(self):
        return {
            "input": (FLOAT_PTR, "in"),      # rows x cols, row-major
            "output": (FLOAT_PTR, "out"),    # cols x rows, row-major
            "rows": (SIZE_T, "in"),
            "cols": (SIZE_T, "in"),
        }

    def reference_impl(self, input, rows, cols):
        return {"output": np.ascontiguousarray(input.T).astype("float32")}

    def generate_example_test(self):
        return {
            "input": ConstTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),  # 2x3
            "output": OutTensor((3, 2)),
            "rows": 2,
            "cols": 3,
        }

    def generate_functional_test(self):
        shapes = [
            (1, 1),
            (1, 8),      # row vector
            (8, 1),      # column vector
            (2, 3),
            (16, 16),    # square power of two
            (17, 31),    # non power of two, rectangular
            (64, 128),
            (100, 50),
        ]
        cases = []
        for r, c in shapes:
            cases.append({
                "input": RandTensor((r, c), -100.0, 100.0),
                "output": OutTensor((c, r)),
                "rows": r,
                "cols": c,
            })
        return cases

    def generate_performance_test(self):
        r, c = 4096, 4096
        return {
            "input": RandTensor((r, c), -1.0, 1.0),
            "output": OutTensor((c, r)),
            "rows": r,
            "cols": c,
        }

    def bytes_processed(self, case):
        return 2 * case["rows"] * case["cols"] * 4
