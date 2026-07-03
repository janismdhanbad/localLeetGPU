"""1D Convolution (valid, correlation form) — sliding dot product."""

import numpy as np

from leetgpu import ChallengeBase, ConstTensor, OutTensor, RandTensor, FLOAT_PTR, SIZE_T


class Challenge(ChallengeBase):
    name = "1D Convolution"
    difficulty = "easy"
    # Small accumulation over kernel_size; loosen for float32 rounding.
    atol = 1e-4
    rtol = 1e-4

    def get_solve_signature(self):
        return {
            "input": (FLOAT_PTR, "in"),
            "kernel": (FLOAT_PTR, "in"),
            "output": (FLOAT_PTR, "out"),
            "input_size": (SIZE_T, "in"),
            "kernel_size": (SIZE_T, "in"),
        }

    def reference_impl(self, input, kernel, input_size, kernel_size):
        out = np.correlate(input, kernel, mode="valid")
        return {"output": out.astype("float32")}

    def generate_example_test(self):
        # output[i] = sum_k input[i+k]*kernel[k]
        return {
            "input": ConstTensor([1.0, 2.0, 3.0, 4.0, 5.0]),
            "kernel": ConstTensor([1.0, 0.0, -1.0]),
            "output": OutTensor((3,)),
            "input_size": 5,
            "kernel_size": 3,
        }

    def generate_functional_test(self):
        configs = [
            (1, 1),
            (5, 1),      # kernel of length 1
            (5, 5),      # kernel == input -> single output
            (16, 3),
            (100, 7),
            (255, 15),   # non power of two
            (1024, 5),
            (4096, 9),
        ]
        cases = []
        for n, k in configs:
            cases.append({
                "input": RandTensor((n,), -5.0, 5.0),
                "kernel": RandTensor((k,), -2.0, 2.0),
                "output": OutTensor((n - k + 1,)),
                "input_size": n,
                "kernel_size": k,
            })
        return cases

    def generate_performance_test(self):
        n, k = 10_000_000, 15
        return {
            "input": RandTensor((n,), -1.0, 1.0),
            "kernel": RandTensor((k,), -1.0, 1.0),
            "output": OutTensor((n - k + 1,)),
            "input_size": n,
            "kernel_size": k,
        }

    def flops(self, case):
        out_n = case["input_size"] - case["kernel_size"] + 1
        return 2 * out_n * case["kernel_size"]

    def bytes_processed(self, case):
        n, k = case["input_size"], case["kernel_size"]
        return (n + k + (n - k + 1)) * 4
