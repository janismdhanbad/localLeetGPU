"""Vector Addition — element-wise sum of two float vectors."""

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
    name = "Vector Addition"
    difficulty = "easy"
    atol = 1e-5
    rtol = 1e-5

    def get_solve_signature(self):
        return {
            "A": (FLOAT_PTR, "in"),
            "B": (FLOAT_PTR, "in"),
            "C": (FLOAT_PTR, "out"),
            "N": (SIZE_T, "in"),
        }

    def reference_impl(self, A, B, N):
        return {"C": (A + B).astype("float32")}

    def generate_example_test(self):
        return {
            "A": ConstTensor([1.0, 2.0, 3.0, 4.0]),
            "B": ConstTensor([5.0, 6.0, 7.0, 8.0]),
            "C": OutTensor((4,)),
            "N": 4,
        }

    def generate_functional_test(self):
        specs = [
            RandTensor((1,), -5.0, 5.0),          # single element
            RandTensor((2,), -5.0, 5.0),          # tiny
            FullTensor((32,), 0.0),               # all zeros
            RandTensor((100,), -10.0, -1.0),      # all negative
            RandTensor((255,), -1e3, 1e3),        # non power of two, large range
            RandTensor((256,), -1.0, 1.0),        # power of two
            RandTensor((1024,), -1e-6, 1e-6),     # very small magnitudes
            RandTensor((4096,), -100.0, 100.0),   # mixed
        ]
        cases = []
        for spec in specs:
            n = spec.shape[0]
            cases.append({
                "A": spec,
                "B": RandTensor((n,), -100.0, 100.0),
                "C": OutTensor((n,)),
                "N": n,
            })
        return cases

    def generate_performance_test(self):
        n = 20_000_000
        return {
            "A": RandTensor((n,), -1000.0, 1000.0),
            "B": RandTensor((n,), -1000.0, 1000.0),
            "C": OutTensor((n,)),
            "N": n,
        }

    def bytes_processed(self, case):
        # 2 reads + 1 write of N float32 elements.
        return 3 * case["N"] * 4
