"""Output comparison with readable diagnostics.

Floating-point outputs are compared with ``atol``/``rtol`` (like ``np.allclose``
but reported per-case); integer outputs are compared exactly. On a mismatch we
locate the first offending element and report expected vs actual, which is far
more useful than a bare "FAIL".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Comparison:
    ok: bool
    detail: str = ""


def _is_float(dtype: np.dtype) -> bool:
    return np.issubdtype(dtype, np.floating)


def compare(
    got: np.ndarray,
    expected: np.ndarray,
    atol: float,
    rtol: float,
    name: str = "output",
) -> Comparison:
    """Compare a produced buffer against the reference for one output."""
    got = np.asarray(got)
    expected = np.asarray(expected)

    if got.shape != expected.shape:
        # Buffers are flat on the device; a total-size match is what matters.
        if got.size == expected.size:
            got = got.reshape(expected.shape)
        else:
            return Comparison(
                False,
                f"{name}: shape/size mismatch — got {got.shape} "
                f"({got.size} elems), expected {expected.shape} "
                f"({expected.size} elems)",
            )

    if _is_float(expected.dtype):
        diff = np.abs(got.astype(np.float64) - expected.astype(np.float64))
        tol = atol + rtol * np.abs(expected.astype(np.float64))
        bad = diff > tol
        # NaNs must line up on both sides.
        nan_mismatch = np.isnan(got) != np.isnan(expected)
        bad = bad | nan_mismatch
        if not bad.any():
            return Comparison(True)
        idx = _first_bad_index(bad)
        return Comparison(
            False,
            f"{name}: mismatch at index {_fmt_index(idx)}: "
            f"got {float(got[idx]):.6g}, expected {float(expected[idx]):.6g} "
            f"(abs err {float(diff[idx]):.3e}, tol {float(tol[idx]):.3e}); "
            f"{int(bad.sum())}/{bad.size} elements differ",
        )
    else:
        bad = got != expected
        if not bad.any():
            return Comparison(True)
        idx = _first_bad_index(bad)
        return Comparison(
            False,
            f"{name}: mismatch at index {_fmt_index(idx)}: "
            f"got {got[idx]}, expected {expected[idx]}; "
            f"{int(bad.sum())}/{bad.size} elements differ",
        )


def _first_bad_index(bad: np.ndarray):
    flat = int(np.argmax(bad))
    return tuple(int(x) for x in np.unravel_index(flat, bad.shape))


def _fmt_index(idx) -> str:
    # (5,) -> "5"; (2, 3) -> "(2, 3)".
    return str(idx[0]) if len(idx) == 1 else str(idx)
