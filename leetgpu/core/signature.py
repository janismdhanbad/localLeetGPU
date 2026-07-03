"""Helpers for describing the C ABI of a challenge's ``solve`` function.

A challenge declares the signature of the ``extern "C" void solve(...)`` that a
solver must implement. The declaration is an ordered mapping::

    {param_name: (ctype, direction)}

where ``ctype`` is a ``ctypes`` type and ``direction`` is one of ``"in"``,
``"out"`` or ``"inout"``. Dict insertion order defines the C argument order, so
declare parameters in the same order they appear in ``solve``.

This mapping is the single source of truth for the ABI: the runner uses it to
bind the compiled function with ``ctypes`` and to decide which buffers to upload
(inputs) and which to copy back and check (outputs). Starter ``.cu`` / ``.cpp``
files must match it exactly, including scalar widths (``int`` vs ``size_t``).
"""

from __future__ import annotations

import ctypes
from typing import Dict, Tuple

Direction = str  # "in" | "out" | "inout"
Signature = Dict[str, Tuple[type, Direction]]

# --- Convenience aliases so challenges read cleanly ---------------------------
# Pointers (device pointers to contiguous memory).
FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)
INT_PTR = ctypes.POINTER(ctypes.c_int)
UINT_PTR = ctypes.POINTER(ctypes.c_uint)

# Scalars (passed by value).
INT = ctypes.c_int
UINT = ctypes.c_uint
SIZE_T = ctypes.c_size_t
FLOAT = ctypes.c_float
DOUBLE = ctypes.c_double

_VALID_DIRECTIONS = ("in", "out", "inout")

#: Map a pointer ctype to the numpy dtype of the memory it points at. Used to
#: sanity-check that an ``OutTensor`` dtype agrees with the declared pointer.
_PTR_TO_NP = {
    FLOAT_PTR: "float32",
    DOUBLE_PTR: "float64",
    INT_PTR: "int32",
    UINT_PTR: "uint32",
}


def is_pointer(ctype: type) -> bool:
    """True if ``ctype`` is a ``ctypes`` pointer type (``POINTER(...)``)."""
    return isinstance(ctype, type) and issubclass(ctype, ctypes._Pointer)


def pointer_dtype(ctype: type):
    """Return the numpy dtype a pointer ctype refers to, or ``None``."""
    name = _PTR_TO_NP.get(ctype)
    return name


def validate_signature(sig: Signature) -> None:
    """Raise ``ValueError`` if a signature is malformed."""
    if not isinstance(sig, dict) or not sig:
        raise ValueError("solve signature must be a non-empty dict")
    for name, spec in sig.items():
        if not (isinstance(spec, tuple) and len(spec) == 2):
            raise ValueError(f"parameter {name!r} must map to (ctype, direction)")
        ctype, direction = spec
        if direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"parameter {name!r} has invalid direction {direction!r}; "
                f"expected one of {_VALID_DIRECTIONS}"
            )
        if not is_pointer(ctype) and direction != "in":
            raise ValueError(
                f"scalar parameter {name!r} must have direction 'in' "
                f"(scalars are passed by value)"
            )
