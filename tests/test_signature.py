import ctypes

import pytest

from leetgpu.core.signature import (
    FLOAT_PTR,
    INT,
    SIZE_T,
    is_pointer,
    pointer_dtype,
    validate_signature,
)


def test_is_pointer():
    assert is_pointer(FLOAT_PTR)
    assert is_pointer(ctypes.POINTER(ctypes.c_int))
    assert not is_pointer(INT)
    assert not is_pointer(SIZE_T)
    assert not is_pointer(int)


def test_pointer_dtype():
    assert pointer_dtype(FLOAT_PTR) == "float32"
    assert pointer_dtype(INT) is None


def test_validate_ok():
    sig = {
        "A": (FLOAT_PTR, "in"),
        "C": (FLOAT_PTR, "out"),
        "N": (SIZE_T, "in"),
    }
    validate_signature(sig)  # should not raise


def test_validate_rejects_scalar_output():
    with pytest.raises(ValueError):
        validate_signature({"N": (SIZE_T, "out")})


def test_validate_rejects_bad_direction():
    with pytest.raises(ValueError):
        validate_signature({"A": (FLOAT_PTR, "sideways")})


def test_validate_rejects_empty():
    with pytest.raises(ValueError):
        validate_signature({})
