import numpy as np

from leetgpu.compare import compare


def test_exact_match():
    a = np.arange(10, dtype=np.float32)
    assert compare(a, a.copy(), atol=1e-5, rtol=1e-5).ok


def test_within_tolerance():
    a = np.ones(5, dtype=np.float32)
    b = a + 1e-6
    assert compare(b, a, atol=1e-5, rtol=1e-5).ok


def test_outside_tolerance_reports_index():
    a = np.zeros(5, dtype=np.float32)
    b = a.copy()
    b[3] = 1.0
    result = compare(b, a, atol=1e-5, rtol=1e-5)
    assert not result.ok
    assert "index 3" in result.detail


def test_shape_mismatch_but_same_size_ok():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    flat = np.arange(6, dtype=np.float32)
    assert compare(flat, a, atol=1e-5, rtol=1e-5).ok


def test_size_mismatch_fails():
    a = np.zeros(4, dtype=np.float32)
    b = np.zeros(5, dtype=np.float32)
    assert not compare(b, a, atol=1e-5, rtol=1e-5).ok


def test_integer_exact():
    a = np.array([1, 2, 3], dtype=np.int32)
    assert compare(a, a.copy(), atol=0, rtol=0).ok
    b = a.copy()
    b[0] = 9
    assert not compare(b, a, atol=0, rtol=0).ok


def test_nan_mismatch_detected():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    assert not compare(b, a, atol=1e-5, rtol=1e-5).ok
