import numpy as np

from leetgpu.core.descriptors import (
    ConstTensor,
    FullTensor,
    OutTensor,
    RandIntTensor,
    RandTensor,
    as_shape,
)


def test_as_shape():
    assert as_shape(5) == (5,)
    assert as_shape([2, 3]) == (2, 3)
    assert as_shape((4,)) == (4,)


def test_randtensor_shape_dtype_and_range():
    d = RandTensor((100,), -2.0, 2.0, "float32")
    a = d.materialize(np.random.default_rng(0))
    assert a.shape == (100,)
    assert a.dtype == np.float32
    assert a.min() >= -2.0 and a.max() < 2.0


def test_materialize_is_deterministic():
    d = RandTensor((50,), -1.0, 1.0)
    a = d.materialize(np.random.default_rng([7, 3]))
    b = d.materialize(np.random.default_rng([7, 3]))
    assert np.array_equal(a, b)


def test_fulltensor():
    a = FullTensor((2, 3), 4.0).materialize(np.random.default_rng(0))
    assert a.shape == (2, 3)
    assert np.all(a == 4.0)


def test_out_tensor_is_zeroed_and_flagged():
    d = OutTensor((8,))
    assert d.is_output
    a = d.materialize(np.random.default_rng(0))
    assert np.all(a == 0.0)


def test_const_tensor_infers_shape():
    d = ConstTensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert d.shape == (2, 3)
    a = d.materialize(np.random.default_rng(0))
    assert a[1, 2] == 6.0


def test_randint_dtype():
    a = RandIntTensor((20,), 0, 5, "int32").materialize(np.random.default_rng(1))
    assert a.dtype == np.int32
    assert a.min() >= 0 and a.max() < 5
