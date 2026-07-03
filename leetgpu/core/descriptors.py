"""Device-agnostic descriptions of a challenge's inputs and outputs.

A descriptor says *what* an argument looks like (shape, dtype, distribution)
without saying *where* it lives. The runner materializes each descriptor into a
host-side ``numpy`` array with a seeded generator, and the active backend is
responsible for moving that data to the target device. Keeping materialization
host-side and deterministic is what lets the exact same test run identically on
the CPU, CUDA, or Metal backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple, Union

import numpy as np

Shape = Tuple[int, ...]
ShapeLike = Union[int, Sequence[int]]


def as_shape(shape: ShapeLike) -> Shape:
    """Normalize ``5`` or ``[2, 3]`` into a tuple like ``(5,)`` / ``(2, 3)``."""
    if isinstance(shape, int):
        return (shape,)
    return tuple(int(d) for d in shape)


class Descriptor:
    """Base class for input/output descriptors.

    Subclasses carry a ``shape`` and ``dtype`` and know how to produce a host
    array. ``OutTensor`` is the one descriptor that represents a buffer written
    by ``solve`` rather than a value read by it.
    """

    shape: Shape
    dtype: str
    #: Output buffers are allocated (not filled with input data) by the runner.
    is_output: bool = False

    def materialize(self, rng: np.random.Generator) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


@dataclass
class RandTensor(Descriptor):
    """Uniform random values in ``[low, high)``."""

    shape: ShapeLike
    low: float = 0.0
    high: float = 1.0
    dtype: str = "float32"

    def __post_init__(self) -> None:
        self.shape = as_shape(self.shape)

    def materialize(self, rng: np.random.Generator) -> np.ndarray:
        a = rng.uniform(self.low, self.high, size=self.shape)
        return np.ascontiguousarray(a, dtype=np.dtype(self.dtype))


@dataclass
class RandnTensor(Descriptor):
    """Normal (Gaussian) random values."""

    shape: ShapeLike
    mean: float = 0.0
    std: float = 1.0
    dtype: str = "float32"

    def __post_init__(self) -> None:
        self.shape = as_shape(self.shape)

    def materialize(self, rng: np.random.Generator) -> np.ndarray:
        a = rng.normal(self.mean, self.std, size=self.shape)
        return np.ascontiguousarray(a, dtype=np.dtype(self.dtype))


@dataclass
class RandIntTensor(Descriptor):
    """Uniform integer values in ``[low, high)``."""

    shape: ShapeLike
    low: int = 0
    high: int = 100
    dtype: str = "int32"

    def __post_init__(self) -> None:
        self.shape = as_shape(self.shape)

    def materialize(self, rng: np.random.Generator) -> np.ndarray:
        a = rng.integers(self.low, self.high, size=self.shape)
        return np.ascontiguousarray(a, dtype=np.dtype(self.dtype))


@dataclass
class FullTensor(Descriptor):
    """A constant-filled tensor (covers the zeros / ones / all-``value`` cases)."""

    shape: ShapeLike
    value: float = 0.0
    dtype: str = "float32"

    def __post_init__(self) -> None:
        self.shape = as_shape(self.shape)

    def materialize(self, rng: np.random.Generator) -> np.ndarray:
        return np.full(self.shape, self.value, dtype=np.dtype(self.dtype))


@dataclass
class ConstTensor(Descriptor):
    """An explicit, literal tensor. Useful for small, human-readable examples."""

    values: Sequence
    dtype: str = "float32"
    shape: Shape = field(default=(), init=False)

    def __post_init__(self) -> None:
        self._array = np.ascontiguousarray(self.values, dtype=np.dtype(self.dtype))
        self.shape = self._array.shape

    def materialize(self, rng: np.random.Generator) -> np.ndarray:
        return self._array.copy()


@dataclass
class OutTensor(Descriptor):
    """An output buffer written in place by ``solve``.

    The runner allocates zeroed device memory of this shape/dtype and passes its
    device pointer to ``solve``; nothing is read from it beforehand.
    """

    shape: ShapeLike
    dtype: str = "float32"
    is_output: bool = True

    def __post_init__(self) -> None:
        self.shape = as_shape(self.shape)

    def materialize(self, rng: np.random.Generator) -> np.ndarray:
        return np.zeros(self.shape, dtype=np.dtype(self.dtype))
