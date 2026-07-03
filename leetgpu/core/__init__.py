"""Core, device-independent building blocks: descriptors, ABI, challenge base."""

from .challenge_base import ChallengeBase, TestCase
from .descriptors import (
    ConstTensor,
    Descriptor,
    FullTensor,
    OutTensor,
    RandIntTensor,
    RandnTensor,
    RandTensor,
    as_shape,
)
from .signature import (
    DOUBLE,
    DOUBLE_PTR,
    FLOAT,
    FLOAT_PTR,
    INT,
    INT_PTR,
    SIZE_T,
    UINT,
    UINT_PTR,
    Signature,
    is_pointer,
    pointer_dtype,
    validate_signature,
)

__all__ = [
    "ChallengeBase",
    "TestCase",
    "Descriptor",
    "RandTensor",
    "RandnTensor",
    "RandIntTensor",
    "FullTensor",
    "ConstTensor",
    "OutTensor",
    "as_shape",
    "Signature",
    "is_pointer",
    "pointer_dtype",
    "validate_signature",
    "FLOAT_PTR",
    "DOUBLE_PTR",
    "INT_PTR",
    "UINT_PTR",
    "INT",
    "UINT",
    "SIZE_T",
    "FLOAT",
    "DOUBLE",
]
