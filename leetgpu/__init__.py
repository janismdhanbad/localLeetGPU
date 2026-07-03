"""localLeetGPU — a local harness for practicing GPU-kernel challenges.

Import surface for challenge authors::

    from leetgpu import ChallengeBase, RandTensor, OutTensor, FLOAT_PTR, SIZE_T

Programmatic use::

    from leetgpu import get_backend, load_challenge, Runner
    runner = Runner(load_challenge("01_vector_addition"), get_backend("cpu"))
    report = runner.run_functional("solution.cpp")
"""

from .core import (  # noqa: F401
    DOUBLE,
    DOUBLE_PTR,
    FLOAT,
    FLOAT_PTR,
    INT,
    INT_PTR,
    SIZE_T,
    UINT,
    UINT_PTR,
    ChallengeBase,
    ConstTensor,
    Descriptor,
    FullTensor,
    OutTensor,
    RandIntTensor,
    RandnTensor,
    RandTensor,
    Signature,
    TestCase,
    is_pointer,
    pointer_dtype,
    validate_signature,
)

__version__ = "0.1.0"


def __getattr__(name):
    # Lazily expose the heavier machinery so that `import leetgpu` stays cheap
    # and does not drag in backends until they are actually requested.
    if name in ("get_backend", "available_backends", "Backend"):
        from . import backends

        return getattr(backends, name)
    if name in ("load_challenge", "discover_challenges"):
        from . import loader

        return getattr(loader, name)
    if name in ("Runner",):
        from .runner import Runner

        return Runner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
