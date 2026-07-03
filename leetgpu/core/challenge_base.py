"""The base class every challenge subclasses.

A challenge is a self-contained specification of a GPU-kernel problem:

* metadata (``name``, ``difficulty``, comparison tolerances),
* the C ABI of the ``solve`` function solvers must implement
  (:meth:`get_solve_signature`),
* a host-side reference implementation in numpy (:meth:`reference_impl`), and
* generators for example / functional / performance test cases.

Test cases are plain dicts mapping each ``solve`` parameter to either an input
:class:`~leetgpu.core.descriptors.Descriptor` (for pointer args) or a Python
scalar (for by-value args). The runner materializes descriptors, runs the
compiled ``solve`` on the target device, then checks the output buffers against
:meth:`reference_impl`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np

from .signature import Signature

TestCase = Dict[str, Any]


class ChallengeBase(ABC):
    """Abstract base for a single challenge.

    Subclasses set the class attributes below and implement the abstract
    methods. Do not override ``__init__``; the runner constructs the challenge
    with no arguments.
    """

    #: Human-readable name, e.g. ``"Vector Addition"``.
    name: str = ""
    #: One of ``"easy"`` / ``"medium"`` / ``"hard"``.
    difficulty: str = "easy"
    #: Absolute / relative tolerance for float comparison against the reference.
    atol: float = 1e-5
    rtol: float = 1e-5
    #: Seed used when materializing test tensors (keeps runs reproducible).
    seed: int = 0

    # -- ABI -----------------------------------------------------------------
    @abstractmethod
    def get_solve_signature(self) -> Signature:
        """Return the ordered ``{param: (ctype, direction)}`` ABI of ``solve``."""
        raise NotImplementedError

    # -- Reference -----------------------------------------------------------
    @abstractmethod
    def reference_impl(self, **inputs) -> Dict[str, np.ndarray]:
        """Compute expected outputs on the host using numpy.

        Receives the ``in``/``inout`` pointer arguments (as numpy arrays, in
        their declared shape) and the scalar arguments, by keyword. Returns a
        dict mapping each ``out``/``inout`` parameter name to its expected array.
        A bare ``np.ndarray`` may be returned when there is exactly one output.
        """
        raise NotImplementedError

    # -- Test generators -----------------------------------------------------
    @abstractmethod
    def generate_example_test(self) -> TestCase:
        """A single small, human-readable case (shown in the problem statement)."""
        raise NotImplementedError

    @abstractmethod
    def generate_functional_test(self) -> List[TestCase]:
        """A list of correctness cases (edge sizes, powers of two, signs, ...)."""
        raise NotImplementedError

    @abstractmethod
    def generate_performance_test(self) -> TestCase:
        """A single large case used for benchmarking."""
        raise NotImplementedError

    # -- Optional performance metadata --------------------------------------
    def bytes_processed(self, case: TestCase) -> Optional[int]:
        """Bytes read+written for ``case`` (enables a GB/s figure). Optional."""
        return None

    def flops(self, case: TestCase) -> Optional[int]:
        """Floating-point ops for ``case`` (enables a GFLOP/s figure). Optional."""
        return None

    # -- Convenience ---------------------------------------------------------
    @property
    def slug(self) -> str:
        """A filesystem/CLI-friendly identifier derived from ``name``."""
        return self.name.strip().lower().replace(" ", "_").replace("-", "_")
