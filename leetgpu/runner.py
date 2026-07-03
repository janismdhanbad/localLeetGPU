"""The runner: compile a solution, execute it on a backend, check + benchmark.

For each test case the runner:

1. materializes the challenge's input descriptors into host numpy arrays and
   uploads them to the device (output params get a zeroed device buffer);
2. builds the ``ctypes`` argument list in signature order — pointer params become
   the device address, scalar params are passed by value;
3. calls the compiled ``solve`` (with a device sync on both sides);
4. downloads the output buffers and compares them against
   :meth:`ChallengeBase.reference_impl` using the challenge's tolerances.
"""

from __future__ import annotations

import ctypes
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from .backends.base import Backend
from .benchmark import BenchResult, summarize
from .compare import compare
from .core.challenge_base import ChallengeBase, TestCase
from .core.descriptors import Descriptor
from .core.signature import is_pointer, validate_signature


@dataclass
class CaseResult:
    index: int
    label: str
    passed: bool
    detail: str = ""


@dataclass
class FunctionalReport:
    challenge: str
    backend: str
    results: List[CaseResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def num_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)


class Runner:
    """Runs one challenge against one backend using a compiled solution."""

    def __init__(
        self,
        challenge: ChallengeBase,
        backend: Backend,
        build_dir: Optional[str] = None,
    ) -> None:
        self.challenge = challenge
        self.backend = backend
        self.signature = challenge.get_solve_signature()
        validate_signature(self.signature)
        self._owns_build_dir = build_dir is None
        self._build_dir = build_dir or tempfile.mkdtemp(prefix="leetgpu_")
        self._solve: Optional[Callable] = None

    # -- lifecycle -----------------------------------------------------------
    def __enter__(self) -> "Runner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_build_dir:
            shutil.rmtree(self._build_dir, ignore_errors=True)

    # -- compilation ---------------------------------------------------------
    def compile(self, solution_path: str) -> None:
        """Compile ``solution_path`` and bind its ``solve`` symbol."""
        lib = self.backend.compile(str(solution_path), self._build_dir)
        self._solve = self.backend.load_solve(lib, self.signature)

    def _ensure_compiled(self, solution_path: str) -> None:
        if self._solve is None:
            self.compile(solution_path)

    # -- single case ---------------------------------------------------------
    def run_case(self, case: TestCase, index: int = 0, label: str = "") -> CaseResult:
        assert self._solve is not None, "call compile() before run_case()"
        rng = np.random.default_rng([self.challenge.seed, index])

        host_inputs: Dict[str, np.ndarray] = {}
        buffers: Dict[str, object] = {}
        scalars: Dict[str, object] = {}

        # 1) materialize + upload inputs, allocate outputs
        for name, (ctype, direction) in self.signature.items():
            if is_pointer(ctype):
                desc = case[name]
                if not isinstance(desc, Descriptor):
                    raise TypeError(
                        f"parameter {name!r} expects a Descriptor, got {type(desc)}"
                    )
                if direction in ("in", "inout"):
                    host = desc.materialize(rng)
                    host_inputs[name] = host
                    buffers[name] = self.backend.upload(host)
                else:  # "out"
                    buffers[name] = self.backend.alloc_output(desc.shape, desc.dtype)
            else:
                scalars[name] = case[name]

        # 2) build the ctypes argument list in signature order
        call_args = []
        for name, (ctype, _direction) in self.signature.items():
            if is_pointer(ctype):
                call_args.append(ctypes.c_void_p(self.backend.device_ptr(buffers[name])))
            else:
                call_args.append(case[name])

        # 3) invoke solve
        self.backend.synchronize()
        self._solve(*call_args)
        self.backend.synchronize()

        # 4) reference + compare each output
        expected = self._reference(host_inputs, scalars)
        for name, (ctype, direction) in self.signature.items():
            if is_pointer(ctype) and direction in ("out", "inout"):
                got = self.backend.download(buffers[name])
                cmp = compare(
                    got,
                    expected[name],
                    atol=self.challenge.atol,
                    rtol=self.challenge.rtol,
                    name=name,
                )
                if not cmp.ok:
                    return CaseResult(index, label, False, cmp.detail)
        return CaseResult(index, label, True)

    def _reference(self, host_inputs, scalars) -> Dict[str, np.ndarray]:
        out = self.challenge.reference_impl(**{**host_inputs, **scalars})
        if isinstance(out, np.ndarray):
            out_params = [
                n
                for n, (c, d) in self.signature.items()
                if is_pointer(c) and d in ("out", "inout")
            ]
            if len(out_params) != 1:
                raise TypeError(
                    "reference_impl returned a bare array but the challenge has "
                    f"{len(out_params)} outputs; return a dict keyed by param name"
                )
            return {out_params[0]: out}
        return out

    # -- suites --------------------------------------------------------------
    def run_functional(self, solution_path: str) -> FunctionalReport:
        self._ensure_compiled(solution_path)
        report = FunctionalReport(
            challenge=self.challenge.name, backend=self.backend.name
        )
        cases: List[TestCase] = []
        try:
            cases.append(self.challenge.generate_example_test())
        except NotImplementedError:
            pass
        cases.extend(self.challenge.generate_functional_test())
        for i, case in enumerate(cases):
            label = "example" if i == 0 else f"case[{i}]"
            report.results.append(self.run_case(case, index=i, label=label))
        return report

    def run_performance(
        self, solution_path: str, iters: int = 50, warmup: int = 10
    ) -> BenchResult:
        self._ensure_compiled(solution_path)
        case = self.challenge.generate_performance_test()

        buffers: Dict[str, object] = {}
        rng = np.random.default_rng([self.challenge.seed, 9999])
        for name, (ctype, direction) in self.signature.items():
            if is_pointer(ctype):
                desc = case[name]
                if direction in ("in", "inout"):
                    buffers[name] = self.backend.upload(desc.materialize(rng))
                else:
                    buffers[name] = self.backend.alloc_output(desc.shape, desc.dtype)

        call_args = []
        for name, (ctype, _d) in self.signature.items():
            if is_pointer(ctype):
                call_args.append(ctypes.c_void_p(self.backend.device_ptr(buffers[name])))
            else:
                call_args.append(case[name])

        solve = self._solve
        assert solve is not None
        times = self.backend.time_call(lambda: solve(*call_args), warmup, iters)
        return summarize(
            times,
            bytes_processed=self.challenge.bytes_processed(case),
            flops=self.challenge.flops(case),
        )
