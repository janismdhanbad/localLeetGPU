"""The :class:`Backend` abstraction.

A backend owns everything device-specific: how to compile a solution into a
shared library, how to move data on/off the device, how to obtain a raw device
pointer, and how to time a call. The runner is written entirely against this
interface, so adding a new accelerator (AMD/HIP, Apple/Metal, ...) is a matter
of implementing one subclass.

Data model: inputs are generated host-side as numpy arrays. ``upload`` returns
an opaque *device buffer* (a numpy array for CPU, a torch tensor for CUDA/MPS,
...); ``device_ptr`` turns that buffer into an integer address suitable for
``ctypes.c_void_p``; ``download`` copies a buffer back to a host numpy array for
comparison against the reference. This host-reference / copy-back-to-check
pattern is what keeps correctness checking identical across every backend.
"""

from __future__ import annotations

import abc
import ctypes
import time
from typing import Any, Callable, List, Tuple

import numpy as np

from ..core.signature import Signature, is_pointer


class Backend(abc.ABC):
    """Abstract compute backend."""

    #: Short identifier, e.g. ``"cpu"`` / ``"cuda"`` / ``"metal"``.
    name: str = "base"
    #: File suffix of solution source this backend compiles, e.g. ``".cu"``.
    source_suffix: str = ""
    #: Human-facing device description, filled in by ``is_available`` when useful.
    device_desc: str = ""

    # -- Availability --------------------------------------------------------
    def is_available(self) -> Tuple[bool, str]:
        """Return ``(available, reason)``.

        ``reason`` explains *why not* when unavailable (missing compiler, no
        GPU, missing torch, ...), for a friendly CLI message.
        """
        return True, ""

    # -- Compilation ---------------------------------------------------------
    @abc.abstractmethod
    def compile(self, src_path: str, build_dir: str) -> str:
        """Compile ``src_path`` into a shared library and return its path."""
        raise NotImplementedError

    def load_solve(self, lib_path: str, signature: Signature) -> Callable:
        """Load ``solve`` from a compiled library and bind its ``ctypes`` types.

        Pointer parameters are bound as ``c_void_p`` (we pass raw device
        addresses); scalars keep their declared ctype.
        """
        lib = ctypes.CDLL(lib_path)
        try:
            fn = lib.solve
        except AttributeError as exc:  # pragma: no cover - surfaced to the user
            raise RuntimeError(
                f"compiled library {lib_path!r} does not export a symbol named "
                f"'solve'. Did you forget `extern \"C\"`?"
            ) from exc
        argtypes = []
        for _name, (ctype, _direction) in signature.items():
            argtypes.append(ctypes.c_void_p if is_pointer(ctype) else ctype)
        fn.argtypes = argtypes
        fn.restype = None
        return fn

    # -- Data movement -------------------------------------------------------
    @abc.abstractmethod
    def upload(self, host: np.ndarray) -> Any:
        """Copy a host array to the device; return an opaque device buffer."""
        raise NotImplementedError

    @abc.abstractmethod
    def alloc_output(self, shape, dtype) -> Any:
        """Allocate a zeroed output buffer of ``shape``/``dtype`` on the device."""
        raise NotImplementedError

    @abc.abstractmethod
    def download(self, buf: Any) -> np.ndarray:
        """Copy a device buffer back to a host numpy array."""
        raise NotImplementedError

    @abc.abstractmethod
    def device_ptr(self, buf: Any) -> int:
        """Return the integer device address of ``buf``."""
        raise NotImplementedError

    # -- Execution -----------------------------------------------------------
    def synchronize(self) -> None:
        """Block until previously issued device work has completed."""

    def time_call(self, fn: Callable[[], None], warmup: int, iters: int) -> List[float]:
        """Run ``fn`` ``iters`` times (after ``warmup``); return per-call seconds.

        The default is a host timer bracketed by ``synchronize`` on both sides,
        which is correct for any backend. CUDA overrides this with GPU events.
        """
        for _ in range(warmup):
            fn()
        self.synchronize()
        times: List[float] = []
        for _ in range(iters):
            self.synchronize()
            t0 = time.perf_counter()
            fn()
            self.synchronize()
            times.append(time.perf_counter() - t0)
        return times
