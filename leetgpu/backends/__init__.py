"""Backend registry and lookup.

Backends are registered by name and suffix so the CLI can select one explicitly
(``--backend cuda``) or infer it from a solution's file extension (``.cu``).
"""

from __future__ import annotations

from typing import Dict, List, Type

from .base import Backend
from .cpu import CpuBackend
from .cuda import CudaBackend
from .metal import MetalBackend

_REGISTRY: Dict[str, Type[Backend]] = {
    CpuBackend.name: CpuBackend,
    CudaBackend.name: CudaBackend,
    MetalBackend.name: MetalBackend,
}

# Map a solution source suffix to its backend name, for inference.
_SUFFIX_TO_NAME: Dict[str, str] = {
    CpuBackend.source_suffix: CpuBackend.name,
    CudaBackend.source_suffix: CudaBackend.name,
    MetalBackend.source_suffix: MetalBackend.name,
}


def available_backends() -> List[str]:
    """Names of all registered backends (whether or not the device is present)."""
    return list(_REGISTRY)


def get_backend(name: str) -> Backend:
    """Instantiate a backend by name (``"cpu"`` / ``"cuda"`` / ``"metal"``)."""
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"unknown backend {name!r}; choose from {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key]()


def backend_for_suffix(suffix: str) -> str:
    """Return the backend name for a source suffix like ``.cu`` / ``.cpp``."""
    key = suffix.lower()
    if key not in _SUFFIX_TO_NAME:
        raise KeyError(
            f"cannot infer a backend from suffix {suffix!r}; "
            f"pass --backend explicitly (known: {sorted(_SUFFIX_TO_NAME)})"
        )
    return _SUFFIX_TO_NAME[key]


__all__ = [
    "Backend",
    "CpuBackend",
    "CudaBackend",
    "MetalBackend",
    "available_backends",
    "get_backend",
    "backend_for_suffix",
]
