"""Summarize timing samples into latency and (optionally) throughput figures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class BenchResult:
    iters: int
    mean_s: float
    median_s: float
    min_s: float
    std_s: float
    gbytes_per_s: Optional[float] = None
    gflops: Optional[float] = None

    def format(self) -> str:
        lines = [
            f"iters={self.iters}  "
            f"mean={_ms(self.mean_s)}  median={_ms(self.median_s)}  "
            f"min={_ms(self.min_s)}  std={_ms(self.std_s)}"
        ]
        extra = []
        if self.gbytes_per_s is not None:
            extra.append(f"{self.gbytes_per_s:.1f} GB/s")
        if self.gflops is not None:
            extra.append(f"{self.gflops:.1f} GFLOP/s")
        if extra:
            lines.append("throughput: " + "  ".join(extra))
        return "\n".join(lines)


def _ms(seconds: float) -> str:
    return f"{seconds * 1e3:.3f} ms"


def summarize(
    times: List[float],
    bytes_processed: Optional[int] = None,
    flops: Optional[int] = None,
) -> BenchResult:
    """Reduce per-iteration seconds to summary stats and derived throughput."""
    arr = np.asarray(times, dtype=np.float64)
    median = float(np.median(arr))
    # Use the median (robust to outliers) as the basis for throughput.
    gbps = (bytes_processed / median / 1e9) if bytes_processed and median > 0 else None
    gflops = (flops / median / 1e9) if flops and median > 0 else None
    return BenchResult(
        iters=len(times),
        mean_s=float(arr.mean()),
        median_s=median,
        min_s=float(arr.min()),
        std_s=float(arr.std()),
        gbytes_per_s=gbps,
        gflops=gflops,
    )
