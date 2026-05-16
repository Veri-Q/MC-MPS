"""Benchmarking utilities: timing, memory tracking, and result formatting.

Result format: Verdict / Runtime(s) / PeakMemory(MB)
  T  = verified
  F  = falsified
  U  = undetermined
  TO = timeout
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class BenchmarkResult:
    """Result of a single model checking experiment."""
    model: str
    bond_dim: int
    formula: str
    verdict: str           # 'T', 'F', 'U', 'TO', 'ERR'
    runtime: float         # seconds (total wall-clock)
    peak_memory_mb: float  # MB
    error: Optional[str] = None

    # Per-stage timings (seconds). 0.0 if unknown.
    build_time_s: float = 0.0       # transfer matrix build
    spectral_time_s: float = 0.0    # top-level spectral_analysis call
    solve_time_s: float = 0.0       # check_all + atomic solves
    # Backend context
    backend: str = "cpu"            # "cpu" | "cuda" | "mps"
    precision: str = "f64"          # "f32" | "f64"

    def __repr__(self):
        return format_result(self)


def format_result(result: BenchmarkResult) -> str:
    """Format result as: Model(D=X) Φ_i → Verdict / Runtime(s) / PeakMem(MB)."""
    return (f"{result.model}(D={result.bond_dim}) {result.formula} → "
            f"{result.verdict} / {result.runtime:.4g}s / {result.peak_memory_mb:.4g}MB")


def print_table(results: list[BenchmarkResult]):
    """Print results as a formatted table including per-stage timings."""
    header = (f"{'Model':<20} {'D':>5} {'Formula':>8} {'Verdict':>8} "
              f"{'Build(s)':>10} {'Spec(s)':>10} {'Solve(s)':>10} {'Total(s)':>12} {'Mem(MB)':>10} {'Backend':>8}")
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r.model:<20} {r.bond_dim:>5} {r.formula:>8} {r.verdict:>8} "
              f"{r.build_time_s:>10.4g} {r.spectral_time_s:>10.4g} {r.solve_time_s:>10.4g} "
              f"{r.runtime:>12.4g} {r.peak_memory_mb:>10.4g} {r.backend:>8}")
