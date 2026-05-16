"""Three-backend benchmark & parity check.

Usage:
  python -m experiments.backend_bench --check-parity      # verify cpu=cuda=mps
  python -m experiments.backend_bench --report            # per-stage speedup
  python -m experiments.backend_bench --D 16 32 64        # custom sweep

Prints a table: each row is (model, formula, D); columns are per-backend
build/spectral/solve timings, with a "speedup" column vs CPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.backend import (
    enable_backend, get_backend, is_cupy_available, is_mlx_available,
    set_precision,
)
from experiments.benchmark import BenchmarkResult


def _available_backends() -> List[str]:
    out = ["cpu"]
    if is_cupy_available():
        try:
            import cupy as cp  # type: ignore
            cp.cuda.runtime.getDeviceCount()
            out.append("cuda")
        except Exception:
            pass
    if is_mlx_available():
        import platform
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            out.append("mps")
    return out


def _run_one(backend: str, model: str, formula: str, D: int,
             precision: str = "f64") -> Optional[BenchmarkResult]:
    """Run a single experiment on the given backend. Returns result or None on failure."""
    try:
        enable_backend(backend)
        set_precision(precision)
        # Import after enabling backend so modules pick up the right xp
        from main import run_experiment
        return run_experiment(model_name=model, formula_arg=formula, D=D,
                              verbose=False)
    except Exception as e:
        print(f"[{backend}] FAILED {model}/{formula}/D={D}: {e}")
        return None


def _parity_check(grid, tol: float = 1e-6) -> bool:
    """Run the same case on all available backends, compare verdicts."""
    backends = _available_backends()
    print(f"\n── Parity check across {backends} ──")
    all_ok = True
    for model, formula, D in grid:
        verdicts = {}
        for b in backends:
            r = _run_one(b, model, formula, D)
            verdicts[b] = r.verdict if r is not None else "ERR"
        ref = verdicts[backends[0]]
        match = all(v == ref for v in verdicts.values())
        status = "✓" if match else "✗"
        print(f"  {status} {model}/{formula}/D={D}: {verdicts}")
        all_ok &= match
    return all_ok


def _report(grid, precision: str = "f64") -> None:
    """Run benchmark sweep; print per-stage timing table."""
    backends = _available_backends()
    print(f"\n── Benchmark report (precision={precision}, backends={backends}) ──")

    header = (f"{'Model':<14} {'Formula':>8} {'D':>4} {'Backend':>8} "
              f"{'Build':>8} {'Spec':>8} {'Solve':>8} {'Total':>8}  Speedup(total)")
    print(header)
    print("-" * len(header))
    for model, formula, D in grid:
        base_total = None
        for b in backends:
            r = _run_one(b, model, formula, D, precision)
            if r is None:
                print(f"{model:<14} {formula:>8} {D:>4} {b:>8}  FAILED")
                continue
            if b == "cpu":
                base_total = r.runtime
            speedup = (base_total / r.runtime) if (base_total and r.runtime > 0) else 1.0
            print(f"{model:<14} {formula:>8} {D:>4} {b:>8} "
                  f"{r.build_time_s:>8.2f} {r.spectral_time_s:>8.2f} "
                  f"{r.solve_time_s:>8.2f} {r.runtime:>8.2f}  "
                  f"{speedup:>6.2f}×")


def _default_grid(Ds):
    models = ["aklt", "cluster"]
    formulas = ["Phi1", "Phi2"]
    return [(m, f, D) for m in models for f in formulas for D in Ds]


def main():
    p = argparse.ArgumentParser(
        prog="backend_bench",
        description="Compare CPU/CUDA/MPS backend performance on the MPS model checker.",
    )
    p.add_argument("--check-parity", action="store_true",
                   help="Run same grid on all backends and compare verdicts")
    p.add_argument("--report", action="store_true",
                   help="Per-stage timing + speedup table")
    p.add_argument("--D", nargs="+", type=int, default=[16, 32],
                   help="Bond dimensions to test (default: 16 32)")
    p.add_argument("--precision", choices=["f32", "f64"], default="f64")
    p.add_argument("--grid", nargs="+",
                   help="Custom grid entries 'model:formula:D', e.g. aklt:Phi1:16")
    args = p.parse_args()

    if args.grid:
        grid = []
        for entry in args.grid:
            parts = entry.split(":")
            if len(parts) != 3:
                print(f"[warn] ignoring malformed grid entry: {entry}")
                continue
            grid.append((parts[0], parts[1], int(parts[2].lstrip("D"))))
    else:
        grid = _default_grid(args.D)

    if not args.check_parity and not args.report:
        # Default: do both
        args.check_parity = True
        args.report = True

    if args.check_parity:
        ok = _parity_check(grid)
        print(f"\nParity: {'OK' if ok else 'FAILED'}")
    if args.report:
        _report(grid, precision=args.precision)


if __name__ == "__main__":
    main()
