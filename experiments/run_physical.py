"""Run model checking experiments on the 3 physical spin-chain families.

By default this module runs the full 3 × 7 model/formula grid:
  - Models: tfim, xxz, kitaev
  - Formulas: Φ₁, Φ₂, Φ₃, Φ₄, Φ₅, Φ₆, Φ₇
"""

import time
import tracemalloc
import numpy as np
from typing import List

from models.physical_chains import PHYSICAL_MODELS
from models.mps import MPS
from logic.formula import build_experiment_formulas
from checker.check_all import model_check
from experiments.benchmark import BenchmarkResult, format_result


ALL_FORMULA_NAMES = list(build_experiment_formulas().keys())
MODEL_FORMULA_PAIRING = {
    model_name: ALL_FORMULA_NAMES.copy() for model_name in PHYSICAL_MODELS
}

# Default physical parameters
DEFAULT_PARAMS = {
    'tfim':   {'g': 0.95, 'J': 1.0},
    'xxz':    {'Jz': 1.5, 'Jxx': 1.0},
    'kitaev': {'mu': 1.0, 't_hop': 1.0, 'delta': 1.0},
}


def run_single_physical(model_name: str, chi_max: int, formula_name: str,
                        model_params: dict = None,
                        J: int = 1, timeout: float = 3600.0,
                        predicate_params: dict = None
                        ) -> BenchmarkResult:
    """Run a single physical model experiment.

    Args:
        model_name: 'tfim', 'xxz', or 'kitaev'
        chi_max: bond dimension D for DMRG
        formula_name: one of 'Phi1' ... 'Phi7'
        model_params: physical parameters (g, Jz, etc.)
        J: starting threshold
        timeout: timeout in seconds
        predicate_params: parameters for predicates
    """
    if model_params is None:
        model_params = DEFAULT_PARAMS.get(model_name, {})
    if predicate_params is None:
        predicate_params = {}

    formulas = build_experiment_formulas(J)
    phi = formulas[formula_name]
    if callable(phi):
        k = predicate_params.get('period_k', 2)
        phi = phi(k)

    # Get MPS tensors via iDMRG
    model_fn = PHYSICAL_MODELS[model_name]
    print(f"  Running iDMRG for {model_name} (D={chi_max})...")
    tensors = model_fn(chi_max=chi_max, **model_params)
    mps = MPS(tensors)
    print(f"  Got {mps.d} tensors of size {mps.D}×{mps.D}")

    # Benchmark
    tracemalloc.start()
    start_time = time.time()

    try:
        omega_plus, omega_minus = model_check(tensors, phi, predicate_params)
        elapsed = time.time() - start_time
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if elapsed > timeout:
            verdict = 'TO'
        elif not omega_minus.is_finite():
            verdict = 'T'
        elif omega_plus.is_empty():
            verdict = 'F'
        else:
            verdict = 'U'

        return BenchmarkResult(
            model=model_name,
            bond_dim=chi_max,
            formula=formula_name,
            verdict=verdict,
            runtime=elapsed,
            peak_memory_mb=peak_mem / (1024 * 1024),
        )
    except Exception as e:
        elapsed = time.time() - start_time
        tracemalloc.stop()
        print(f"  [ERROR] {e}")
        return BenchmarkResult(
            model=model_name,
            bond_dim=chi_max,
            formula=formula_name,
            verdict='ERR',
            runtime=elapsed,
            peak_memory_mb=0.0,
            error=str(e),
        )


def run_all_physical(chi_values: List[int] = None, J: int = 1,
                     timeout: float = 3600.0) -> List[BenchmarkResult]:
    """Run the full physical 3 × 7 experiment grid.

    Args:
        chi_values: bond dimensions (default: [16, 32])
        J: starting threshold
        timeout: timeout per experiment
    """
    if chi_values is None:
        chi_values = [16, 32]

    results = []

    for model_name, formula_names in MODEL_FORMULA_PAIRING.items():
        for chi in chi_values:
            print(f"\n{'='*60}")
            print(f"Model: {model_name}, D={chi}")
            print(f"{'='*60}")

            for fname in formula_names:
                result = run_single_physical(
                    model_name, chi, fname, J=J, timeout=timeout)
                results.append(result)
                print(f"  {format_result(result)}")

    return results


if __name__ == '__main__':
    results = run_all_physical()
    print("\n\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    for r in results:
        print(format_result(r))
