"""Run model checking experiments on the 5 synthetic channel families.

By default this module runs the full 5 × 7 model/formula grid:
  - Models: aklt, cluster, random_gapped, near_critical, periodic
  - Formulas: Φ₁, Φ₂, Φ₃, Φ₄, Φ₅, Φ₆, Φ₇
"""

import time
import tracemalloc
import numpy as np
from typing import Dict, List, Tuple

from models.synthetic_channels import (
    SYNTHETIC_MODELS, EXPERIMENT_T_VALUES
)
from models.mps import MPS
from logic.formula import build_experiment_formulas
from checker.check_all import model_check
from experiments.benchmark import BenchmarkResult, format_result


ALL_FORMULA_NAMES = list(build_experiment_formulas().keys())
MODEL_FORMULA_PAIRING = {
    model_name: ALL_FORMULA_NAMES.copy() for model_name in SYNTHETIC_MODELS
}


def run_single_experiment(model_name: str, t: int, formula_name: str,
                          J: int = 1, timeout: float = 3600.0,
                          predicate_params: dict = None
                          ) -> 'BenchmarkResult':
    """Run a single model checking experiment.

    Args:
        model_name: one of 'aklt', 'cluster', 'random_gapped', 'near_critical', 'periodic'
        t: tensor power (D = 2^t)
        formula_name: one of 'Phi1' ... 'Phi7'
        J: starting threshold for formulas
        timeout: timeout in seconds
        predicate_params: parameters for predicates

    Returns:
        BenchmarkResult with verdict, runtime, and peak memory
    """
    if predicate_params is None:
        predicate_params = {}

    formulas = build_experiment_formulas(J)
    phi = formulas[formula_name]
    # Handle Phi5 which is a callable (needs period k)
    if callable(phi):
        k = predicate_params.get('period_k', 2)
        phi = phi(k)

    # Build MPS tensors
    model_fn = SYNTHETIC_MODELS[model_name]
    tensors = model_fn(t)
    mps = MPS(tensors)

    # Verify CPTP
    if mps.verify_cptp():
        print(f"  [✓] CPTP verified for {model_name} (D={2**t})")
    else:
        print(f"  [!] CPTP not satisfied for {model_name} (D={2**t})")

    D = 2 ** t
    print(f"  Running {formula_name} on {model_name} (D={D}, d={mps.d})...")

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
        else:
            verdict = _determine_verdict(omega_plus, omega_minus)

        return BenchmarkResult(
            model=model_name,
            bond_dim=D,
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
            bond_dim=D,
            formula=formula_name,
            verdict='ERR',
            runtime=elapsed,
            peak_memory_mb=0.0,
            error=str(e),
        )


def _determine_verdict(omega_plus: 'SemilinearSet',
                        omega_minus: 'SemilinearSet') -> str:
    """Determine verdict from evidence sets.

    T = verified (Ω⁻ is cofinite or equals [0,∞))
    F = falsified (Ω⁺ is empty or finite and small)
    U = undetermined
    """
    if omega_minus.is_cofinite() or (not omega_minus.is_finite()):
        return 'T'
    if omega_plus.is_empty():
        return 'F'
    if omega_plus.is_finite():
        return 'F'
    return 'U'


def run_all_synthetic(t_values: List[int] = None, J: int = 1,
                      timeout: float = 3600.0) -> List['BenchmarkResult']:
    """Run the full synthetic 5 × 7 experiment grid.

    Args:
        t_values: list of tensor powers (default: [4, 5, 6, 7] → D ∈ {16, 32, 64, 128})
        J: starting threshold
        timeout: timeout per experiment in seconds

    Returns:
        list of BenchmarkResult
    """
    if t_values is None:
        t_values = EXPERIMENT_T_VALUES

    results = []

    for model_name, formula_names in MODEL_FORMULA_PAIRING.items():
        for t in t_values:
            D = 2 ** t
            print(f"\n{'='*60}")
            print(f"Model: {model_name}, D={D} (t={t})")
            print(f"{'='*60}")

            for fname in formula_names:
                result = run_single_experiment(
                    model_name, t, fname, J=J, timeout=timeout)
                results.append(result)
                print(f"  {format_result(result)}")

    return results


if __name__ == '__main__':
    results = run_all_synthetic()
    print("\n\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    for r in results:
        print(format_result(r))
