#!/usr/bin/env python3
"""MPS Model Checker — Command-Line Interface.

Run LCL model checking experiments on Matrix Product States.

Usage examples:
    # List available models and formulas
    python main.py list

    # Run a single predefined experiment
    python main.py run --model aklt --formula Phi1 --D 16

    # Run with a custom formula string
    python main.py run --model cluster --formula "G(l_nz and not l_osc)" --D 16

    # Run with predicate parameters
    python main.py run --model random_gapped --formula Phi2 --D 32 --params eps=0.01

    # Run all synthetic experiments at D=16
    python main.py run-all --type synthetic --D 16

    # Run all experiments and save results
    python main.py run-all --type synthetic --D 16 32 --output synthetic_full_run
"""

import sys
import os
import argparse
import time
import tracemalloc
from typing import List, Dict

# ─── Path setup ───
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from utils.backend import (
    enable_gpu, enable_backend, is_gpu_enabled, is_cupy_available,
    is_mlx_available, detect_backend, get_backend, set_precision, get_precision,
)
from models.mps import MPS
from models.synthetic_channels import SYNTHETIC_MODELS
from transfer_operator.build import build_transfer_matrix
from transfer_operator.spectral import spectral_analysis
from logic.interpreter import resolve_formula, formula_to_str, ParseError
from logic.formula import build_experiment_formulas
from checker.check_all import check_all
from checker.solve_atomic import clear_decomposition_cache, _precompute_eigenvalues, _cache_key as _sa_cache_key
from experiments.benchmark import BenchmarkResult, format_result, print_table
from experiments.reporting import build_report_path, current_timestamp_pair, save_markdown_report
from utils.helpers import verify_cptp


# ─── Default batch grids ───
PRESET_FORMULAS = list(build_experiment_formulas().keys())
SYNTHETIC_PAIRINGS: Dict[str, List[str]] = {
    name: PRESET_FORMULAS.copy() for name in SYNTHETIC_MODELS
}
PHYSICAL_PAIRINGS: Dict[str, List[str]] = {
    name: PRESET_FORMULAS.copy() for name in ['tfim', 'xxz', 'kitaev']
}
ALL_PAIRINGS = {
    **{name: formulas.copy() for name, formulas in SYNTHETIC_PAIRINGS.items()},
    **{name: formulas.copy() for name, formulas in PHYSICAL_PAIRINGS.items()},
}

ALL_MODELS = list(SYNTHETIC_MODELS.keys()) + ['tfim', 'xxz', 'kitaev']


# ─── Multiprocessing worker helpers ───

def _worker_init(backend_name: str, precision: str):
    """Child process initializer — re-enable backend inside worker."""
    try:
        enable_backend(backend_name)
    except RuntimeError:
        enable_backend('cpu')
    set_precision(precision)


def _worker_run_experiment(task):
    """Unpack task tuple and run. Used by multiprocessing.Pool.imap."""
    model_name, fname, D, J, timeout, params = task
    return run_experiment(
        model_name=model_name,
        formula_arg=fname,
        D=D,
        J=J,
        timeout=timeout,
        predicate_params=params,
        verbose=False,
    )


# ─── Core runner ───

def _parse_params(param_list: List[str]) -> dict:
    """Parse 'key=value' strings into a dict. Values are auto-cast to float/int."""
    params = {}
    for item in (param_list or []):
        if '=' not in item:
            print(f"[warn] Ignoring malformed param (no '='): {item!r}")
            continue
        k, v = item.split('=', 1)
        try:
            params[k] = int(v)
        except ValueError:
            try:
                params[k] = float(v)
            except ValueError:
                params[k] = v
    return params


def _d_to_t(D: int) -> int:
    """Convert bond dimension D to tensor power t where D = 2^t."""
    import math
    t = int(math.log2(D))
    if 2 ** t != D:
        raise ValueError(f"Bond dimension D={D} must be a power of 2 (e.g. 16, 32, 64, 128)")
    return t


def _build_mps_tensors(model_name: str, D: int, model_params: dict = None):
    """Build MPS tensors for the given model and bond dimension."""
    if model_name in SYNTHETIC_MODELS:
        t = _d_to_t(D)
        return SYNTHETIC_MODELS[model_name](t)
    else:
        from models.physical_chains import PHYSICAL_MODELS
        params = model_params or {}
        return PHYSICAL_MODELS[model_name](chi_max=D, **params)


def _determine_verdict(omega_plus, omega_minus) -> str:
    if not omega_minus.is_finite():
        return 'T'
    if omega_minus.is_cofinite():
        return 'T'
    if omega_plus.is_empty():
        return 'F'
    if omega_plus.is_finite():
        return 'F'
    return 'U'


def _ordered_formula_names(pairings: Dict[str, List[str]]) -> List[str]:
    """Return selected formulas in preset order."""
    selected = {formula for formulas in pairings.values() for formula in formulas}
    ordered = [formula for formula in PRESET_FORMULAS if formula in selected]
    extra = sorted(selected - set(PRESET_FORMULAS))
    return ordered + extra


def _save_results(results: list,
                  requested_path: str | None,
                  title: str,
                  metadata: dict,
                  default_stem: str) -> str:
    """Save results as a Markdown report under result/."""
    timestamp_slug, generated_at = current_timestamp_pair()
    metadata = dict(metadata)
    metadata.setdefault('Generated at', generated_at)
    output_path = build_report_path(PROJECT_ROOT, requested_path, default_stem)
    if not requested_path:
        output_path = build_report_path(
            PROJECT_ROOT,
            None,
            f"{default_stem}_{timestamp_slug}",
        )
    save_markdown_report(results, output_path, title, metadata)
    print(f"\n[✓] Markdown report saved to {output_path}")
    return str(output_path)


def run_experiment(model_name: str, formula_arg: str, D: int = 16,
                   J: int = 1, timeout: float = 3600.0,
                   predicate_params: dict = None,
                   verbose: bool = True) -> BenchmarkResult:
    """Run a single model checking experiment.

    Args:
        model_name: e.g. 'aklt', 'tfim'
        formula_arg: preset name like 'Phi1' OR formula string like "G l_nz"
        D: bond dimension (must be power of 2 for synthetic models)
        J: starting threshold for predefined formulas
        timeout: max seconds before TO verdict
        predicate_params: dict of predicate parameters (eps, gamma, delta, period_k)
        verbose: print progress messages

    Returns:
        BenchmarkResult
    """
    if predicate_params is None:
        predicate_params = {}

    import signal as _sig

    # _TimeoutError inherits BaseException so existing `except Exception`
    # blocks inside the body never swallow it — it always propagates up.
    class _TimeoutError(BaseException):
        pass

    def _alarm_handler(signum, frame):
        raise _TimeoutError(f"Experiment exceeded {timeout:.0f}s timeout")

    _has_alarm = hasattr(_sig, 'SIGALRM') and timeout < 1e9
    _t0_exp = time.time()
    if _has_alarm:
        _sig.signal(_sig.SIGALRM, _alarm_handler)
        _sig.alarm(max(1, int(timeout)))

    build_time_s = 0.0
    spectral_time_s = 0.0

    try:
        # ── Setup ────────────────────────────────────────────────────────────
        clear_decomposition_cache()

        try:
            phi = resolve_formula(formula_arg, J)
        except ParseError as e:
            print(f"[error] Formula parse error: {e}")
            return BenchmarkResult(model=model_name, bond_dim=D, formula=formula_arg,
                                   verdict='ERR', runtime=0.0, peak_memory_mb=0.0,
                                   error=str(e))

        if verbose:
            print(f"\n{'─'*60}")
            print(f"  Model  : {model_name}")
            print(f"  Formula: {formula_to_str(phi)}")
            print(f"  D      : {D}")
            print(f"  Backend: {get_backend().upper()}  precision={get_precision()}")
            print(f"  Params : {predicate_params}")
            print(f"{'─'*60}")

        try:
            tensors = _build_mps_tensors(model_name, D)
        except Exception as e:
            print(f"[error] Failed to build MPS tensors: {e}")
            return BenchmarkResult(model=model_name, bond_dim=D, formula=formula_arg,
                                   verdict='ERR', runtime=0.0, peak_memory_mb=0.0,
                                   error=str(e))

        mps = MPS(tensors)
        if verbose:
            print(f"  Tensors: {mps.d} × ({mps.D}×{mps.D})")
            cptp = verify_cptp(tensors)
            print(f"  CPTP   : {'✓' if cptp else '✗'}")

        # ── Build transfer matrix ─────────────────────────────────────────────
        t_build = time.time()
        if verbose:
            print(f"  Building transfer matrix...", end='', flush=True)
        M_E = build_transfer_matrix(tensors)
        build_time_s = time.time() - t_build
        if verbose:
            print(f" ({build_time_s:.4g}s)", flush=True)
            print(f"  Precomputing eigenvalues...", end='', flush=True)

        # ── Eigenvalue precomputation (shared by spectral_analysis + solve_atomic)
        t_spec = time.time()
        _tensor_cache_key = _sa_cache_key(tensors)
        precomp_eigs = _precompute_eigenvalues(
            M_E, cache_key=_tensor_cache_key, mps_tensors=tensors)
        if verbose:
            n_eigs = len(precomp_eigs) if precomp_eigs is not None else 0
            print(f" {n_eigs} eigenvalues ({time.time()-t_spec:.4g}s)", flush=True)
            print(f"  Spectral analysis...", end='', flush=True)
        t_spec2 = time.time()
        sr, period, _, ssr = spectral_analysis(
            M_E, precomputed_eigenvalues=precomp_eigs, mps_tensors=tensors)
        spectral_time_s = time.time() - t_spec
        if verbose:
            print(f" ({time.time()-t_spec2:.4g}s)", flush=True)
            print(f"  ρ(M_E) : {sr:.8f}   period: {period}   ρ₂: {ssr:.8f}")

        # ── Formula solving ───────────────────────────────────────────────────
        tracemalloc.start()
        t0 = time.time()
        if verbose:
            print(f"  Solving formula...", flush=True)

        try:
            omega_plus, omega_minus = check_all(tensors, M_E, phi, predicate_params,
                                                verbose=verbose)
            elapsed = time.time() - t0
            _, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            verdict = _determine_verdict(omega_plus, omega_minus)
            if verbose:
                print(f"  Ω⁺    : {omega_plus}")
                print(f"  Ω⁻    : {omega_minus}")
                print(f"  Verdict: {verdict}   Time: {elapsed:.4g}s   Mem: {peak_mem/1024/1024:.4g}MB")

            return BenchmarkResult(
                model=model_name, bond_dim=D, formula=formula_arg,
                verdict=verdict, runtime=elapsed,
                peak_memory_mb=peak_mem / (1024 * 1024),
                build_time_s=build_time_s, spectral_time_s=spectral_time_s,
                solve_time_s=elapsed, backend=get_backend(), precision=get_precision(),
            )

        except Exception as e:
            elapsed = time.time() - t0
            tracemalloc.stop()
            print(f"[error] {e}")
            import traceback; traceback.print_exc()
            return BenchmarkResult(
                model=model_name, bond_dim=D, formula=formula_arg,
                verdict='ERR', runtime=elapsed, peak_memory_mb=0.0, error=str(e),
                build_time_s=build_time_s, spectral_time_s=spectral_time_s,
                backend=get_backend(), precision=get_precision(),
            )

    except _TimeoutError:
        elapsed = time.time() - _t0_exp
        try:
            tracemalloc.stop()
        except Exception:
            pass
        if verbose:
            print(f"  [TO] Experiment timed out after {elapsed:.4g}s")
        return BenchmarkResult(
            model=model_name, bond_dim=D, formula=formula_arg,
            verdict='TO', runtime=elapsed, peak_memory_mb=0.0,
            build_time_s=build_time_s, spectral_time_s=spectral_time_s,
            backend=get_backend(), precision=get_precision(),
        )

    finally:
        if _has_alarm:
            _sig.alarm(0)   # cancel alarm for next experiment


# ─── Subcommand handlers ───

def cmd_list(args):
    """List available models, formula presets, and atomic labels."""
    print("\n╔══════════════════════════════════════════════════╗")
    print("║          MPS Model Checker — Available Items      ║")
    print("╚══════════════════════════════════════════════════╝\n")

    print("SYNTHETIC MODELS  (D = 2^t, use --D 16/32/64/128)")
    print("─────────────────────────────────────────────────")
    for name in SYNTHETIC_MODELS:
        formulas = SYNTHETIC_PAIRINGS.get(name, [])
        print(f"  {name:<20}  default batch formulas: {', '.join(formulas)}")

    print("\nPHYSICAL MODELS  (requires: pip install physics-tenpy)")
    print("─────────────────────────────────────────────────────")
    for name, formulas in PHYSICAL_PAIRINGS.items():
        print(f"  {name:<20}  default batch formulas: {', '.join(formulas)}")

    print("\nPRESET FORMULAS  (pass as --formula PhiN)")
    print("─────────────────────────────────────────")
    descs = {
        'Phi1': 'X^{J-1} G(ℓ_nz ∧ ¬X¬ℓ_nz)          — stable state validity',
        'Phi2': 'X^{J-1} G(ℓ_bd ∧ X ℓ_bd)            — normalization preserved',
        'Phi3': 'X^{J-1} E G(ℓ_rat ∧ ¬X¬ℓ_rat)       — stable ratio decay',
        'Phi4': 'X^{J-1} G(ℓ_clust ∧ ¬ℓ_osc)         — clustering, no oscillation',
        'Phi5': 'X^{J-1} G(¬ℓ_per_k)                  — asymptotic aperiodicity',
        'Phi6': 'X^{J-1} E G(ℓ_lro ∧ ¬ℓ_clust)       — long-range order',
        'Phi7': 'X^{J-1} E G(ℓ_clust)                 — finite correlation length',
    }
    for name, desc in descs.items():
        print(f"  {name}: {desc}")

    print("\nATOMIC LABELS  (use in custom formula strings)")
    print("───────────────────────────────────────────────")
    labels = {
        'l_nz':    'val_N > 0                        (nonzero state)',
        'l_bd':    'val_N ∈ (1-ε, 1+ε)               (normalized)',
        'l_rat':   '|val_{N+1}/val_N| < γ            (ratio decay)',
        'l_clust': '|corr_{1,N}| < ε                 (finite corr. length)',
        'l_osc':   'sign(corr_{1,N}) ≠ sign(corr_{1,N+1})  (oscillation)',
        'l_lro':   '|corr_{1,N}| > δ                 (long-range order)',
        'l_per_k': 'val_N = val_{N+k}                (period-k, e.g. l_per_2)',
    }
    for label, desc in labels.items():
        print(f"  {label:<12} {desc}")

    print("\nFORMULA STRING SYNTAX  (--formula \"...\")")
    print("─────────────────────────────────────────────")
    examples = [
        ("G l_nz",                       "Globally nonzero"),
        ("G(l_nz and not l_osc)",        "Globally: nonzero and no oscillation"),
        ("F G l_lro",                    "Eventually always long-range order"),
        ("G F l_clust",                  "Infinitely often clustering"),
        ("l_nz -> l_bd",                 "Nonzero implies normalized"),
        ("X^5 G(l_clust and not l_osc)", "After 5 steps: G(cluster ∧ ¬osc)"),
        ("G(l_nz and not X not l_nz)",   "Stable validity (= Phi1 core)"),
        ("G(not l_per_2)",               "Never period-2"),
        ("E G(l_lro and not l_clust)",   "Eventually always LRO without clustering"),
    ]
    for fstr, desc in examples:
        print(f'  "{fstr}"')
        print(f'      → {desc}')

    print("\nPREDICATE PARAMETERS  (--params key=value ...)")
    print("────────────────────────────────────────────────")
    pparams = {
        'eps':      'tolerance for l_bd, l_clust    (default 0.01)',
        'gamma':    'threshold for l_rat            (default 1.0)',
        'delta':    'threshold for l_lro            (default 0.01)',
        'period_k': 'period k for Phi5 / l_per_k   (default 2)',
    }
    for k, v in pparams.items():
        print(f"  {k:<12} {v}")
    print()


def cmd_run(args):
    """Run a single experiment."""
    params = _parse_params(args.params)

    result = run_experiment(
        model_name=args.model,
        formula_arg=args.formula,
        D=args.D,
        J=args.J,
        timeout=args.timeout,
        predicate_params=params,
        verbose=True,
    )

    print(f"\n{'═'*60}")
    print(f"  RESULT: {format_result(result)}")
    print(f"{'═'*60}")

    _save_results(
        [result],
        args.output,
        title="MPS Single Experiment Report",
        metadata={
            'Scope': 'single experiment',
            'Model': result.model,
            'Formula': result.formula,
            'Bond dimension': result.bond_dim,
            'J': args.J,
            'Timeout (s)': args.timeout,
            'Predicate params': params,
        },
        default_stem=f"single_{result.model}_{result.formula}_D{result.bond_dim}",
    )

    return 0 if result.verdict not in ('ERR',) else 1


def cmd_run_all(args):
    """Run all (or filtered) experiments."""
    params = _parse_params(args.params)

    # Determine which models to run
    if args.type == 'synthetic':
        pairings = SYNTHETIC_PAIRINGS
    elif args.type == 'physical':
        pairings = PHYSICAL_PAIRINGS
    else:
        pairings = ALL_PAIRINGS

    if args.models:
        pairings = {k: v for k, v in pairings.items() if k in args.models}

    # Determine D values
    d_values = args.D or [16, 32]

    # Determine formula filter
    formula_filter = set(args.formulas) if args.formulas else None

    selected_pairings = {}
    for model_name, formula_names in pairings.items():
        selected = formula_names
        if formula_filter:
            selected = [f for f in formula_names if f in formula_filter]
        if selected:
            selected_pairings[model_name] = selected

    pairings = selected_pairings

    results = []
    total = sum(len(v) * len(d_values) for v in pairings.values())
    done = 0

    if total == 0:
        print("[warn] No experiments matched the requested model/formula filters.")
        return 0

    print(f"\n{'═'*60}")
    print(f"  Running {total} experiment(s)")
    print(f"  Models : {list(pairings.keys())}")
    print(f"  D vals : {d_values}")
    if formula_filter:
        print(f"  Formulas: {sorted(formula_filter)}")
    print(f"{'═'*60}")

    # Build task list
    tasks = []
    for model_name, formula_names in pairings.items():
        for D in d_values:
            for fname in formula_names:
                tasks.append((model_name, fname, D))

    jobs = getattr(args, 'jobs', 1) or 1
    backend_name = get_backend()
    if jobs > 1 and backend_name == 'cpu':
        # Parallel execution across experiments (CPU only; each worker has
        # independent caches since clear_decomposition_cache is called per run).
        import multiprocessing as mp
        ctx = mp.get_context('fork' if sys.platform != 'darwin' else 'spawn')
        print(f"\n[parallel] Running {total} experiments across {jobs} workers...")
        with ctx.Pool(jobs, initializer=_worker_init,
                      initargs=(backend_name, args.precision)) as pool:
            worker_args = [(t[0], t[1], t[2], args.J, args.timeout, params)
                           for t in tasks]
            for i, result in enumerate(pool.imap(_worker_run_experiment, worker_args), 1):
                print(f"[{i}/{total}] {format_result(result)}")
                results.append(result)
    else:
        for i, (model_name, fname, D) in enumerate(tasks, 1):
            print(f"\n[{i}/{total}]", end=' ')
            result = run_experiment(
                model_name=model_name,
                formula_arg=fname,
                D=D,
                J=args.J,
                timeout=args.timeout,
                predicate_params=params,
                verbose=True,
            )
            results.append(result)

    # Print summary table
    print(f"\n\n{'═'*70}")
    print("  SUMMARY")
    print(f"{'═'*70}")
    print_table(results)

    selected_formulas = _ordered_formula_names(pairings)
    _save_results(
        results,
        args.output,
        title="MPS Batch Experiment Report",
        metadata={
            'Scope': 'batch experiment',
            'Run type': args.type,
            'Models': list(pairings.keys()),
            'Formulas': selected_formulas,
            'Bond dimensions': d_values,
            'J': args.J,
            'Timeout (s)': args.timeout,
            'Predicate params': params,
            'Total experiments': total,
        },
        default_stem=f"batch_{args.type}",
    )

    return 0


# ─── Argument parser ───

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='mps-checker',
        description='MPS Model Checker: verify LCL properties of Matrix Product States.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--backend', choices=['cpu', 'cuda', 'mps', 'auto'],
        default='auto',
        help='Array backend: cpu (numpy), cuda (CuPy/NVIDIA), mps (MLX/Apple Silicon), '
             'or auto (default — detect best available)')
    parser.add_argument('--precision', choices=['f32', 'f64'], default='f64',
        help='Float precision (only CUDA honors f32; default: f64)')
    parser.add_argument('--jobs', type=int, default=1,
        help='Parallel worker processes for run-all on CPU backend (default: 1 = sequential)')
    parser.add_argument('--overlap-streams', action='store_true', default=False,
        help='CUDA only: overlap next experiment build with current eigendecomp (experimental)')
    # Deprecated alias
    parser.add_argument('--gpu', action='store_true', default=False,
        help=argparse.SUPPRESS)  # deprecated: use --backend cuda
    sub = parser.add_subparsers(dest='command', required=True)

    # ── list ──
    p_list = sub.add_parser('list',
        help='List available models, formulas, and atomic labels')

    # ── run ──
    p_run = sub.add_parser('run',
        help='Run a single model checking experiment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""Run a single LCL model checking experiment.

Examples:
  python main.py run --model aklt --formula Phi1 --D 16
  python main.py run --model cluster --formula "G(l_nz and not l_osc)" --D 32
  python main.py run --model near_critical --formula "F G l_lro" --D 16 --params eps=0.05
  python main.py run --model aklt --formula Phi1 --D 16 --output thesis_single
""")
    p_run.add_argument('--model', required=True,
        choices=ALL_MODELS,
        help='Model name')
    p_run.add_argument('--formula', required=True,
        metavar='FORMULA',
        help='Preset (Phi1..Phi7) or formula string, e.g. "G(l_nz and not l_osc)"')
    p_run.add_argument('--D', type=int, default=16,
        help='Bond dimension (power of 2, default: 16)')
    p_run.add_argument('--J', type=int, default=1,
        help='Starting threshold J for predefined formulas (default: 1)')
    p_run.add_argument('--timeout', type=float, default=3600.0,
        help='Timeout in seconds (default: 3600)')
    p_run.add_argument('--params', nargs='*', default=[],
        metavar='KEY=VALUE',
        help='Predicate parameters, e.g. --params eps=0.01 gamma=0.9 period_k=2')
    p_run.add_argument('--output', metavar='FILE',
        help='Optional Markdown filename under result/ (default: auto-generated .md report)')

    # ── run-all ──
    p_all = sub.add_parser('run-all',
        help='Run all (or filtered) experiments across the selected model/formula grid',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""Run all experiments matching the specified filters.

Examples:
  python main.py run-all --type synthetic --D 16
  python main.py run-all --models aklt cluster --D 16 32 --formulas Phi1 Phi2
  python main.py run-all --type synthetic --D 16 32 64 128 --output full_synthetic_report
""")
    p_all.add_argument('--type', choices=['synthetic', 'physical', 'all'],
        default='synthetic',
        help='Which model families to run (default: synthetic)')
    p_all.add_argument('--models', nargs='+',
        choices=ALL_MODELS,
        help='Filter to specific models')
    p_all.add_argument('--formulas', nargs='+',
        metavar='FORMULA',
        help='Filter to specific formula names (Phi1..Phi7)')
    p_all.add_argument('--D', nargs='+', type=int,
        metavar='D',
        help='Bond dimensions to test (default: 16 32)')
    p_all.add_argument('--J', type=int, default=1,
        help='Starting threshold J (default: 1)')
    p_all.add_argument('--timeout', type=float, default=3600.0,
        help='Timeout per experiment in seconds (default: 3600)')
    p_all.add_argument('--params', nargs='*', default=[],
        metavar='KEY=VALUE',
        help='Predicate parameters applied to all experiments')
    p_all.add_argument('--output', metavar='FILE',
        help='Optional Markdown filename under result/ (default: auto-generated .md report)')

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # ── Backend setup ──
    # Legacy --gpu overrides --backend auto to cuda
    backend_arg = args.backend
    if args.gpu and backend_arg == 'auto':
        backend_arg = 'cuda'
        print("[warn] --gpu is deprecated; use --backend cuda")

    try:
        active = enable_backend(backend_arg)
    except RuntimeError as e:
        print(f"[backend] {e}")
        print("[backend] Falling back to CPU.")
        active = enable_backend('cpu')

    set_precision(args.precision)

    reason = ''
    if args.backend == 'auto':
        reason = f' (auto-detected: {active})'
    print(f"[backend] Using {active.upper()}{reason}  precision={get_precision()}")

    if active == 'cpu' and args.jobs > 1:
        print(f"[info] --jobs {args.jobs} enabled (multiprocessing for run-all)")
    if active != 'cpu' and args.jobs > 1:
        print(f"[warn] --jobs>1 only supported on CPU backend; forcing jobs=1")
        args.jobs = 1
    if args.overlap_streams and active != 'cuda':
        print(f"[warn] --overlap-streams only supported on CUDA; ignored")
        args.overlap_streams = False

    if args.command == 'list':
        cmd_list(args)
        return 0
    elif args.command == 'run':
        return cmd_run(args)
    elif args.command == 'run-all':
        return cmd_run_all(args)


if __name__ == '__main__':
    sys.exit(main())
