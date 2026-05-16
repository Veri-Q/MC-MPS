# MPS Model Checker

Official implementation of **Model Checking Matrix Product States against Linear Chain Logic**.

Verify Linear Chain Logic (LCL) properties of Matrix Product States (MPS).

## Requirements

Three install profiles — pick the one that matches your hardware:

### CPU (Linux / macOS / Windows)
```bash
pip install -r requirements-cpu.txt
```

### CUDA / NVIDIA GPU (Linux)
```bash
pip install -r requirements-cuda.txt
# then adjust the cupy-cudaXXx pin in that file to match your CUDA version
```
See https://docs.cupy.dev/en/stable/install.html

### Apple Silicon (macOS M-series, MLX)
```bash
pip install -r requirements-mps.txt
```

### Selecting the backend at runtime

```bash
python3 main.py --backend auto   run ...    # auto-detect (default)
python3 main.py --backend cpu    run ...
python3 main.py --backend cuda   run ...
python3 main.py --backend mps    run ...    # Apple Silicon MLX
```

Extra flags:
- `--precision {f32,f64}` — CUDA only, default f64. f32 uses tensor cores (~2-3× at D=128) but needs ρ<0.99 for stable eigenvalue reconstruction.
- `--jobs N` — CPU only, parallelizes `run-all` across N workers.
- `--overlap-streams` — CUDA only, experimental dual-stream build/eigendecomp overlap.

### Physics models (optional)
```bash
pip install physics-tenpy
```

## Selected Formulas

The built-in experiment presets are the seven formulas `Phi1` to `Phi7`.

| Preset | Display | Formula | Meaning |
| --- | --- | --- | --- |
| `Phi1` | `Φ₁` | `G(l_nz ∧ ¬X¬l_nz)` | Stable state validity |
| `Phi2` | `Φ₂` | `G(l_bd ∧ X l_bd)` | Normalization preserved |
| `Phi3` | `Φ₃` | `E G(l_rat ∧ ¬X¬l_rat)` | Stable ratio decay |
| `Phi4` | `Φ₄` | `G(l_clust ∧ ¬l_osc)` | Clustering without oscillation |
| `Phi5` | `Φ₅` | `G(¬l_per_k)` | Asymptotic aperiodicity |
| `Phi6` | `Φ₆` | `E G(l_lro ∧ ¬l_clust)` | Long-range order |
| `Phi2_prime` | `Φ₂‘` | `E G(l_bd ∧ l_clust)` | Finite correlation length |

## Selected Models

### Synthetic models

| Internal name | Report name | Notes |
| --- | --- | --- |
| `aklt` | `AKLT-like` | Synthetic channel family |
| `cluster` | `Cluster-like` | Synthetic channel family |
| `near_critical` | `Near-critical` | Synthetic channel family |
| `periodic` | `Periodic` | Synthetic channel family |
| `random_gapped` | `Random gapped` | Synthetic channel family |

### Physical models

| Internal name | Report name | Notes |
| --- | --- | --- |
| `tfim` | `TFIM` | Transverse-field Ising model |
| `xxz` | `XXZ` | XXZ spin chain |
| `kitaev` | `Kitaev chain` | Kitaev superconducting chain |

## Usage

```bash
python3 main.py run --model aklt --formula Phi1 --D 16
python3 main.py run --model tfim --formula Phi4 --D 32
```

```bash
python3 main.py run-all --type synthetic --D 16 --output full_synthetic_d16
python3 main.py run-all --type physical --D 16 32 --output full_physical_d16_d32
python3 main.py run-all --type all --D 16 --output full_all_d16
```

```bash
python3 main.py run-all --type synthetic --models aklt cluster --formulas Phi1 Phi2 --D 16
python3 main.py run-all --type physical --models tfim xxz --formulas Phi6 Phi7 --D 16 32
```

### GPU acceleration

The old `--gpu` flag is kept as a deprecated alias for `--backend cuda`.
Use `--backend {cpu,cuda,mps,auto}` instead:

```bash
# NVIDIA CUDA
python3 main.py --backend cuda run --model aklt --formula Phi1 --D 128
python3 main.py --backend cuda --precision f32 run-all --type synthetic --D 128

# Apple Silicon MLX
python3 main.py --backend mps  run-all --type synthetic --D 16 32 64

# CPU with multiprocessing
python3 main.py --backend cpu  --jobs 8 run-all --type synthetic --D 16 32
```

GPU acceleration is most beneficial at large bond dimensions (D ≥ 64)
where matrix operations dominate runtime.

### Backend benchmark

Compare CPU / CUDA / MPS end-to-end:

```bash
python3 -m experiments.backend_bench --report --D 16 32
python3 -m experiments.backend_bench --check-parity
```
