# CUDA XLA training state and startup

The installed 0.9.4.dev8 CUDA XLA route spent 2.89–3.74 seconds compiling the initial training block on an NVIDIA RTX PRO 5000 Blackwell. A loop that executes the requested Adam updates directly shortened warm fitting by 22–33% across four frozen workloads. Fresh total time changed by −6.6% to +4.3% against the installed CUDA XLA route. Compiled MLX controls still led fresh time, and one inverse result missed the fixed-work coefficient tolerance. Both loop and state-layout changes remain experimental. [Frozen runs](frozen.jsonl) · [Compilation measurements](compile-profile.json)

## How the runs were matched

The initial profile compiled the stock block explicitly and measured lowering and compilation separately. It includes 100 updates for inspection. The paired benchmark used 1,500 updates, float32, the existing matched-suite targets, identical clouds, initial weights, architectures and schedules, and three independent accuracy checks across seeds. Each trial used a fresh process on the same physical GPU. Fresh time includes setup, compilation, synchronized fitting and validation. Warm time excludes the first block. Time to target includes work through the first passing validation. RSS is measured on the host and allocated-memory peaks use each GPU runtime's own accounting. [Matched protocol](../../nexde-protocol.md) · [Targets](../../target_suite.json)

XLA normally scans a fixed-size block and checks whether each update should run. The dynamic variant iterates only up to the requested count. The packed variant flattens each of the parameters and two Adam moments into a separate array across the loop boundary. The combined variant uses both changes. All variants use the installed native derivative and loss-gradient routines. The candidate and controls pass through the same initial-gradient and held-out checks. [Replay source](state_probe.py)

| Profiling case | Lowering s | Block compile s | HLO fusions | Compiler temporary MiB |
|---|---:|---:|---:|---:|
| 1D Poisson | 0.101 | 3.059 | 31 | 2.41 |
| 2D Poisson, 8,192 points | 0.076 | 3.743 | 36 | 60.84 |
| Heat, 8,192 points | 0.072 | 3.724 | 38 | 48.25 |
| Inverse diffusion | 0.080 | 3.624 | 34 | 2.13 |
| Caputo fractional ODE | 0.057 | 2.889 | 27 | 3.01 |

## Two-seed development screen

Changes are paired medians against installed CUDA XLA in the order fresh, warm, and time to target. Negative values mean shorter runs. The fixed-work medians use qualifying pairs, and time to target uses pairs that reached the common target. The combined variant missed the coefficient comparison for one inverse seed. [Forty trial records](development.jsonl)

| Case | Dynamic loop | Packed state | Packed and dynamic |
|---|---:|---:|---:|
| 1D Poisson | −3.5%, −20.9%, −3.1% | −5.7%, −22.9%, −5.3% | −2.3%, −21.8%, −1.8% |
| 2D Poisson, 8,192 points | +2.2%, −12.0%, +2.7% | +6.1%, −17.1%, +6.9% | +6.1%, −13.0%, +6.7% |
| Heat, 8,192 points | +9.4%, −11.0%, +10.1% | −4.0%, −20.1%, −3.6% | +1.7%, −18.5%, +2.4% |
| Inverse diffusion | −6.8%, −33.0%, −6.3% | −5.0%, −19.5%, −4.7% | −4.4%, −35.0%, −5.5% (fixed work 1/2) |
| Caputo fractional ODE | −1.5%, −22.4%, −1.0% | +1.0%, −15.2%, +1.4% | −0.4%, −24.4%, +0.3% |

## Three-seed frozen replay

The second run evaluated the dynamic loop on four cases using the original frozen seeds. It completed 72 independent processes with zero execution errors. The table uses paired medians. For each seed and clock, the fastest eligible external control was chosen from compiled MLX AD, compiled MLX jet AD and PINNx. The selected external warm control was PINNx on every seed. One of the three inverse fixed-work pairs missed the strict coefficient tolerance against the selected fresh control, compiled MLX AD. On that seed, the relative errors in diffusivity were 63.7 ppm with the dynamic loop, 56.4 ppm with stock CUDA XLA, 34.9 ppm with NeXDE CUDA MLX and 12.5 ppm with compiled MLX AD. The timing observation remains in the table. [Per-seed errors, memory, losses and timings](frozen.jsonl)

| Case | Fresh vs stock XLA | Warm vs stock XLA | Target vs stock XLA | Fresh vs fastest external | Warm vs fastest external | Target vs fastest external | Fresh pairs within accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1D Poisson | +4.3% | −22.2% | +4.9% | +217.5% | −32.6% | +535.3% | 3/3 |
| Inverse diffusion | −6.6% | −33.0% | −6.0% | +229.2% | −38.4% | +469.2% | 2/3 |
| Caputo fractional ODE | −0.2% | −22.4% | +0.5% | +382.2% | −33.0% | +644.9% | 3/3 |
| Index-one DAE | −1.7% | −26.1% | −0.7% | +243.7% | −34.4% | +542.6% | 3/3 |

### Observed solver medians

The pooled field error uses the independent reference and the loss is the final common fitting objective. A median across seeds can combine different observations for each column. The raw rows carry per-field errors and, where applicable, the diffusivity error for every seed.

| Case | Solver | Fresh s | Warm s | Target s | Final loss | Field L2 | Host MiB | GPU MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1D Poisson | NeXDE CUDA XLA | 5.105 | 0.132 | 4.988 | 2.45683e-4 | 0.0054% | 1,437.9 | 160.2 |
| 1D Poisson | Dynamic CUDA XLA | 5.325 | 0.103 | 5.233 | 2.44603e-4 | 0.0054% | 1,423.4 | 160.2 |
| 1D Poisson | NeXDE CUDA MLX | 1.272 | 0.635 | 0.720 | 2.42888e-4 | 0.0053% | 920.8 | 18.4 |
| 1D Poisson | Compiled MLX AD | 1.692 | 0.951 | 0.866 | 2.47583e-4 | 0.0054% | 988.5 | 19.2 |
| 1D Poisson | Compiled MLX jet AD | 1.681 | 1.000 | 0.846 | 2.43588e-4 | 0.0053% | 944.7 | 30.4 |
| 1D Poisson | PINNx | 12.643 | 0.152 | 12.500 | 2.46073e-4 | 0.0054% | 2,198.6 | 160.2 |
| Inverse diffusion | NeXDE CUDA XLA | 6.093 | 0.131 | 5.980 | 2.66438e-3 | 0.1216% | 1,503.0 | 160.2 |
| Inverse diffusion | Dynamic CUDA XLA | 5.694 | 0.089 | 5.619 | 2.65889e-3 | 0.1214% | 1,491.6 | 160.2 |
| Inverse diffusion | NeXDE CUDA MLX | 1.359 | 0.663 | 0.868 | 2.66995e-3 | 0.1222% | 960.5 | 15.3 |
| Inverse diffusion | Compiled MLX AD | 1.758 | 0.992 | 1.025 | 2.68524e-3 | 0.1233% | 1,000.1 | 16.7 |
| Inverse diffusion | Compiled MLX jet AD | 1.758 | 1.049 | 1.009 | 2.66401e-3 | 0.1216% | 959.3 | 26.1 |
| Inverse diffusion | PINNx | 12.033 | 0.145 | 11.926 | 2.75670e-3 | 0.1260% | 2,202.1 | 160.2 |
| Caputo fractional ODE | NeXDE CUDA XLA | 5.940 | 0.149 | 5.780 | 4.25309e-6 | 0.1984% | 1,470.2 | 130.0 |
| Caputo fractional ODE | Dynamic CUDA XLA | 5.859 | 0.116 | 5.731 | 4.25309e-6 | 0.1984% | 1,446.5 | 130.0 |
| Caputo fractional ODE | NeXDE CUDA MLX | 1.084 | 0.453 | 0.702 | 4.25310e-6 | 0.1984% | 939.6 | 27.4 |
| Caputo fractional ODE | Compiled MLX AD | 1.227 | 0.560 | 0.754 | 4.25310e-6 | 0.1984% | 941.7 | 30.6 |
| Caputo fractional ODE | Compiled MLX jet AD | 1.438 | 0.756 | 0.805 | 4.25312e-6 | 0.1984% | 921.5 | 45.4 |
| Caputo fractional ODE | PINNx | 12.468 | 0.172 | 12.315 | 4.25310e-6 | 0.1984% | 2,162.6 | 160.2 |
| Index-one DAE | NeXDE CUDA XLA | 5.626 | 0.114 | 5.451 | 2.67778e-5 | 0.5457% | 1,490.8 | 128.8 |
| Index-one DAE | Dynamic CUDA XLA | 5.634 | 0.085 | 5.514 | 2.67778e-5 | 0.5457% | 1,474.5 | 128.8 |
| Index-one DAE | NeXDE CUDA MLX | 1.354 | 0.622 | 0.788 | 2.67777e-5 | 0.5457% | 1,090.7 | 13.2 |
| Index-one DAE | Compiled MLX AD | 1.756 | 0.970 | 0.862 | 2.67778e-5 | 0.5457% | 1,117.5 | 11.3 |
| Index-one DAE | Compiled MLX jet AD | 1.639 | 0.896 | 0.842 | 2.67778e-5 | 0.5457% | 1,087.1 | 16.1 |
| Index-one DAE | PINNx | 12.656 | 0.129 | 12.531 | 2.67778e-5 | 0.5457% | 2,216.2 | 128.8 |

## Inverse precision audit

This diagnostic used the installed 0.9.4.dev9 wheel to investigate the fixed-work inverse miss. NeXDE CUDA MLX and compiled MLX autodiff used full float32 on the same NVIDIA GPU. A float64 JAX forward-mode implementation ran on the workstation CPU with the same input samples, observed labels, initial weights, width, and 1,500-update Adam schedule. All three arms held the fitting objective fixed. Interleaved runs recorded gradients and field checks at eight checkpoints from initialization through update 1,500. The timing replay above provides the performance evidence. [Diagnostic source](inverse_gradient_audit.py) · [Raw state checks](inverse-gradients.jsonl)

At the same initialization, both CUDA gradients were within `1.21e-7` relative L2 error of the float64 gradient across all five trials. On seed 80329 the maximum difference between the two CUDA parameter states was `7.45e-8` at update 100 and `3.13e-3` at update 1,500. The float64 trajectory had lower coefficient error on the two development diffusion seeds and higher error on the frozen miss. On the final CUDA weights for seed 80329, minimizing the training objective in the diffusivity alone would move its signed error from −34.87 to −49.79 ppm. These observations favor evaluating changes to joint optimization over a precision-only fix for this case.

| Case | Seed | NeXDE CUDA MLX | Compiled MLX autodiff | CPU-XLA float64 |
|---|---:|---:|---:|---:|
| Inverse diffusion | 96907 | +340.34 ppm | +360.97 ppm | +260.19 ppm |
| Inverse diffusion | 96931 | +783.44 ppm | +821.71 ppm | +697.53 ppm |
| Inverse field | 96907 | −883.34 ppm | −883.34 ppm | −882.29 ppm |
| Inverse field | 96931 | −2,013.50 ppm | −2,013.50 ppm | −2,017.12 ppm |
| Inverse diffusion | 80329 | −34.87 ppm | −12.46 ppm | −137.84 ppm |

Signed relative coefficient errors compare the last fixed-budget iterate to the known physical value. The same-state CUDA gradient checks use the change in the first Adam moment from zero. Conditional optima use the float64 gradient and curvature in the coefficient direction with the network fixed. The raw record also includes the common loss and held-out field error.

## Reproduce

A later installed-wheel experiment measures a shared gradient-inspection buffer and per-loop XLA command buffers. It reports both equal-update warm and fresh performance against compiled JAX. [Command-buffer replay](command-buffer.md)

Use an installed 0.9.4.dev8 wheel and the versions in the raw metadata. The comparison ran with JAX/JAXLIB 0.10.2, MLX 0.32.5 and PINNx 0.0.4. Select an idle NVIDIA device. [Source and record checksums](SHA256SUMS)

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_CACHE_DISABLE=1 MLX_ENABLE_TF32=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=benchmarks
probe=benchmarks/experimental/cuda-xla-state
python "$probe/state_probe.py" --wheel /path/to/nexde.whl
python "$probe/state_probe.py" --wheel /path/to/nexde.whl --frozen \
  --variant xla-dynamic --controls --case poisson1d --case inverse-diffusion \
  --case caputo --case index1-dae
NEXDE_HLO_FILE=/tmp/nexde-poisson.hlo python "$probe/profile_compile.py" \
  --worker --device cuda --case poisson1d --seed 80311 --method nexde-cuda-xla \
  --dev-steps 100 --gradient /tmp/nexde-poisson.npy \
  --started "$(python -c 'from time import perf_counter; print(perf_counter())')"
```

To repeat the inverse audit, install the 0.9.4.dev9 wheel with the dependency versions recorded in `inverse-gradients.jsonl`. Use the same CUDA environment and run the development seeds and frozen diagnostic separately.

```sh
for case in inverse-diffusion inverse-field; do
  for seed in 96907 96931; do
    python "$probe/inverse_gradient_audit.py" --wheel /path/to/nexde.whl --case "$case" --seed "$seed"
  done
done
python "$probe/inverse_gradient_audit.py" --wheel /path/to/nexde.whl --case inverse-diffusion --seed 80329
```
