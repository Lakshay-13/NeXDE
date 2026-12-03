# CUDA startup and time-to-target experiments

An RTX PRO 5000 Blackwell ran 21 process-fresh profiles and 360 controlled development trials using the installed NeXDE 0.9.4.dev13 wheel. The phase profiles held the model, equations, points, and float32 precision constant. The paired experiments used development seeds and the published Adam budget, accuracy gates, and held-out checks. The process clocks pay for startup, compilation, synchronization, and the relevant validation. [Frozen comparison protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite) · [Raw records and checksums](../../data/cuda-target-dev13/)

## Startup phases

Each value is the median elapsed time for that phase across the 21 profiles. The initial gradient includes evaluation and synchronization on the device. Both 50-update fit phases are synchronized. [Phase driver](phase_probe.py) · [Raw profiles](../../data/cuda-target-dev13/phase_probe.jsonl)

| Phase | Median ms |
|---|---:|
| Process startup | 34.8 |
| NumPy import | 38.3 |
| Benchmark and package imports | 44.7 |
| Collocation construction | 0.4 |
| MLX import | 178.2 |
| Model and objective preparation | 21.5 |
| Initial gradient | 207.1 |
| First 50 Adam updates | 96.3 |
| Second 50 Adam updates | 22.4 |
| Third 50 Adam updates | 21.4 |

## Paired experiments

Relative changes are medians across the recorded pairs. Negative values indicate less time. Accuracy counts use the original paired final field and coefficient limits. Target-time medians use pairs where both fits reached the threshold and passed the initialization check. The readout warm starts pay for their extra training before the fixed Adam schedule. Warm time excludes the first synchronized training block, and the target check runs every 100 Adam updates. [Inspection driver](cuda_inspection_screen.py) · [Warm-start driver](cuda_readout_warm_start.py) · [Preparation driver](cuda_preparation_screen.py) · [Blackwell driver](cuda_cubin_screen.py) · [Native Adam driver](cuda_fused_adam_screen.py)

| Candidate | Final accuracy pairs | Fresh time | Warm time | Time to target |
|---|---:|---:|---:|---:|
| Compile gradient inspection separately | 21/21 | +1.3% | −2.3% | +2.1% |
| Share the Adam graph with gradient inspection | 21/21 | +0.6% | +2.6% | +0.4% |
| Batch small Adam rate-correction inputs | 21/21 | −0.1% | +1.5% | −1.5% |
| One readout update before Adam | 17/24 | +8.5% | −0.9% | +4.4% |
| Three readout updates before Adam | 17/24 | +12.2% | +0.6% | +6.8% |
| Batch the objective's initial device evaluations | 30/30 | +0.2% | −0.1% | −0.4% |
| Pack only the required output derivative planes | 30/30 | +0.7% | +0.4% | −0.9% |
| Preassemble the same PTX for Blackwell | 30/30 | −1.4% | −1.2% | −0.2% |
| Update all Adam arrays in one kernel with fused multiply-add | 18/18 | −1.8% | −1.4% | −1.0% |
| Update all Adam arrays in one kernel with rounding per operation | 18/18 | −0.7% | −0.9% | +1.0% |

The compiled inspection methods increased setup time by 11.5% and 9.9% respectively. A single readout update helped the inverse field reach its target 14.5% sooner, and its full fit took 13.5% longer. The damped oscillator missed its target on all six readout-initialized fits. The Poisson ODE missed the final paired accuracy check with both warm-start budgets on all three seeds. The native Adam option with fused multiply-add reached the inverse-diffusion target 10.9% sooner and the bundle target 7.4% later. The raw files preserve per-seed losses, timings, memory, and qualification. All candidates missed their predeclared development gates. [Representative external replay and open CUDA gates](../../representative-dev12.md#suite-results)

## Early Adam schedules

The installed dev14 CUDA MLX wheel ran 117 fresh fits on the RTX PRO 5000 Blackwell. This screen compared two early rate schedules against the existing NeXDE schedule on all 13 representative workloads and three development seeds. The run held the models, precision, points, final update budgets, and held-out thresholds fixed. The two inverse fits used 200 Adam updates followed by 20 readout updates in all arms. The process counted startup, setup, compilation, validation, and synchronization. [Driver](schedule_screen.py) · [Raw records and checksums](../../data/cuda-schedule-dev14/)

The double-rate schedule used 0.006 for the first 400 updates. The pulse used 0.009 for the first 200, followed by 0.006 through update 600. Each arm then returned to the baseline 0.003 and its two later drops. The development gate required every final paired accuracy check and every held-out target, with median time ratios at most 0.95 for target, 1.05 for fresh, and 1.03 for warm.

| Candidate | Final accuracy pairs | Target pairs | Fresh ratio | Warm ratio | Target ratio |
|---|---:|---:|---:|---:|---:|
| Double early rate | 27/39 | 39/39 | 0.997 | 0.982 | 0.976 |
| Early rate pulse | 23/39 | 39/39 | 1.000 | 0.967 | 0.968 |

| Workload | Double final pairs · target ratio | Pulse final pairs · target ratio |
|---|---|---|
| Poisson ODE | 2/3 · 1.119 | 1/3 · 1.000 |
| Poisson PDE, 4,096 points | 1/3 · 1.022 | 1/3 · 0.991 |
| Poisson PDE, 8,192 points | 2/3 · 1.040 | 1/3 · 1.053 |
| Heat, 4,096 points | 1/3 · 0.976 | 1/3 · 0.966 |
| Heat, 8,192 points | 1/3 · 0.961 | 1/3 · 1.071 |
| Inverse diffusion | 3/3 · 0.851 | 3/3 · 0.792 |
| Damped oscillator | 2/3 · 0.986 | 1/3 · 0.931 |
| Clamped beam | 3/3 · 0.924 | 3/3 · 0.932 |
| Caputo | 3/3 · 1.002 | 3/3 · 0.968 |
| Condition bundle | 2/3 · 0.950 | 2/3 · 0.953 |
| Spherical shell | 3/3 · 0.970 | 3/3 · 0.918 |
| Inverse field | 3/3 · 0.971 | 3/3 · 0.768 |
| Index-1 DAE | 1/3 · 0.969 | 0/3 · 1.015 |

Both schedules missed the development gate. The inverse-field pulse reached its target 23.2% sooner in this internal screen. The inverse-diffusion pulse reached its target 20.8% sooner. The independent external timing result remains the dev12 replay. [Full external timings and accuracy gates](../../representative-dev12.md#suite-results)

## Quasi-Newton schedules

The dev17 CUDA MLX wheel ran 117 fresh fits on an RTX PRO 5000 Blackwell. Each of the 13 representative workloads used three new development seeds. Both candidate policies ran 150 updates with the same float32 initial state, equations, training points, and independent validation as the reference. Pure L-BFGS used all 150 updates. The staged candidate used 50 Adam updates followed by 100 L-BFGS updates. The reference kept 1,500 Adam updates, or 200 Adam and 20 readout updates for the two inverse problems. All arms used the direct CUDA launch setting. [Driver](cuda_optimizers_screen.py) · [Raw losses, timing clocks, and peak memory](../../data/cuda-lbfgs-dev17/schedules.jsonl)

The development gate required every final accuracy pair, every held-out target, and a paired median target time ratio at most 0.94. The clock includes a fresh process, setup, compilation, device synchronization, and validation. The target ratios below include only pairs where both arms reached the common target. The budgets differ across arms, so compare fresh and warm fit durations with the update counts in the raw records.

| Workload | L-BFGS final pairs | L-BFGS target pairs · ratio | Adam then L-BFGS final pairs | Adam then L-BFGS target pairs · ratio |
|---|---:|---|---:|---|
| Poisson ODE | 3/3 | 3/3 · 0.896 | 0/3 | 3/3 · 0.923 |
| Poisson PDE, 4,096 points | 0/3 | 1/3 · 0.836 | 0/3 | 0/3 · — |
| Poisson PDE, 8,192 points | 0/3 | 1/3 · 1.126 | 0/3 | 0/3 · — |
| Heat, 4,096 points | 2/3 | 3/3 · 0.937 | 0/3 | 3/3 · 0.968 |
| Heat, 8,192 points | 2/3 | 3/3 · 0.949 | 0/3 | 3/3 · 1.051 |
| Inverse diffusion | 0/3 | 3/3 · 0.807 | 0/3 | 3/3 · 0.861 |
| Damped oscillator | 3/3 | 3/3 · 1.140 | 3/3 | 3/3 · 1.053 |
| Clamped beam | 3/3 | 3/3 · 1.134 | 3/3 | 3/3 · 1.172 |
| Caputo | 3/3 | 3/3 · 0.992 | 3/3 | 3/3 · 1.021 |
| Condition bundle | 3/3 | 3/3 · 0.958 | 3/3 | 3/3 · 0.866 |
| Spherical shell | 3/3 | 3/3 · 0.932 | 3/3 | 3/3 · 0.952 |
| Inverse field | 0/3 | 3/3 · 0.837 | 0/3 | 3/3 · 0.806 |
| Index-1 DAE | 3/3 | 3/3 · 0.866 | 3/3 | 3/3 · 0.844 |
| Pooled | 25/39 | 35/39 · 0.937 | 18/39 | 33/39 · 0.961 |

Both policies missed the development gate. The two inverse workloads reached the common target on all three seeds but needed better final field or coefficient accuracy to match the joint readout reference.

## Thin QR reuse for affine readout

The dev15 wheel ran 36 fresh fits on the RTX PRO 5000 Blackwell. Each fit used 20 readout updates, with either zero or 200 preceding Adam updates. The candidate factors the scaled affine residual Jacobian once as `J=QR`. Later steps project the residual with `Q.T` and solve the smaller augmented system with `R` and the current damping. The factorization, initialization and validation are included in the process clocks. [Driver](cuda_readout_qr_cache.py) · [Raw records and checksum](../../data/cuda-qr-cache-dev15/)

| Workload | Adam prefix | Final and target pairs | Fresh ratio | Warm ratio | Target ratio |
|---|---:|---:|---:|---:|---:|
| Condition bundle | 0 | 3/3 | 1.108 | 0.934 | 1.108 |
| Condition bundle | 200 | 3/3 | 1.011 | 1.127 | 1.011 |
| Inverse field | 0 | 3/3 | 0.944 | 0.940 | 0.944 |
| Inverse field | 200 | 3/3 | 0.998 | 0.943 | 0.998 |
| Index-1 DAE | 0 | 3/3 | 1.006 | 1.031 | 1.006 |
| Index-1 DAE | 200 | 3/3 | 0.987 | 0.958 | 0.987 |

All 18 pairs passed the final-accuracy and held-out target checks. The pooled median target ratio was 1.002 against a development gate of 0.95. The zero-prefix inverse-field case used 5.6% less target time. The zero-prefix condition bundle used 10.8% more. This experiment retains the installed optimizer as the reference implementation.

## CUDA-library readout QR

The dev17 prototype passed six independent numerical checks and all 30 paired fit accuracy checks. Its warm fit took 58.5% less time than the identical schedule with portable QR. Fresh time to the held-out target fell by 1.1%, below the 5% development gate. [Timings, losses, and reproduction](../cuda-readout-qr/README.md)

## Initial kernel loading and launch policy

The dev17 trace separated model binding, the first gradient, and the first training block. The development runs checked eager, partially compiled, and direct CUDA launches, plus fixed-term preparation in a separate wheel. [Kernel timings, accuracy, losses, and launch replay](../cuda-launch-policy/README.md)

## Reproduce

Use the pinned NeXDE Linux wheel, MLX 0.32.5, and one visible NVIDIA device. These commands use the same runtime precision and disable CUDA driver cache reuse. The installed MLX runtime can reuse its standard compiled kernels. [Driver checksums](SHA256SUMS) · [MLX compiled kernel API](https://ml-explore.github.io/mlx/build/html/python/fast.html) · [NVIDIA binary compatibility](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)

```sh
export PYTHONPATH="$PWD/benchmarks"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 CUDA_CACHE_DISABLE=1
python benchmarks/experimental/cuda-target/phase_probe.py
python benchmarks/experimental/cuda-target/cuda_inspection_screen.py --wheel "$WHEEL"
python benchmarks/experimental/cuda-target/cuda_readout_warm_start.py --wheel "$WHEEL"
python benchmarks/experimental/cuda-target/cuda_preparation_screen.py --wheel "$WHEEL"
python benchmarks/experimental/cuda-target/schedule_screen.py --wheel "$DEV14_WHEEL"
python benchmarks/experimental/cuda-target/cuda_readout_qr_cache.py --wheel "$DEV15_WHEEL"
python benchmarks/experimental/cuda-target/cuda_optimizers_screen.py --wheel "$DEV17_WHEEL" > cuda-lbfgs.jsonl
```

For the Blackwell trial, assemble the installed wheel's original portable PTX files using the recorded CUDA 13 toolkit and pass the resulting binaries to the same MLX launch API. The driver checks compute capability 12.0.

```sh
trial_dir=$(mktemp -d)
ptx_dir=$(python -c "from importlib.resources import files; print(files('nexde') / 'data' / 'cuda_jets')")
cp benchmarks/experimental/cuda-target/cuda_cubin_screen.py "$trial_dir/"
mkdir "$trial_dir/cubin-sm120"
for input in "$ptx_dir"/*.ptx; do
    name=$(basename "$input" .ptx)
    "$CUDA_HOME/bin/ptxas" -arch=sm_120 -o "$trial_dir/cubin-sm120/$name.cubin" "$input"
done
python "$trial_dir/cuda_cubin_screen.py" --wheel "$WHEEL"
```

The optimizer prototype assembles one CUDA kernel for six parameter arrays and another for seven. The generated code works directly on the separate parameter, moment, and gradient buffers. The residual and gradient use the existing NeXDE implementation, and the optimizer inputs and outputs retain float32 precision. [Kernel generator](build_fused_adam.py)

```sh
trial_dir=$(mktemp -d)
cp benchmarks/experimental/cuda-target/cuda_fused_adam_screen.py "$trial_dir/"
python benchmarks/experimental/cuda-target/build_fused_adam.py \
    --nvcc "$CUDA_HOME/bin/nvcc" --output "$trial_dir/fused-adam"
python "$trial_dir/cuda_fused_adam_screen.py" --wheel "$WHEEL"
```
