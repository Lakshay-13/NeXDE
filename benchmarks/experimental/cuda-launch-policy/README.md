# CUDA startup and launch policy

An Nsight Systems trace of a fresh NeXDE 0.9.4.dev17 spherical-shell fit on the RTX PRO 5000 Blackwell attributed 85.4 ms of model binding and 119.7 ms of initial-gradient evaluation to calls to `cudaGraphAddKernelNode`. The first 50 compiled updates made 21 calls to `cuModuleLoadDataEx`, totaling 122.9 ms. NVTX ranges delimit the phases. Profiler overhead and overlapping API calls make these attribution measurements unsuitable for scoring. The separate paired runs used ordinary Python processes. [Profile data](../../data/cuda-launch-development/initial-attribution.json) · [Nsight Systems documentation](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

## Development timings

Two development seeds covered all 13 workloads in 104 fresh compiler and launch trials. The stock and experimental routes used the same dev17 wheel, model, float32 precision, and sampling. Both inverse fits used 200 Adam updates followed by 20 readout updates. All other fits used 1,500 Adam updates. The eager and Adam-only variants kept the device-native derivative kernels. The direct-launch variant kept the full compiled update and disabled MLX CUDA graph capture. [Driver](screen_compile.py) · [Source for MLX's launch setting](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/cuda/device.cpp) · [Raw times, errors, losses, and memory](../../data/cuda-launch-development/compilation.jsonl)

| Candidate | Qualified final and target pairs | Fresh ratio | Warm ratio | Target ratio |
|---|---:|---:|---:|---:|
| Native derivative kernels, eager objective and Adam | 25/26 | 1.634 | 2.294 | 1.165 |
| Native derivative kernels, compiled Adam only | 26/26 | 1.281 | 1.642 | 1.039 |
| Compiled step with direct CUDA launches | 26/26 | 0.969 | 0.942 | 0.966 |
| Host preparation of fixed scalar terms, compiled fitting | 39/39 | 0.997 | 1.005 | 0.993 |

Each ratio is a median across separately started pairs. The eager arm missed the paired final coefficient check on inverse diffusion at seed 106361. The direct-launch arm reached the target 3.4% sooner, below its 3.5% development gate. The fixed-term experiment used a provisional dev18 wheel and three further development seeds in 78 fresh fits. It evaluated fixed pointwise expressions on the host and uploaded the values the live CUDA objective uses. It cleared all 39 accuracy checks and shortened median setup by 1.2%. Its 0.7% target-time reduction missed the same 3.5% gate. The frozen launch replay times the installed dev17 wheel and standard external controls. [Static preparation diff and numerical test](static-binding.patch) · [Raw static preparation runs](../../data/cuda-launch-development/binding.jsonl)

| Workload | Direct launch fresh | Direct launch warm | Direct launch target | Static preparation fresh | Static preparation warm | Static preparation target |
|---|---:|---:|---:|---:|---:|---:|
| Poisson ODE | 0.966 | 0.974 | 0.969 | 0.980 | 1.000 | 0.964 |
| Poisson PDE, 4,096 points | 0.962 | 0.947 | 0.963 | 0.990 | 0.986 | 0.961 |
| Poisson PDE, 8,192 points | 1.013 | 0.952 | 1.040 | 0.981 | 0.985 | 1.000 |
| Heat, 4,096 points | 1.017 | 0.915 | 1.056 | 0.984 | 0.992 | 0.963 |
| Heat, 8,192 points | 0.964 | 0.967 | 0.948 | 1.035 | 1.078 | 1.105 |
| Inverse diffusion | 0.956 | 0.814 | 0.956 | 0.977 | 0.982 | 0.964 |
| Damped oscillator | 0.988 | 0.986 | 1.006 | 1.040 | 1.024 | 1.075 |
| Clamped beam | 1.018 | 0.951 | 1.075 | 0.915 | 0.891 | 0.937 |
| Caputo | 0.944 | 1.011 | 0.900 | 1.022 | 0.973 | 1.070 |
| Condition bundle | 0.965 | 0.970 | 0.953 | 1.028 | 1.024 | 1.025 |
| Spherical shell | 0.890 | 0.912 | 0.885 | 0.992 | 1.005 | 1.016 |
| Inverse field | 0.957 | 0.907 | 0.957 | 1.020 | 1.172 | 1.020 |
| Index-1 DAE | 0.875 | 0.861 | 0.884 | 1.017 | 1.077 | 0.965 |

## Frozen launch replay

The completed NVIDIA replay covers 318 fresh processes. [Launch-policy scores and per-workload results](../../representative-dev17-cuda.md)

The replay retains the three frozen seeds, 13 workloads, and original Adam and staged inverse schedules. It checks the same independent field and coefficient targets every 100 updates and at fit completion. It times both launch settings for NeXDE's staged policy and for each of the two compiled MLX controls. The standard PINNx and NeXDE PyTorch CUDA routes are also measured. The scorer reports the original staged score and scores each NeXDE launch policy against the pool of both compiled MLX launch settings and PINNx. It selects the fastest eligible comparator independently for every workload, seed, and clock. The 15% gate requires all 39 pairs and a one-sided 95% upper ratio of at most 0.85. [Frozen protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite) · [Replay and scorer](replay_launch.py)

## Reproduce

Use an installed NeXDE 0.9.4.dev17 Linux wheel and MLX 0.32.5 for the primary replay. The static preparation candidate builds from commit `42a5643` plus the checked-in experiment diff. Supply absolute interpreter and wheel paths. Use a single physical CUDA GPU and the device's full UUID. The scripts turn off TF32 and CUDA, JAX, and, for the frozen replay, TorchInductor persistent compilation caches. [Source hashes](SHA256SUMS) · [Development data hashes](../../data/cuda-launch-development/SHA256SUMS)

```sh
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$PWD/benchmarks"
trial_dir="$PWD/benchmarks/experimental/cuda-launch-policy"
python "$trial_dir/screen_compile.py" --wheel "$WHEEL" > compilation.jsonl
python "$trial_dir/screen_binding.py" --reference "$OLD_PYTHON" "$WHEEL" \
  --candidate "$NEW_PYTHON" "$CANDIDATE_WHEEL" > binding.jsonl
python "$trial_dir/replay_launch.py" --wheel "$WHEEL" > launch-frozen.jsonl
python "$trial_dir/replay_launch.py" --summary launch-frozen.jsonl --markdown
```

For the trace, copy `trace_initial.py` and `trace_nvtx.cpp` to a scratch directory. Build the small NVTX wrapper against the installed CUDA headers, then run the driver with Nsight Systems. Keep the exported trace and scratch paths local. The summary script reads the API calls and phase durations from the SQLite export.

```sh
g++ -O2 -I "$CUDA_HOME/include" -fPIC -shared trace_nvtx.cpp -o trace_nvtx.so
CUDA_CACHE_DISABLE=1 MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output initial \
  python trace_initial.py --cases "$PYTHONPATH/target_suite.json" \
    --case spherical-shell --seed 106319 > initial.log
nsys export --type=sqlite --output initial.sqlite initial.nsys-rep
python "$trial_dir/summarize_trace.py" initial.sqlite initial.log > initial-attribution.json
```
