# Ordered tanh derivatives in eager fits

NeXDE 0.9.4.dev24 accelerates dense tanh Adam fits on Metal with `compile=False`. A Metal shader computes eligible second- through fourth-order derivative planes and their reverse pass together. It uses MLX’s tanh value and preserves the separate float32 rounding of the eager array operations. This reduces intermediate arrays and device launches. [Python and CLI settings](../../../docs/python.md#choose-metal-compilation) · [Kernel implementation](../../../src/nexde/_gpu_jets.py)

## Installed Metal results

The replay used 105 fresh processes on an Apple M3 Max. It ran seven cases over three separate seeds in float32. Each pair shared the model, objective, collocation and validation rows, and 1,500 Adam updates. Fresh time includes startup, derivative binding, first use, training, and independent validation. Warm time excludes the first synchronized block. Time to target includes all work through the first passing independent field and, for inverse diffusion, coefficient check. [Paired runner](installed_metal.py) · [Raw trials and wheel hashes](metal-frozen.jsonl)

The final wheel’s package contents match the measured wheel byte for byte. The installed suite passed 435 tests with 100 skipped. The Metal CLI’s seed-27 Poisson fit reached a held-out relative L2 error of `2.37e-4`. The clean source distribution passed a CPU inverse fit, and MLX 0.27.1 passed the four targeted eager Metal checks. [Install verification and artifact hashes](verification.json)

All 21 eager pairs had identical model parameters, both Adam moments, final losses, and validation histories. Peak device allocation fell 54.1% at the median of paired ratios. The 95% upper bound resamples seed blocks with the suite’s existing scorer. The warm result clears the 15% gate. The fresh and target results miss it. [Paired clock scorer](../../summarize_targets.py)

| Clock | Median dev24 / dev23 | Lower time at the median | 95% upper time ratio | 15% gate |
|---|---:|---:|---:|---|
| Fresh fixed budget | 0.825 | 17.5% | 0.851 | Missed |
| Warm fit | 0.799 | 20.1% | 0.818 | Passed |
| Time to target | 0.850 | 15.0% | 0.942 | Missed |

The case table uses ratios paired by seed. Its loss and holdout columns are dev24 medians. Both eager wheels give the same losses and holdout errors. The damped oscillator and index-one DAE use first-order-only derivative plans. The slowest Poisson seed took 19.6% longer to reach the target, and three first-order pairs were also slower on that clock.

| Workload | Fresh ratio | Warm ratio | Target ratio | Final common loss | Held-out relative L2 | Peak GPU MiB, dev23 / dev24 |
|---|---:|---:|---:|---:|---:|---:|
| 1D Poisson | 0.814 | 0.778 | 0.837 | 0.0008661 | 0.0001364 | 14.6 / 6.7 |
| 2D Poisson, 4,096 points | 0.825 | 0.800 | 0.895 | 0.012650 | 0.010101 | 93.7 / 39.7 |
| Heat, 8,192 points | 0.825 | 0.818 | 0.769 | 0.004398 | 0.010657 | 141.4 / 64.9 |
| Clamped beam | 0.451 | 0.420 | 0.610 | 0.00001560 | 0.0004620 | 45.5 / 9.8 |
| Damped oscillator | 1.001 | 1.001 | 1.005 | 0.0001168 | 0.001805 | 7.9 / 7.9 |
| Inverse diffusion | 0.768 | 0.756 | 0.805 | 0.001946 | 0.001186 | 14.4 / 6.5 |
| Index-one DAE | 0.998 | 0.998 | 0.997 | 0.00004736 | 0.004805 | 8.0 / 8.0 |

The default compiled Metal route had lower median fresh and warm times than the eager route on every workload in this replay. Each cell below gives fresh, warm, and target seconds followed by the final common loss. The beam uses eager MLX autodiff because the corresponding compiled control exhausted Metal argument buffers in the earlier screen. The raw rows retain every held-out error, peak allocation, and paired accuracy outcome. [Compiled and eager control records](metal-frozen.jsonl) · [Earlier beam compilation failure](../apple-warm-fit/README.md#apple-metal)

| Workload | NeXDE eager | NeXDE compiled | MLX autodiff | Compiled MLX jet autodiff |
|---|---|---|---|---|
| 1D Poisson | 1.480 / 1.285 / 0.409 · 8.66e-4 | 0.612 / 0.438 / 0.240 · 8.38e-4 | 0.955 / 0.769 / 0.312 · 8.47e-4 | 1.119 / 0.931 / 0.340 · 8.32e-4 |
| 2D Poisson, 4,096 points | 3.232 / 2.974 / 1.008 · 1.265e-2 | 0.993 / 0.810 / 0.369 · 1.246e-2 | 1.707 / 1.496 / 0.666 · 1.242e-2 | 2.988 / 2.740 / 0.904 · 1.250e-2 |
| Heat, 8,192 points | 3.136 / 2.885 / 0.842 · 4.40e-3 | 1.455 / 1.254 / 0.413 · 4.37e-3 | 2.103 / 1.882 / 0.554 · 4.40e-3 | 4.240 / 3.950 / 0.961 · 4.39e-3 |
| Clamped beam | 1.907 / 1.696 / 0.249 · 1.56e-5 | 0.536 / 0.371 / 0.167 · 1.56e-5 | 10.242 / 9.767 / 0.800 · 1.56e-5 (eager) | 1.392 / 1.181 / 0.251 · 1.56e-5 |
| Damped oscillator | 2.059 / 1.859 / 0.515 · 1.17e-4 | 0.582 / 0.423 / 0.225 · 1.17e-4 | 1.048 / 0.864 / 0.334 · 1.17e-4 | 0.793 / 0.624 / 0.276 · 1.17e-4 |
| Inverse diffusion | 2.063 / 1.859 / 0.513 · 1.95e-3 | 0.609 / 0.450 / 0.234 · 1.97e-3 | 0.870 / 0.697 / 0.310 · 1.95e-3 | 0.918 / 0.742 / 0.309 · 1.93e-3 |
| Index-one DAE | 2.036 / 1.831 / 0.636 · 4.74e-5 | 0.559 / 0.399 / 0.249 · 4.74e-5 | 0.827 / 0.657 / 0.328 · 4.74e-5 | 0.820 / 0.652 / 0.321 · 4.74e-5 |

## Numerical checks and CUDA preflight

The Metal prototype matched all 1,344,923 float32 values in each direction across 16 stencil trials, including mixed fourth derivatives. Allowing contraction with the same MLX tanh input changed 752,700 forward values and 980,085 reverse values. All seven development fits reproduced the eager model and both Adam moments exactly with contraction disabled. A draft timing wrapper failed during result serialization. Its replacement reran the full development roster. [Stencil comparisons](metal-stencils.jsonl) · [Corrected development runs](metal-pilot.jsonl)

An additional development run shared one Metal function between the forward and reverse passes. All 16 stencil checks and five paired fits matched dev24 bit for bit. The shared function increased median fresh time by 4.3% and time to target by 22.7%. Warm time stayed within 0.1% at the median. The shared function stays experimental. [Stencil checks](joined-precision.jsonl) · [Five matched runs](joined-fit-pilot.jsonl) · [Replay driver](joined_fit_probe.py)

NVRTC 12.4 built ten portable CUDA modules for `compute_75` with separate multiply and add rounding. The static audit found both expected entry points in each module and zero fused float32 multiply-add instructions. Rebuilding the 26 existing default kernels produced identical package bytes. All 16 stencil tests matched float32 reference values bit for bit on the RTX PRO 5000 Blackwell. Two public eager Poisson fits on installed dev22 also reproduced the parameters, Adam moments, losses, and held-out errors exactly. [Device checks](cuda-correctness.jsonl) · [Compiler record](portable-cuda.json) · [Derivative layouts](cuda-layouts.json) · [NVRTC floating-point options](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-compiler-driver-nvcc/index.html)

The dev29 CUDA prototype completed 24 fits on an RTX PRO 5000 Blackwell. The four workloads cover an 8,192-point Poisson problem, heat with 4,096 points, a fourth-order clamped beam, and inverse diffusion. Across two seeds per workload, all eight pairs against the eager array path reproduced parameters, Adam moments, and final loss exactly after 1,500 observed updates. The prototype used 21.9% less fresh time and 41.3% less warm time at the median. Compiled JAX jet AD led warm fitting on all eight pairs and the prototype used 58.4% less median fresh time. [Prototype timings and losses](cuda-pilot.jsonl) · [Recorded driver patch](cuda-pilot-driver.patch)

The installed dev30 wheel repeated the test on the three representative suite seeds. All 12 eager array pairs matched bit for bit. The packaged stencils used 38.7% less median warm time at 1,500 Adam updates. Against compiled JAX, NeXDE used 58.0% less fresh time and took 11.35 times the warm fit time. [Installed measurements, losses, and held-out errors](cuda-installed.md)

## Reproduce

Use the dev23 and dev24 wheel and interpreter pairs from the Metal record. Its frozen configuration is archived alongside the live CUDA configuration. The CUDA correctness driver takes the compiled prototype directory and its checksum manifest. Select one available physical GPU with `CUDA_VISIBLE_DEVICES` before starting it. The recorded CUDA compiler came from the NVIDIA NVRTC 12.4.127 wheel. [Frozen Metal plan](metal-frozen-plan.json) · [Checksums](SHA256SUMS) · [NVIDIA NVRTC release files](https://pypi.org/project/nvidia-cuda-nvrtc-cu12/12.4.127/#files)

```sh
trial=benchmarks/experimental/eager-derivatives
export PYTHONPATH="$PWD/benchmarks"
shasum -a 256 -c "$trial/SHA256SUMS"
"$DEV24_PYTHON" "$trial/installed_metal.py" --reference "$DEV23_PYTHON" "$DEV23_WHEEL" \
  --candidate "$DEV24_PYTHON" "$DEV24_WHEEL" > eager-metal.jsonl
"$DEV23_PYTHON" "$trial/check_precision.py" > metal-stencils.jsonl
"$DEV23_PYTHON" "$trial/fit_probe.py" --device metal --wheel "$DEV23_WHEEL" > metal-pilot.jsonl
NEXDE_BENCHMARKS="$PWD/benchmarks" "$DEV24_PYTHON" "$trial/joined_fit_probe.py" \
  --device metal --wheel "$DEV24_WHEEL" > joined-fit-pilot.jsonl
```

```sh
"$DEV23_PYTHON" "$trial/emit_cuda.py" benchmarks/target_suite.json cuda-generated
LD_LIBRARY_PATH="$(dirname "$NVRTC_LIBRARY")" python "$trial/compile_cuda.py" \
  "$NVRTC_LIBRARY" cuda-generated > cuda-compile.json
export CUDA_VISIBLE_DEVICES="$GPU_UUID" MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 CUDA_CACHE_DISABLE=1
export MLX_PTX_CACHE_DIR="$(mktemp -d)"
"$CUDA_PYTHON" "$trial/cuda_check.py" cuda-generated cuda-compile.json > cuda-check.jsonl
```
