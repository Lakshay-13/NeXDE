# CUDA Graph replay of full Adam blocks

The experiment uses the installed NeXDE dev33 wheel on an NVIDIA RTX PRO 5000 Blackwell. It captures the ordinary PyTorch Adam step inside a CUDA Graph. Each replay consumes 50 corrections from a device buffer and commits 50 updates to the model and moments. The eager and compiled versions share the training equations, full float32 arithmetic, initialization, and data. Graph creation and warmup are charged to the fresh clock. Warm time sums the last 29 synchronized blocks. NVIDIA driver, JAX and TorchInductor persistent caches were disabled, and each worker received an empty MLX PTX cache. [Driver](captured_adam.py) · [Frozen objective and stopping target](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

## Inverse-diffusion accuracy check

At seed 80329, the compiled graph produced the same final common loss, field error, and physical diffusivity as the installed compiled PyTorch route. Its diffusivity error was 13.47 ppm. That passes the paired tolerance against the 12.46 ppm compiled MLX reference from the dev33 replay. Eager graph capture reached 25.99 ppm on this seed and missed that paired check. [Diagnostic trials](diagnostic.jsonl) · [Original counted CUDA replay](../../representative-dev33-counted.md)

| Arm | Fresh s | Warm s | Final common loss | Diffusivity error |
|---|---:|---:|---:|---:|
| Compiled PyTorch graph | 7.075 | 0.1145 | 0.0026732313 | 13.47 ppm |
| Installed compiled PyTorch | 7.388 | 0.5783 | 0.0026732313 | 13.47 ppm |
| Eager PyTorch graph | 1.904 | 0.4937 | 0.0026852614 | 25.99 ppm |
| Compiled MLX AD | 55.512 | 1.0147 | 0.0026852377 | 12.46 ppm |
| PINNx | 12.511 | 0.1495 | 0.0027566983 | 112.06 ppm |
| Independent compiled JAX | 6.395 | 0.0984 | 0.0026630603 | 56.09 ppm |

## Six-workload development replay

The independent development panel scheduled 54 runs at seed 108379. Fifty-three returned results with 1,500 observed updates, and compiled MLX AD reached the 220 s deadline on the clamped beam. The compiled graph cut median warm time by 79.5% against installed compiled PyTorch. Their largest final loss difference was 0.00024%. The six pairs against each clock's selected fastest external control qualified. Compared with those controls, the compiled graph used 7.4% more fresh time and 13.1% more warm time. The eager graph used 71.3% less fresh time and took 4.23 times the warm time against the same control pool. [All attempted runs](development.jsonl)

The external pool includes PINNx, independent JAX with default autotuning and two launch configurations, and both MLX controls. On development inverse diffusion, the compiled graph missed the paired coefficient check against PINNx and installed NeXDE CUDA MLX. The beam timeout is also retained. The loss and warm times shown below use the selected fastest warm JAX reference. [Per-seed losses, field and coefficient errors, memory, and timeout](development.jsonl)

| Workload | Compiled graph warm s | JAX warm s | Final common loss, graph / JAX |
|---|---:|---:|---:|
| 1D Poisson | 0.1215 | 0.1028 | 0.001069359 / 0.001069201 |
| Heat, 4,096 points | 0.1811 | 0.1625 | 0.004429039 / 0.004387828 |
| Inverse diffusion | 0.1141 | 0.0995 | 0.003153081 / 0.003196845 |
| Index-one DAE | 0.0948 | 0.0928 | 2.697538e-5 / 2.697534e-5 |
| Clamped beam | 0.0956 | 0.0775 | 6.119068e-6 / 6.119139e-6 |
| Caputo equation | 0.0921 | 0.0833 | 1.894947e-5 / 1.894941e-5 |

## Warm kernel traces

Nsight Systems captured updates 151 through 200 on inverse diffusion and heat at 4,096 points. The graph replay submitted one graph to the runtime. It ran more GPU kernels and occupied a longer GPU span than compiled JAX on both workloads. The traces isolate this cost from startup and compiler latency. [Kernel counts and durations](trace-results.json) · [Trace runner](trace_graph.py) · [SQLite summary](summarize_traces.py)

| Workload | GPU kernels, graph / JAX | GPU span ms, graph / JAX |
|---|---:|---:|
| Inverse diffusion | 2,154 / 1,350 | 3.985 / 3.125 |
| Heat, 4,096 points | 2,404 / 1,850 | 6.686 / 5.066 |

## JAX autotuning and fresh time

A second seed, 108383, repeated the six workloads at 1,500 updates. All 30 trials finished, and both CUDA Graph arms passed every JAX pair's final-loss, held-out accuracy, and update-count checks. XLA with autotuning disabled was the quickest JAX arm fresh in all six workloads. Default autotuning was the quickest warm in all six. Against the fastest JAX arm per clock, compiled PyTorch graph took 86.8% more fresh time and 14.5% more warm time. Eager PyTorch graph used 48.1% less fresh time and took 4.30 times the warm time. The largest absolute final-loss difference between either graph and each clock's selected JAX reference was 2.84%. [All measured arms](untuned.jsonl)

Each cell gives compiled graph / eager graph / quickest JAX for that clock. The loss column uses the warm JAX arm. On inverse diffusion, the independent coefficient errors were 465.6 ppm for compiled graph, 494.4 ppm for eager graph, and 565.3 ppm for each JAX arm. The raw data also includes each compiler option, time to target, and memory.

| Workload | Fresh s | Warm s | Final common loss |
|---|---:|---:|---:|
| 1D Poisson | 7.013 / 1.858 / 3.570 | 0.1214 / 0.4647 / 0.1014 | 0.000836804 / 0.000838107 / 0.000837362 |
| Heat, 4,096 points | 7.092 / 1.991 / 4.568 | 0.1821 / 0.5929 / 0.1642 | 0.004646443 / 0.004479360 / 0.004585038 |
| Inverse diffusion | 6.666 / 1.944 / 3.615 | 0.1141 / 0.4910 / 0.0989 | 0.002170616 / 0.002136491 / 0.002186708 |
| Index-one DAE | 6.710 / 1.673 / 4.334 | 0.0947 / 0.3451 / 0.0952 | 1.463294e-5 / 1.463296e-5 / 1.463299e-5 |
| Clamped beam | 7.807 / 2.411 / 4.126 | 0.0951 / 0.7994 / 0.0814 | 5.018664e-6 / 5.018690e-6 / 5.018728e-6 |
| Caputo equation | 6.424 / 1.725 / 3.333 | 0.0922 / 0.3264 / 0.0812 | 5.459572e-6 / 5.459573e-6 / 5.459579e-6 |

## Fused first-layer coordinates and gradients

The forward change forms the first preactivation as a sum of coordinate products for inputs with one to four coordinates. The gradient change combines that layer's weight and bias contributions in a single reduction over the points. An independent float64 check compared values, third-order mixed derivatives, and all parameter gradients for both changes before the timing run. The initial CUDA screen recorded six TorchDynamo guard errors when it resolved the reduction through the installed module namespace. The corrected runner registers the reduction in that namespace. It passed both CUDA smoke tests before repeating the full panel. [First attempt](affine-first-attempt.jsonl) · [First attempt source patch](coordinate-affine-first-source.patch)

The corrected panel finished all 18 trials at 1,500 updates on seed 108391. All 33 pairs passed the final common-loss and independent field and coefficient checks. On the three workloads, combining both changes used 17.0% less warm time than the original compiled graph at the paired median. It used 11.0% less warm time than the fastest JAX control at the median, with a 1.4% miss on inverse diffusion. It took 76.9% more fresh time than JAX with autotuning disabled. The combined variant's final loss was within 1.74% of both JAX arms in every case. This remains an experimental fit loop. [All variant times, losses, errors, and memory](affine.jsonl)

| Workload | Warm s, basic graph / fused graph / JAX | Fresh s, fused graph / JAX | Final common loss, fused graph / warm JAX |
|---|---:|---:|---:|
| Inverse diffusion | 0.1134 / 0.1026 / 0.1012 | 8.565 / 3.651 | 0.001749305 / 0.001749778 |
| Heat, 4,096 points | 0.1839 / 0.1458 / 0.1637 | 7.568 / 4.768 | 0.004210954 / 0.004180627 |
| 2D Poisson, 8,192 points | 0.3000 / 0.2490 / 0.2930 | 8.427 / 4.765 | 0.01764825 / 0.01734742 |

## Reproduce

Use the pinned dev33 Linux wheel and recorded runtime versions. Select one idle NVIDIA GPU by its UUID. The raw timeout message uses shortened scratch paths. [Checksums](SHA256SUMS)

Before shortening paths, the development replay SHA-256 was `9647038de02b57574fa011a62664647031ddcc834ac86f1d204d5693bc9be0b4` and the first affine attempt SHA-256 was `f409d64ab04d2af6daab662d3f5b431beed7ae395edd8f9ea7f49fd7e134ae45`.

```sh
export CUDA_VISIBLE_DEVICES=GPU-UUID
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false CUDA_CACHE_DISABLE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export TORCHINDUCTOR_COMPILE_THREADS=2
probe=benchmarks/experimental/cuda-graph-adam
export PYTHONPATH="benchmarks:benchmarks/experimental/cuda-xla-state"
python "$probe/captured_adam.py" --wheel "$WHEEL" --panel diagnostic > diagnostic.jsonl
python "$probe/captured_adam.py" --wheel "$WHEEL" --panel development > development.jsonl
```

Generate the follow-up runners from the checked-in patches. Each patch takes the base `captured_adam.py` as input and writes its own runner. The JSONL metadata records the expected SHA-256 for each generated source file. The initial affine attempt is preserved with abbreviated temporary and runtime paths in the error traces.

```sh
patch -s -o "$probe/untuned_adam.py" "$probe/captured_adam.py" "$probe/untuned-source.patch"
patch -s -o "$probe/affine_adam.py" "$probe/captured_adam.py" "$probe/coordinate-affine-source.patch"
python "$probe/untuned_adam.py" --wheel "$WHEEL" --panel development > untuned.jsonl
python "$probe/affine_adam.py" --wheel "$WHEEL" --panel development > affine.jsonl
```

Trace the same two problems and both warmed methods. Export each profile to SQLite before running the summary.

```sh
export NEXDE_PROFILE_CUDART="$CUDA_HOME/lib64/libcudart.so.13"
unset TORCHINDUCTOR_FORCE_DISABLE_CACHES
case_name=inverse-diffusion
method=torch-compiled-graph
started=$(python -c 'from time import perf_counter; print(perf_counter())')
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o "$case_name-$method" \
  python "$probe/trace_graph.py" --worker --device cuda --case "$case_name" --seed 108379 \
  --method "$method" --dev-steps 200 --gradient "$case_name-$method.npy" --started "$started" \
  > "$case_name-$method.profile.log" 2>&1
nsys export --type sqlite --output="$case_name-$method.sqlite" "$case_name-$method.nsys-rep"
python "$probe/summarize_traces.py" .
```
