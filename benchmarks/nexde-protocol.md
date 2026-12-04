# NeXDE 0.8 comparison and device verification

## Frozen direct comparison

The direct library comparison fixes 2D Poisson with 1,024 interior points and 1D transient heat with 4,096 interior points on CPU in float64. Both arms use the same seeded collocation and condition rows, tanh network, initial weights, 1,500 Adam updates, learning-rate schedule, and weighted sum of per-term mean squared residuals. Each iteration takes one optimizer update over the full training batch. The interior weight is 1 and each condition weight is 10. Each Python comparator is paired with an installed nexde wheel in its own pinned Python environment. The adapters use the published libraries' networks or differentiation interfaces. nexde uses its installed `MLP` and `Trainer`. [Frozen plan](nexde_compare.json) · [Input checksums](nexde_compare.sha256) · [Raw runner](compare_nexde.py)

Total time starts before process launch and ends after final independent validation and objective inspection. Warm fit time sums the training blocks after the first synchronized block. The primary comparison requires both arms to finish the same planned optimizer updates and match the seed, precision, initial objective and gradient, and independent field and coefficient accuracy. Current runs record optimizer counters or completions reported by the executed control loops. A pair earns a fixed-budget score only if both counts equal the budget. Archived runs predating the count requirement retain their recorded budgets and validation checkpoints. NeXDE's final common loss must be at most the control loss plus the larger of 5% of that loss and the absolute floor of `1e-12` for float64 or `1e-8` for float32. Score each seed before combining times. The initial objective and all final losses use the same weighted mean-square normalization. [Scoring configuration](nexde_compare.json)

To measure time to target, the runner checks the independent held-out grid every 100 updates and includes all setup and work through the first passing check. A fit that reaches the target in fewer updates earns a target-time result. Host peak RSS is measured per process and device allocation is recorded when the runtime exposes a peak counter. Raw rows retain the final objective and outcomes from every run. The original benchmark inputs retain the source hashes of the measured runs. [Frozen input archive](data/nexde-080-frozen-inputs.tar.gz)

```sh
nexde_frozen=$(mktemp -d)
tar -xzf benchmarks/data/nexde-080-frozen-inputs.tar.gz -C "$nexde_frozen"
(cd "$nexde_frozen" && shasum -a 256 -c benchmarks/nexde_compare.sha256)
python "$nexde_frozen/benchmarks/compare_nexde.py" --device cpu --library deepxde --wheel "$WHEEL" > deepxde.jsonl
python "$nexde_frozen/benchmarks/summarize_nexde.py" --markdown deepxde.jsonl
```

Set `--library` to each declared key in the plan to reproduce the Python library rows. Use the recorded dependency versions to recreate each comparator's environment. Use a wheel built for that environment's Python version.

The NeuralPDE.jl row uses the same CPU problems, initialized Lux network, exact coordinate derivatives through Enzyme, and Adam schedule. The runner replaces the symbolic solver's collocation arrays with the frozen rows and verifies the starting objective and entire parameter gradient. It charges Julia startup, symbolic lowering and Enzyme compilation, as well as training and validation. Use the locked Julia environment to recreate its installed dependencies. [Julia lockfile](neuralpde-env/Manifest.toml) · [Julia adapter](neuralpde_matched.jl) · [NeuralPDE symbolic discretizer](https://docs.sciml.ai/NeuralPDE/stable/manual/pinns/)

```sh
julia --project=benchmarks/neuralpde-env -e 'using Pkg; Pkg.instantiate()'
shasum -a 256 -c benchmarks/neuralpde_compare.sha256
python benchmarks/compare_neuralpde.py --julia julia --project benchmarks/neuralpde-env \
  --wheel "$WHEEL" > neuralpde.jsonl
```

## Representative fixed-budget and time-to-target suite

Run without `--library` to score the 13 workloads in the published target suite with the 0.8 plan's seeds and Adam budget. The workload roster fixes the primary device route in advance. Four large CPU PDEs use CPU-XLA as the primary route and also report default CPU. The report chooses the fastest qualifying control for each case and clock, including independent JAX or MLX controls and PINNx on available routes. The one-sided 95% upper bound on median paired time ratio must be at most 0.85 for the 15% gate. [Workloads and routes](target_suite.json) · [Summary code](summarize_nexde.py)

The maintained checksum manifest pins the current scorer with clock-specific qualification and memory reporting. The archived 0.8 direct comparison includes its own runner, scorer, and checksum manifest. [Current checksums](nexde_compare.sha256) · [Historical archive](data/nexde-080-frozen-inputs.tar.gz)

```sh
shasum -a 256 -c benchmarks/nexde_compare.sha256
python benchmarks/compare_nexde.py --device cpu --wheel "$WHEEL" > nexde-cpu.jsonl
python benchmarks/compare_nexde.py --device metal --wheel "$WHEEL" > nexde-metal.jsonl
python benchmarks/summarize_nexde.py nexde-cpu.jsonl nexde-metal.jsonl
```

### Predeclared inverse refinement

The staged replay adds an independent arm for inverse diffusion and the coupled inverse field. It runs 200 Adam updates followed by 20 joint readout updates, using eager Metal and the ordinary native CPU and CUDA MLX routes. It retains the original primary route on the other 11 workloads. Collocation, initial parameters, precision, MSE normalization, validation points, seeds, and accuracy bounds come from the existing suite. The external controls and original primary arms keep their 1,500-step Adam schedule. Each matched block rotates and reverses its trial order with the extra arm included. [Joint readout development comparison](experimental/joint-readout/README.md)

The same raw replay supports two scores. The original score uses all 39 primary Adam pairs. The staged score uses the two predeclared readout cases and the same 11 other primary routes. Both select eligible controls per clock and retain the same accuracy thresholds and one-sided 95% upper ratio gate. Both charge the entire fresh process. Warm time excludes the first Adam block and includes any readout setup in a later block. The staged program records that setup separately. The common target is checked every 100 Adam updates and at the end of a fit, including the last readout update in the staged arm. [Replay and scorer](compare_representative_schedules.py)

```sh
python benchmarks/compare_representative_schedules.py --device cuda --wheel "$WHEEL" > cuda.jsonl
python benchmarks/compare_representative_schedules.py --summary cuda.jsonl --markdown
```

### Caputo readout replay

The 0.9.4.dev11 replay keeps the representative Caputo equation, the three benchmark seeds, the same networks and starting weights, and the independent reference `u(x)=x²`. The hard factor makes the training target representable by a constant readout. A predeclared arm fits that readout in eight damped updates. It uses eager Metal and the standard readout route on CPU and CUDA. NeXDE Adam and all external controls retain 1,500 updates and the frozen Adam schedule. The readout arm checks the common target after its eighth update. Its warm clock excludes its first update and setup, and its fresh clock pays for both. [Caputo driver](experimental/joint-readout/caputo_replay.py)

A GPU follow-up constructs the readout trainer directly and checks the target after two updates. It keeps the same seeds, cases, and external control schedules. The readout trainer's preparation is included in the fresh time. Both runs use their own matched controls. [Direct readout driver](experimental/joint-readout/caputo_direct.py) · [Both replay results](experimental/joint-readout/caputo.md)

```sh
python benchmarks/experimental/joint-readout/caputo_replay.py --device cuda --wheel "$WHEEL" > caputo-cuda.jsonl
python benchmarks/experimental/joint-readout/caputo_replay.py --summary caputo-cuda.jsonl --markdown
```

## Large CPU and quadrature replays

The CPU-XLA replay uses the four representative 4,096- and 8,192-point cases, the same three seeds and the same fresh, warm and time-to-target clocks. Only the external compiled arms enter the main score. The previous nexde wheel is recorded for the prediction optimization check. Use matching dependency versions for that internal comparison. [CPU replay driver](compare_xla_validation.py) · [Large CPU results](development.md#installed-dev9-large-cpu-and-metal-replays)

The adaptive quadrature replay uses 50 L-BFGS updates, three seeds, and a 0.8% independent affine-projection error target. It tests a narrow one-dimensional residual and a localized two-dimensional residual. The targets follow from the analytic Gaussian moments. The fresh time includes process and runtime startup, quadrature setup and refinement, fitting, and an independent validation. Fit time includes all refinement done within training. The common loss uses a separate 64-node-per-axis rule. Each reported training loss uses the quadrature weights of its fit.

The dev9 run compared adaptive with fixed Gauss–Legendre orders 7, 13, and 25. The dev10 follow-up added orders 49 and 97 to cover additional fixed rules while retaining the existing workloads, budgets and target. Each run retains all misses and memory counters. [Quadrature driver](compare_adaptive_quadrature.py) · [Quadrature reports](development.md#adaptive-quadrature-training)

## Live device and process verification

The repeat check uses the installed wheel to fit one analytic parameter family in a single process, serially across three seeds, and across two worker processes. It checks the requested backend on every run, binds the family parameter, and compares predictions and inverse coefficients with exact answers. `--executor ray` selects the local Ray executor when installed. Use `verify_workflows.py` to check the independent equations, reference fields, checkpoint and resume features on each supported precision and compilation route. [Repeat verifier](verify_nexde_processes.py) · [Installed workflow verifier](verify_workflows.py)

```sh
python benchmarks/verify_nexde_processes.py --wheel "$WHEEL" --device cpu
python benchmarks/verify_nexde_processes.py --wheel "$WHEEL" --device metal
python benchmarks/verify_workflows.py --group local
```

On an NVIDIA Linux workstation, build and install the wheel in a clean environment with compatible CUDA builds of PyTorch, MLX, and JAX. MLX uses CUDA toolkit headers for JIT compilation. Set `CUDA_HOME` to the toolkit root that matches the installed MLX CUDA major version when multiple toolkits are present. Choose one available physical GPU from `nvidia-smi -L` and set `CUDA_VISIBLE_DEVICES` to its full UUID. The dual-route runner verifies that UUID through the CUDA driver and records the model, driver and PCI address. CUDA and `nvidia-smi` can use different numeric device ordering. The runs select `cuda`, `cuda-mlx`, or `cuda-xla` explicitly. [nexde device settings](../README.md#choose-a-device) · [MLX CUDA setup](https://ml-explore.github.io/mlx/build/html/install.html#cuda) · [CUDA device enumeration](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#device-enumeration-and-properties)

```sh
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,compute_cap --format=csv,noheader
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
nexde device-info --device cuda
nexde device-info --device cuda-mlx
nexde device-info --device cuda-xla
python benchmarks/verify_nexde_processes.py --wheel "$WHEEL" --device cuda
python benchmarks/verify_nexde_processes.py --wheel "$WHEEL" --device cuda-mlx
python benchmarks/verify_nexde_processes.py --wheel "$WHEEL" --device cuda-xla
python benchmarks/verify_workflows.py --group cuda
python benchmarks/verify_workflows.py --group cuda-compiled
export CUDA_CACHE_DISABLE=1 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
python benchmarks/compare_nexde.py --wheel "$WHEEL" --device cuda > nexde-cuda.jsonl
```

The CUDA suite runs in fresh processes with the NVIDIA driver cache disabled. MLX's installed default disk cache can reuse previously compiled standard kernels. The cold CUDA check measures the 4,096-point heat workload over three additional seeds with a separate empty MLX JIT cache for each arm and the driver cache disabled. [MLX CUDA cache implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/cuda/jit_module.cpp#L104-L132) · [Cold-cache runner](cold_cuda_nexde.py)

```sh
python benchmarks/cold_cuda_nexde.py --wheel "$WHEEL" > nexde-cuda-cold.jsonl
```

The affine-residual CUDA screen uses the same 13 workloads and three separate development seeds. Each process starts with an empty `MLX_PTX_CACHE_DIR` and the NVIDIA driver cache disabled. Both arms pay for their generated kernels and share the same fit and validation budgets. The record includes the number of files created in each MLX cache, the first training block, and host and GPU memory. [Screen method and results](experimental/cuda-affine-mse/README.md)

### Frozen public eager CUDA replay

The dev22 replay fixes `compile=False` for the primary CUDA MLX arm. The two inverse workloads use 200 eager Adam updates and 20 eager readout updates. The other 11 workloads keep the frozen Adam schedule. The run uses the existing 13 workloads, original three seeds, full float32, and the published held-out field and coefficient checks. It also measures the dev22 graph and CUDA XLA routes and the prior dev21 wheel. [Public-route development evidence](experimental/cuda-affine-mse/eager-dev22.md) · [Frozen workload manifest](target_suite.json)

Each arm uses a fresh process with an empty MLX PTX cache and NVIDIA driver and JAX compilation caches disabled. The external controls include both MLX launch modes, compiled JAX JVP and jet derivatives, released PINNx, and released DeepXDE and NeuroDiffEq where the equation adapter is eligible. Select the fastest qualifying reference separately for each case, seed, and clock. Fresh and warm fixed-work scores require the same sequence of optimizers and update counts. The warm clock excludes the first synchronized block of each optimizer phase. Time to the common held-out target can compare Adam, staged Adam and readout, and L-BFGS. The 15% threshold uses the one-sided 95% upper ratio of 0.85 and requires the complete 39-pair roster. [Cached CUDA comparator replay](representative-dev17-cuda.md) · [Cold CUDA replay driver](experimental/cuda-affine-mse/replay_public_eager.py)

```sh
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export CUDA_HOME="/usr/local/cuda-13.0"
driver=benchmarks/experimental/cuda-affine-mse/replay_public_eager.py
"$DEV22_PYTHON" "$driver" --reference "$DEV21_PYTHON" "$DEV21_WHEEL" \
  --candidate "$DEV22_PYTHON" "$DEV22_WHEEL" --frozen --primary affine-eager > cuda-eager-frozen.jsonl
"$DEV22_PYTHON" "$driver" --summary cuda-eager-frozen.jsonl
```

Add `--inverse-adam` to run the two inverse cases separately with 1,500 Adam updates on each NeXDE route. The companion run retains the same three seeds, external controls, precision, and tolerances. It supplies equal-budget trials for the staged routes. Score it separately from the 39-pair time-to-target run.

```sh
"$DEV22_PYTHON" "$driver" --reference "$DEV21_PYTHON" "$DEV21_WHEEL" \
  --candidate "$DEV22_PYTHON" "$DEV22_WHEEL" --frozen --inverse-adam --primary affine-eager > cuda-inverse-adam.jsonl
"$DEV22_PYTHON" "$driver" --summary cuda-inverse-adam.jsonl
```

## CUDA XLA route comparison

The CUDA XLA comparison fixes one small Poisson ODE and one 4,096-point transient heat problem. It runs the five arms over three additional paired seeds with the same float32 objective and optimizer plan. nexde CUDA XLA and PINNx use JAX's highest float32 matrix-product precision. The two MLX autodiff references independently differentiate the same equations or the same forward derivative plan. Choose one otherwise idle GPU and keep the resource observations with the timing record. [Runner](compare_cuda_xla.py) · [Input hashes](nexde_cuda_xla.sha256)

```sh
shasum -a 256 -c benchmarks/nexde_cuda_xla.sha256
export CUDA_VISIBLE_DEVICES="$GPU_UUID" CUDA_CACHE_DISABLE=1 MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
python benchmarks/compare_cuda_xla.py --wheel "$WHEEL" > cuda-xla.jsonl
python benchmarks/summarize_nexde.py --markdown cuda-xla.jsonl
```

## Portable CUDA activation kernels

The 0.8.2 wheel includes PTX for common derivative patterns. Each packaged kernel uses the same forward and pullback source generator as the runtime CUDA and Metal paths. MLX still compiles other patterns at runtime, and the driver translates packaged PTX for its selected device. The representative CUDA replay uses the existing 13 workloads, routes, seeds, precision, accuracy rules, and fastest eligible comparator selection. [Source generator](../src/nexde/_gpu_jets.py) · [MLX precompiled launch](https://ml-explore.github.io/mlx/build/html/cpp/fast.html) · [NVIDIA PTX compatibility](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-c-programming-guide/index.html#ptx-compatibility)

To regenerate the package assets, use the CUDA 12.4 NVRTC library, such as the one in `nvidia-cuda-nvrtc-cu12==12.4.127`. The generator fixes target `compute_75` and checks the emitted PTX version. The wheel installs the generated programs with its Python source. [Build tool](build_cuda_activations.py) · [Source and kernel checksums](cuda_activations.sha256)

```sh
python benchmarks/build_cuda_activations.py "$NVRTC_LIBRARY" src/nexde/data/cuda_jets
shasum -a 256 -c benchmarks/cuda_activations.sha256
python -m pytest -q -k 'cuda_shipped_kernels or high_derivative_kernel'
```
