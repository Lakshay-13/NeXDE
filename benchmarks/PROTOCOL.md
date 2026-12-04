# nexde benchmark protocol

The structured-grid Fourier operator suite freezes periodic Poisson and variable-permeability Darcy problems, fresh and warm timing, loss and held-out accuracy. [Fourier operator replay](development.md#installed-dev18-physics-informed-fourier-operators)

## Frozen 0.2.0 expanded suite

The [manifest](matched_suite.json) fixes ten workloads, three independent paired seeds, a 1,500-update Adam schedule, platform precision, and acceptance tolerances. The [SHA-256 manifest](matched_suite.sha256) covers the workload definitions and driver. Verify it before launching. Short development trials used separate seeds to check initial losses and gradients before the freeze.

| Workload | Interior points | Independent reference |
|---|---:|---|
| 1D Poisson, 2D Poisson, heat, and forced Burgers | 1,024 each | Manufactured analytic field |
| 2D Poisson and heat at scale | 4,096 each | Same analytic fields on a separate grid |
| Inverse diffusion | 1,024 plus 64 observations | Sine field and known diffusivity |
| Damped oscillator | 1,024 | Two analytical fields |
| Clamped beam | 1,024 | Fourth-order equation with an exact zero value and slope at both ends |
| Caputo equation | 256 plus 2,048 quadrature rows | Independent quadratic field |

Every method gets the same parameters, sample coordinates, loss definitions, precision, and rate schedule on a given platform. CPU uses binary64 with width 32 and the GPU uses binary32 with width 48. The published-library derivative controls use DeepXDE 1.15.1 and NeuroDiffEq 0.7.0 on the six legacy-template workloads. Compiled JAX directional autodiff and compiled JAX parameter autodiff with analytic coordinate jets cover every CPU case. Metal uses compiled MLX reverse autodiff and compiled MLX parameter autodiff with analytic coordinate jets. For the fourth-order beam, MLX reverse autodiff is eager because the compiled expression exceeded the Metal compiler's argument buffer limit during qualification. The compiled analytic-jet control remains eligible on that case. The CUDA roster uses the corresponding MLX routes and published PyTorch-backed controls.

Methods run in seeded order within each seed and case. Each method runs in a fresh process. The total clock covers dependency imports, workload preparation, model setup, initial gradient qualification, first compilation, training, and prediction and error checks every 100 updates. The raw records also include process wall time and the warm fit clock, which excludes the first 50-update batch, setup, and validation. Each process records peak host RSS. MLX and torch CUDA runs also record peak allocation reported by their runtime.

All final field and coefficient errors must pass the fixed absolute ceilings. A pair additionally requires the candidate's field error to be at most 1.10 times the fastest eligible comparator's field error plus 0.00001. Apply this rule to the aggregate, each field, and the relative coefficient error for the inverse problem. The cutoff is a one-sided 95% upper bound of 0.85 on the paired median total-time ratio, resampling whole seed blocks. Warm ratios are reported alongside.

```sh
shasum -a 256 -c benchmarks/matched_suite.sha256
python benchmarks/matched.py --device cpu --wheel dist/pinnfit-0.2.0-cp311-cp311-macosx_26_0_arm64.whl > cpu-expanded.jsonl
python benchmarks/matched.py --device metal --wheel dist/pinnfit-0.2.0-cp311-cp311-macosx_26_0_arm64.whl > metal-expanded.jsonl
python benchmarks/summarize_matched.py cpu-expanded.jsonl metal-expanded.jsonl
```

Install the wheel in a fresh environment with its XLA or Metal extra, and install DeepXDE 1.15.1 and NeuroDiffEq 0.7.0. The recorded versions are NumPy 2.4.6, JAX 0.10.2, MLX 0.32.5, and PyTorch 2.12.0. The runner verifies that the installed package matches the supplied wheel. Run the two platforms separately, with one scheduled trial at a time. The test suite verifies example and device behavior separately from timing.

The 0.2.1 CPU dispatch correction uses the same protocol, comparator versions, and frozen seeds. Supply the 0.2.1 wheel to the same runner and write new result files. Retain the 0.2.0 files for the release comparison.

Version 0.3.0 replays the same fixed matrix. It also reports a separate CPU-XLA warm check at 4,096 points. For each seed and large case, compare the compiled pinnfit arm with the eligible control having the lowest warm time. Apply the same initial-loss, gradient and final field accuracy checks before interpreting that ratio. The repeat-worker verification uses a separate program and seeds.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/verify_repeats.py --metal --ray --throughput
```

## Additional published-library controls

The [published-library runner](matched_published.py) compares the installed wheel with PINA 0.3.2.post2611, TorchPhysics 1.1.2, and NVIDIA PhysicsNeMo 2.3.0. It fixes 1,024-point 2D Poisson and 4,096-point heat, seeds 76517, 76519 and 76541, and both CPU and Metal. Each pair shares the environment required by that library. The candidate uses the same dtype, points, optimizer, and held-out references as its comparator. The worker uses the full fresh-process, warm, and memory clocks from the expanded matrix. These comparison rows supplement the larger frozen roster.

## DeepXDE derivative ablation

The [ablation manifest](deepxde_ablation.json) pairs 1,024-point 2D Poisson and 4,096-point heat across three fresh seeds on CPU and Metal. Both PyTorch arms use the same DeepXDE FNN, initialization, dtype, collocation and Adam loop. One calls the DeepXDE Jacobian and Hessian API. The other calls `torch.autograd.grad` directly and reuses the first-order vectors within each step. The third arm uses the installed pinnfit wheel. The held-out field and initial value and gradient gates are the same as in the ten-workload suite. A small difference between the PyTorch arms indicates low cost from the DeepXDE derivative wrapper in those workloads. [DeepXDE 1.15.1 source](https://github.com/lululxvi/deepxde/blob/v1.15.1/deepxde/gradients/gradients_reverse.py)

```sh
shasum -a 256 -c benchmarks/deepxde_ablation.sha256
python benchmarks/matched_deepxde_ablation.py --device cpu --wheel "$WHEEL" > deepxde-cpu.jsonl
python benchmarks/matched_deepxde_ablation.py --device metal --wheel "$WHEEL" > deepxde-metal.jsonl
python benchmarks/matched_deepxde_ablation.py --summarize deepxde-cpu.jsonl
python benchmarks/matched_deepxde_ablation.py --summarize deepxde-metal.jsonl
```

## Paired CPU wheel comparison

The earlier fixed-point replay runs the original 0.1.6 and the currently installed pinnfit wheel on 1,024 and 4,096 collocation points. It uses the original public `Trainer.fit` workload and historical CPU scaling seeds. Each arm runs in a fresh process with one CPU thread. The clock starts before collocation construction and ends after field validation. Parameter, optimizer moment, loss history, and prediction hashes check numerical agreement.

```sh
mkdir original release016
tar -xzf legacy/pinnrun-0.1.6-source.tar.gz -C original
python -m pip install --no-deps --target release016 original/dist/pinnrun-0.1.6-*.whl
python benchmarks/compare_cpu_wheels.py original release016 > cpu-wheel-pairs.jsonl
```

## Inverse fractional order on a disk

The frozen inverse-order run fixes 24 interior points, 192 radial offsets, eight angular directions, field observations, and three paired seeds. Each trial fits the field and fractional order with 800 Adam updates. The initial model, precision, sampling and full timing clocks match within pairs. The compiled JAX and MLX controls use autodiff through the same value stencil. The analytic disk field and known fractional order qualify the final held-out results independently. Apply the same initial gradient and loss checks and the same paired scoring rules as in the ten-workload suite. [Analytic reference](https://arxiv.org/abs/1103.3387)

```sh
shasum -a 256 -c benchmarks/matched_suite.sha256
shasum -a 256 -c benchmarks/fractional_suite.sha256
python benchmarks/matched_fractional.py --device cpu --wheel "$WHEEL" > fractional-cpu.jsonl
python benchmarks/matched_fractional.py --device metal --wheel "$WHEEL" > fractional-metal.jsonl
python benchmarks/matched_fractional.py --summarize fractional-cpu.jsonl
python benchmarks/matched_fractional.py --summarize fractional-metal.jsonl
```

## CPU release timing and fractional precision

The fixed-input wheel comparison uses two exact installed wheels in alternating fresh processes. It uses the frozen Poisson and heat workloads at 1,024 and 4,096 points, three additional seeds, and the existing 1,500-step Adam schedule. Run both `cpu` and `cpu-xla` routes. Each pair must pass the independent field targets, the relative field check, and the relative initial loss and gradient limits of `1e-10`. Record both total and warm ratios, setup time, and peak host memory.

```sh
shasum -a 256 -c benchmarks/cpu_release_pair.sha256
python benchmarks/cpu_release_pair.py --old-python "$OLD_PYTHON" --old-wheel "$OLD_WHEEL" \
    --new-python "$NEW_PYTHON" --new-wheel "$NEW_WHEEL" > cpu-release-pairs.jsonl
```

The float64 reference calculates the frozen Metal initial objectives in binary64 on CPU using the exact binary32 input arrays from the Metal arms. It verifies the binary64 analytic gradients against independent compiled autodiff, then measures the binary32 errors of each Metal arm. The existing Metal initial-loss, gradient, and final-accuracy gates still govern the scored run.

```sh
python benchmarks/fractional_precision.py --wheel "$WHEEL" > fractional-precision.jsonl
```

## Live NVIDIA CUDA

Use Linux with a supported NVIDIA GPU and a compatible driver. Install a CUDA-enabled PyTorch build for the actual host, the `cuda12` or `cuda13` extra that fits its runtime, and the two published comparison libraries. Select one idle GPU by index or UUID. The launcher verifies the installed wheel and both frozen manifests, then runs device checks, CUDA tests and paired timing. It writes results and error logs to a new directory.  · [MLX CUDA requirements](https://ml-explore.github.io/mlx/build/html/install.html#cuda) · [NVIDIA driver probe](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

```sh
WHEEL_DIR=$(mktemp -d)
python -m pip wheel --no-deps . --wheel-dir "$WHEEL_DIR"
WHEEL=$(find "$WHEEL_DIR" -name 'pinnfit-*.whl' -print)
python -m pip install "${WHEEL}[cuda12,test]" deepxde==1.15.1 neurodiffeq==0.7.0
python benchmarks/run_cuda_release.py --wheel "$WHEEL" --gpu 0 --output cuda-verification
```

The optional  builds PTX from the library's generated kernel bodies. Supply NVRTC 12.9, the corresponding CUDA headers, and an MLX 0.32.5 source directory. The default targets cover compute capabilities 7.5, 8.0, 9.0, 10.0 and 12.0. Run the live tests and timing suite separately to verify execution and performance. [NVRTC 12.9](https://docs.nvidia.com/cuda/archive/12.9.0/nvrtc/index.html) · [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus)

## Matched fixed-budget and time-to-target suite

The 0.7 suite fixes 13 workloads, three seed blocks, two hidden tanh layers, one CPU thread, and 1,500 Adam updates with a shared rate schedule. It adds 8,192-point Poisson and heat, a nonlinear condition bundle, a spherical PDE, an inverse coefficient field, and a coupled index-one DAE. It keeps separate rows for the 4,096-point crossovers, the beam, and the Caputo equation. Each arm receives the same collocation and condition rows, parameters, residuals, term normalization and precision for its device. [Case manifest](target_suite.json)

The candidate policy chooses NumPy/native CPU below 4,096 points and CPU-XLA at 4,096 or above. It also times default CPU on the large problems and CPU-XLA on the beam. The CPU comparisons include compiled JAX directional derivatives, compiled JAX with parameter autodiff through analytic jets, and installed PINNx 0.0.4. The PINNx arm uses its FNN, selected derivatives, Trainer, and braintools Adam in a compiled update loop on the matched points. Metal compares compiled MLX reverse autodiff and compiled MLX parameter autodiff through analytic jets. The beam uses an eager MLX reverse derivative arm alongside the compiled analytic-jet arm. CUDA adds installed PINNx on CUDA to the compiled MLX controls. [PINNx Trainer](https://pinnx.readthedocs.io/apis/generated/pinnx.Trainer.html)

In each fresh process, total time includes imports, problem assembly, initial objective and gradient, compilation, 1,500 synchronized updates, and held-out checks every 100 updates. The time-to-target clock ends at the first scheduled check that meets the shared aggregate, per-field and coefficient thresholds. The fixed-budget comparison also applies the paired final-accuracy limit of 1.10 times comparator error plus \(10^{-5}\). Warm time sums synchronized updates after the first 50-update batch. Peak host RSS and runtime peak device allocation use the same boundaries in each arm. The target record also captures memory at the first qualifying check. Each clock uses its fastest eligible control. The 15% gate requires the one-sided 95% upper ratio to be at most .85 with every planned pair qualified. Resampling uses entire seed blocks.

~~~sh
shasum -a 256 -c benchmarks/target_suite.sha256
python benchmarks/matched_targets.py --device cpu --wheel "$WHEEL" > cpu-targets.jsonl
python benchmarks/matched_targets.py --device metal --wheel "$WHEEL" > metal-targets.jsonl
python benchmarks/summarize_targets.py cpu-targets.jsonl --markdown
~~~

Install the wheel in Python 3.12 or later alongside PINNx 0.0.4, JAX 0.10.2, NumPy 2.4.6, and MLX 0.32.5 where applicable. Use one benchmark process at a time and a fresh process per arm. A named GPU route must initialize that device and return the declared dtype. PINNx uses the timed Apple CPU route. Apple’s JAX Metal plugin failed to execute a basic float32 operation with the pinned JAX stack. [Apple JAX plugin](https://developer.apple.com/metal/jax/)

## Centered fractional comparison

The inverse-order disk comparison uses three fresh seeds with the same analytic solution, model and 800-update schedule. Every timed arm uses the device dtype. The separate untimed oracle uses compiled JAX in binary64 to evaluate the direct stencil and full parameter gradient with the same input values and starting parameters. A GPU arm must agree with that oracle within \(2\times10^{-5}\) on the relative initial loss and \(3\times10^{-5}\) on the gradient. CPU uses \(10^{-10}\) and \(2\times10^{-9}\). Held-out field and order tolerances retain the previous absolute and paired limits. The comparison runs direct and centered reductions and selects the strongest qualified compiled control per timing metric. The earlier Metal comparison retains its own qualifying rules and results.

~~~sh
python benchmarks/matched_fractional_centered.py --device metal --wheel "$WHEEL" > metal-fractional.jsonl
python benchmarks/matched_fractional_centered.py --summarize metal-fractional.jsonl --markdown
~~~

From nexde 0.9.2, use the installed-wheel wrapper to evaluate the final objective for every arm. The wrapper retains the original frozen design and charges the evaluation to the final validation and fresh total clocks. Use one invocation at a time on a device. CPU uses binary64. Metal and CUDA use binary32 and the harness records the active backend in each result.  · [0.9.2 results](fractional.md)

~~~sh
shasum -a 256 -c benchmarks/fractional_centered_suite.sha256
python benchmarks/compare_fractional_nexde.py --device metal --wheel "$WHEEL" --record-final-loss > metal-fractional.jsonl
python benchmarks/compare_fractional_nexde.py --summarize metal-fractional.jsonl --markdown
~~~

## Live NVIDIA check for 0.7

On a Linux host with one authorized and available NVIDIA GPU, build a wheel with Python 3.12 or later. Install that wheel with its CUDA MLX and test extras, a CUDA-enabled PyTorch build, PINNx 0.0.4 and the CUDA distribution of JAX 0.10.2 for the chosen runtime. Verify both frozen source files before launching. The runner selects one GPU, disables TF32, runs the installed workflow and device tests, and writes both timing suites. The binary64 fractional oracle runs separately on CPU for qualification. The CUDA timings use the GPU throughout.

~~~sh
python benchmarks/run_cuda_070.py --wheel "$WHEEL" --gpu 0 --output cuda-070
~~~

## Historical 0.1.x studies

The original commands in this section use the prior distribution name. Run them from the extracted .

Measure PINNRun against the derivative implementations of DeepXDE 1.15.1, NeuroDiffEq 0.7.0, PINA, TorchPhysics, plain PyTorch, compiled JAX on CPU and compiled MLX autodiff on Apple Metal. NVIDIA CUDA runs the same harness on a machine with a CUDA-enabled PyTorch build. It also exposes the compiled PINNRun CUDA arm for comparison with the eager CUDA arm. Package models are used where suitable. A common loop minimizes each package's computed residual and the same boundary losses so plotting, validation cadence, or trainer callbacks cannot create a speed gain. These are comparisons of solving cost under a matched workload.

Poisson in one and two dimensions, transient heat and forced viscous Burgers use distinct analytical solutions. Use fixed full batches, equal affine parameters and two tanh hidden layers. CPU uses binary64 with 384 interior points and width 32. GPU comparisons use binary32 with 1,024 points and width 48. All use Adam with the same betas and epsilon and 1,500 updates. The common learning rate is .003, .00075 after 1,000 updates, and .0002 after 1,300 updates. Qualification seeds are 2417, 3263 and 4099. Dirichlet and initial conditions are equal-weighted mean-square terms with weight ten. All arms group boundary inference into one pass while preserving the individual losses. Every reference field is used at validation only.

The preceding Metal prototype is preserved. A dependency changed PyTorch's global default to double precision on Metal during that run. It also showed that a constant .003 rate can make binary32 final errors fluctuate across derivative routes with equal initial gradients. The repaired protocol pins and resets all compared dtypes, groups the common boundary workload, applies a common decreasing rate, and uses three unused seeds.

Every arm must match the initial loss and parameter-gradient norm comparison before a timing row. Use one CPU thread for each arm and seeded execution order inside each seed and PDE. Synchronize GPU work before taking stopwatch readings. Startup covers run-specific setup and the first compiled step. Library imports are reported in the preload record. Prediction and host error calculation at each 100-step checkpoint use separate clocks and do not enter training time. The raw record reports warm, cold, and CPU time as well as the first checkpoint that meets the explicit field error ceiling.

The initial 15% speed goal is an upper one-sided 95% paired bootstrap median cold ratio of .85 or lower at similar final accuracy on all paired rows. Use the fastest qualified timed comparison per row and preserve each comparison's results. A result requires every PDE of the device row to qualify. A three-seed screen can motivate a wider study and is a limited estimate of between-run variability.

Partial coordinate derivatives and their parameter transpose are exact analytic operations on this architecture. Similar residual-specific jet propagation has already been shown in preprint work. Distinct questions here are reusable interface, cross-device execution, and comparisons that keep model and optimizer fixed. [Cao, Lu and Zhang preprint, June 2026](https://arxiv.org/abs/2606.29702) · [PINNacle benchmark](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8c63299fb2820ef41cb05e2ff11836f5-Abstract-Datasets_and_Benchmarks_Track.html) · [DeepXDE](https://deepxde.readthedocs.io/en/stable/) · [NeuroDiffEq](https://neurodiffeq.readthedocs.io/en/stable/) · [PINA](https://pina-org.github.io/PINA/_quickstart.html) · [TorchPhysics](https://torchphysics.ai/install)

## Native Metal activation in 0.1.2

Use `fit_timing.py` with the installed 0.1.1 and 0.1.2 wheels in fresh processes. Test the four named equations at seeds 36209, 36217, 36229, 36241 and 36251 on Metal. Run the two versions back to back, alternating the first version across workloads and seeds. Use the same Python runtime, point clouds, initial parameters, losses, precision, and 1,500-step Adam schedule. Each version must meet the case's held-out relative L2 target on all pairs. The new error must also be at most 1.10 times the old error plus \(10^{-5}\). Recheck the same four problems on NumPy CPU at 36209 for identical weights, moments, predictions and loss history.

The primary timing ratio uses `total_seconds`, from workload assembly to the synchronized prediction and analytic comparison in `fit_timing.py`. Keep training-only, peak MLX allocation and whole process wall as diagnostics. A 15% speed result requires the one-sided 95% upper bootstrap bound on the median paid ratio to be at most .85. Resample the five seed blocks with replacement 20,000 times using NumPy `default_rng(36261)`. Each block contains one paired ratio per equation. Record resource snapshots and all accuracy results. This wheel comparison measures the effect of the new kernel. The installed-library comparison uses the common-loop harness above.

The external Metal check uses the same common loop at seeds 34511, 34513 and 34519 for the four equations. In addition to DeepXDE and NeuroDiffEq, compare compiled MLX nested autodiff and an analytic-coordinate derivative plan with compiled MLX parameter autodiff. Run the same roster twice and retain both. The first pass overlapped a short local correctness test, so use the second pass for the table and report the first as a repeat under different host load.

## Native CPU derivative kernels in 0.1.5

Compare the installed 0.1.4 and 0.1.5 wheels at seeds 63821, 63823, 63829, 63839 and 63853, using the NumPy CPU backend in both versions. Use the same setup-through-prediction clock, four equations, binary64 data and 1,500 updates as in the Metal wheel comparison. Each run must reach its field-error ceiling, and the hashes of weights, Adam moments, predictions and recorded losses must agree in each pair. Check that 0.1.5 selected its optional CPU extension. Use a one-sided 95% paired upper median ratio of .85 or lower for the speed gate, resampling whole seed blocks 20,000 times with `default_rng(63857)`. Use the four Metal cases at seed 63821 for exact trajectory compatibility. The new CPU wheel comparison and the earlier Metal wheel comparison use their own installed releases.

For the external CPU comparison, run the common loop at seeds 63907, 63913 and 63929 with PINNRun NumPy/C++, DeepXDE, NeuroDiffEq and JAX's compiled forward-mode derivative route. Use the same qualification, setup and training clock, and bootstrap procedure as in the general matched benchmark.

## Apple CPU vector tanh in 0.1.6

Install versions 0.1.5 and 0.1.6 into separate target directories. The 0.1.6 C++ extension links Accelerate on macOS and calls the vector tanh on eligible Apple silicon CPU arrays. Use `fit_pair.py OLD NEW --baseline-version 0.1.5 --candidate-version 0.1.6 --device cpu --seeds 64151 64157 64169 64171 64187`. Check accuracy on the four established equations after 1,500 steps. Both releases must meet the held-out ceiling. The candidate error must also be at most 1.10 times the baseline error plus \(10^{-5}\). Time setup through prediction and the field comparison in a fresh process per run. Report the median and one-sided 95% upper ratio from 20,000 resamples of whole seed blocks with `default_rng(64189)`. Repeat the four Metal cases at seed 64151 and compare hashes of the weights, Adam moments, predictions and history.

Use `run.py --device cpu --methods pinnrun deepxde neurodiffeq jax-forward --seeds 64217 64223 64231` with the 0.1.6 wheel to test the 15% external gate at 384 interior points. Use the established setup-plus-training clock, paired error criterion, and `summarize.py` confidence calculation. Also resample whole seed blocks 20,000 times with `default_rng(64237)`. The larger-batch check uses `run.py --device cpu --methods pinnrun jax-forward --points 1024 --seeds 64313 64319 64327`. It keeps the network widths and step count fixed and scales the boundary samples with the interior count.

## NVIDIA CUDA

Qualify the CUDA backends on a Linux host with a supported NVIDIA GPU. Install a CUDA-enabled PyTorch build, the relevant PINNRun CUDA extra and the two comparison libraries. Use one visible device for timing. The runner disables TF32 and records the GPU model, compute capability, memory, and the CUDA version in the PyTorch runtime. The first gradient check uses the NumPy execution of the derivative plan and counts toward each arm's setup because it can compile a native kernel. The analytical solutions remain the independent field reference. The total clock covers setup, synchronized training, prediction, and field-error calculation after package preload.

~~~sh
python -m pip install -e '.[cuda12,test]'
python -m pip install deepxde==1.15.1 neurodiffeq==0.7.0
CUDA_VISIBLE_DEVICES=0 MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 \
  python -m pytest -q tests/test_solver.py -k cuda
CUDA_VISIBLE_DEVICES=0 python benchmarks/run_native_cuda.py > cuda-native.jsonl
python benchmarks/run_native_cuda.py --summarize cuda-native.jsonl
~~~

Use `cuda13` with the corresponding NVIDIA runtime. Before interpreting timing, verify that the four live CUDA tests ran on the device. Use the four manufactured equations and seeds 45263, 45281, and 45289 with the 1,500-update schedule above. Every comparator must have all 12 accuracy-qualified pairs. The 15% gate uses the one-sided 95% upper ratio against the fastest comparison in each row, resampling whole seed blocks. The compiled PyTorch-backed PINNRun arm checks whether the native kernels and their runtime improve on the existing compiled implementation. [MLX CUDA requirements](https://ml-explore.github.io/mlx/build/html/install.html#cuda)

## Single-model XLA device sharing

Compare one device with a shared local XLA mesh on the 4,096-point heat equation, two-field damped oscillator, and Caputo equation. Use seeds 85627, 85639, and 85643 and alternate the pair order. Both arms use the installed wheel with the same initialized model, weighted terms, precision, and Adam schedule from the representative suite. Both must perform exactly 1,500 updates. Apply the same initial loss and gradient, final common loss, and analytic held-out field and coefficient checks. Keep fresh time, warm time after the first block, and the first independent target check as separate clocks. Record host peak RSS and each CUDA arm's sum of per-device peak allocations. [Runner](compare_xla_devices.py) · [Equal-update scoring](equal-updates.md)

Use three logical devices on a CPU host for the collective and numerical check. Its time ratios measure that host configuration. Start physical scaling measurements on a host with two authorized comparable NVIDIA devices, select both full GPU UUIDs in `CUDA_VISIBLE_DEVICES`, and run the same budget and cases in float32. The baseline in that run is the first selected GPU.

```sh
XLA_FLAGS=--xla_force_host_platform_device_count=3 JAX_PLATFORMS=cpu \
  python benchmarks/compare_xla_devices.py --device cpu --devices 0 1 2 --wheel /path/to/installed.whl
CUDA_VISIBLE_DEVICES="$FIRST_GPU_UUID,$SECOND_GPU_UUID" \
  python benchmarks/compare_xla_devices.py --device cuda --devices 0 1 --wheel /path/to/installed.whl
```
