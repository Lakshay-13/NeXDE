# NeXDE 0.15 native execution study

[0.15.1 release measurements](patch/RESULTS.md) · [0.15.1 decision](patch/release.json) · [What changed](PATCH.md) · [0.15.1 Apple checkpoints](patch/apple-checkpoints.jsonl) · [0.15.1 Linux checkpoints](patch/linux-checkpoints.jsonl)

The [first distribution build](https://github.com/Lakshay-13/NeXDE/actions/runs/51950255254) exposed a reduction order mismatch on NumPy 2.2.6. No 0.15.0 files were published to PyPI. For 0.15.1 we repeated all 96 CPU runs between versions, reusing the original seven external controls and compiled references. The following sections preserve the original 0.15.0 study. The [original source digests](sources-0150.sha256) apply at the v0.15.0 tag. The [current digests](sources.sha256) apply at v0.15.1.

[All timings and endpoints](RESULTS.md) · [Each paired decision](pairs.csv) · [Both CPU decisions](release.json) · [Same-wheel experiment](ABLATION_RESULTS.md) · [Recorded trials](trials.jsonl.gz)

## What changed in the solver

The solver lowers eligible pointwise residuals to a short instruction sequence. A CPU call propagates the required partials, computes residual contributions and accumulates adjoints without building individual Python arrays for each intermediate. The Adam block can keep moments and reusable buffers across updates. A native L-BFGS solve also uses a C++ two-loop recursion. The shared SciPy study isolates the objective path from that recursion. [Supported operations and selection](../../docs/python.md#inspect-native-execution)

The [same-wheel check](ABLATION_RESULTS.md) held the installed version fixed and toggled only automatic CPU execution versus explicit NumPy. All 24 pairs on three additional seeds qualified. The geometric mean fresh-time reduction was 13.7% on Apple and 57.0% on Intel. Apple heat seed 92917 was 22.0% slower with C++. The other 23 pairs ran faster. Timings include changes in memory traffic, dispatch, batching and kernel choice together.

[Installed devices, repeated fits and saved state](verification/README.md) · [Compiled CUDA with empty caches](CUDA_CHECKS.md) · [Native tensor programs versus eager and compiled PyTorch](TENSORS.md)

## What the clocks measure

The primary question is whether changing the default CPU implementation from 0.14.2 reduces the cost of fitting the same PDE to comparable accuracy. The [protocol](PROTOCOL.md) sets the tests and thresholds. Each CPU contributes **12 pairs**, three seeds each for Poisson and heat at 1,500 Adam updates, Poisson at 600 shared L-BFGS iterations and heat at 150. Each optimizer contributes six equally weighted ratios. The [decision](release.json) reports geometric means of candidate / baseline. The [per-method tables](RESULTS.md) show the reciprocal speedup only for complete qualifying triplets.

Every process starts Python or Julia anew. Fresh includes launch, libraries, data, network, runtime compilation, optimizer steps, scheduled checks and the final objective. The Julia Adam adapter includes process exit in its fresh time and assigns the extra wall time to setup, including in its target clock. Exit adds worker teardown. Warm sums synchronized training after the first 50 Adam updates or first L-BFGS block, excluding validation. Peak RAM is high-water process RSS. Device allocator peaks exclude some driver and compiler allocations. We do not equate allocator bytes to physical VRAM or add unified memory to RSS. JAX persistent compilation caching is disabled. OS file caches, vendor driver caches and the standard TorchInductor cache can persist. Fresh times therefore describe observed launches on these systems. They cannot predict the first use of a completely new machine.

The two external CPU workloads use an Apple M3 Max. Controls include DeepXDE 1.15.1, NeuroDiffEq 0.7.0, PINA 0.3.2.post2611, TorchPhysics 1.1.2, PhysicsNeMo 2.3.0, PINNx 0.0.4 and NeuralPDE.jl 7.5.0. The Linux CPU is an Intel Xeon w7-2475X. Each CPU uses one numerical thread. Both CPUs include compiled JAX JVP, reverse AD through a jet and NeXDE CPU-XLA controls. CPU-XLA uses the first candidate wheel. Its XLA path is unchanged in the second candidate. CPU comparisons and the CUDA-XLA L-BFGS comparison use float64. The GPU Adam comparisons use float32. The [CUDA L-BFGS worker](../compare_cuda_lbfgs.py) verifies physical device placement and float64 precision.

The science fixtures match the networks, initial parameters, training sites, independent validation grids, loss normalization and seeds. See the [equation catalog](../matched_suite.json), [Adam schedule](../nexde_compare.json), [150-update plan](../data/cpu-lbfgs-workshop/plan.json) and [600-update plan](../data/cpu-lbfgs-workshop/poisson-600-plan.json). The audit verifies initial objective values and full gradients between methods. Every row includes the observed update count. External comparisons are through library adapters, with the derivative and model operations each adapter uses. A result applies to that implementation and fixture. Runtime differences, single-thread settings, Julia startup and framework choices all affect the comparison.

## Limits and additional checks

On the Apple CPU, NeXDE used less fresh and warm time and peak host RAM in all 42 qualified external Adam pairs. Of 36 shared SciPy L-BFGS pairs, 30 matched the final quality margins. In the six remaining pairs, three missed only the loss margin, one missed only the field margin and two missed both. All 36 reached the absolute targets. With the higher Optim.jl evaluation allowance, all three Poisson runs reached 600 steps. Only one Armijo comparison met the relative margins.

On CUDA, all 36 external Adam pairs qualified. NeXDE used less fresh time in all 36 and less warm time in 30. For CUDA-XLA and shared SciPy, 19 of 36 qualified, with less warm time in all 19 and less fresh time in 11. The two-version CUDA-XLA comparison qualified in three of six primary shared SciPy pairs. On Poisson seed 80329 the released wheel moved from 0.000870 in attempt two to 0.000821 in the final run. The candidate ended at 0.000870, outside the 5% gate. The difference between the two baseline launches was already visible in the starting gradients at the scale of 8.9e−16. The measurements cannot establish the cause. See [compiler diagnostics](CUDA_CHECKS.md).

In a separate check with XLA GPU autotuning disabled and deterministic operations requested, all six same-seed pairs had identical recorded starting gradients, final losses and field errors. The geometric mean fresh time rose 0.7% and warm time rose 0.8%. The two settings changed together. This check neither isolates one cause nor demonstrates determinism outside these runs. With fresh PyTorch, Triton and driver cache directories per process, all six compiled PyTorch Adam pairs also matched exactly on these measures. Fresh time fell 0.4% and warm time rose 0.1%.

The two-version Metal Adam comparison matched 21 of 21 pairs, including a 22.2% geometric mean fresh-time increase on heat. The first candidate heat block on seed 80311 took 0.680 s versus 0.031 s for the baseline. On Poisson the first baseline block instead took 0.515 s versus 0.024 s for the candidate. Warm differences on both were about 1%. A fresh process can see a kernel cache populated by a previous process. All 30 pairs against five external MPS controls qualified, with less fresh time, warm time and host RSS for NeXDE.

The CUDA MLX nonlinear residual kernel reduced warm time by 9.7% on Burgers and 6.5% on inverse diffusion against the preceding package. The beam used 1.1% more fresh time. Warm oscillator time rose 0.8%. The native CPU route still trails CPU-XLA on 4,096-site heat. On Apple CPU, the nonlocal Caputo example used 0.2% more fresh time and 0.3% more warm time. It uses the array executor. These comparisons do not establish a 15% GPU improvement.

[Separate tensor and custom-network timings](TENSORS.md) cover PyTorch eager execution and TorchInductor. The earlier 257-point PINN evaluation grid in the tensor protocol intersects the 128-site training cloud. We use the separate 258-point replay for the custom-network comparison.

## Reading exceptions

- In the original Poisson 150-step L-BFGS comparison, the common loss cap is 0.03. A short run that misses it remains visible and cannot count as a speed win. The 600-step experiment has its own plan.
- Optim.jl's original 600-call allowance ended the long Poisson trials at 554, 549 and 551 accepted steps. See the [separate 2,400-call check](OPTIM600.md). The native NeXDE Armijo, DeepXDE strong-Wolfe and Julia Hager–Zhang comparisons include different line searches. SciPy controls use the same L-BFGS-B driver without bounds.
- Apple Metal runs MLX and five PyTorch MPS controls on Adam, with CPU fallback disabled. PINNx and Julia have no matched Metal row here. A single RTX PRO 5000 Blackwell runs six Python controls, CUDA MLX and compiled PyTorch for Adam, and CUDA-XLA for NeXDE L-BFGS. The [earlier NeuralPDE GPU probe](../data/lbfgs-cuda-recheck/neuralpde-cuda-probe.json) did not produce a working matched adapter. No missing GPU comparison counts as a win. Linux CPU and Apple CPU have different comparator rosters.
- A time-to-target hit measures the first scheduled check, including setup. It is independent of completing the full budget. [All ratios](pairs.csv) retain losses to controls and identify missed numerical and step gates. The three seeds are paired observations. Timing differences of a few percent can reflect noise.
- The version gate covers CPU only. It excludes all GPU trials, the [additional initializations](ABLATION.md), the eight CPU diagnostics, the short Poisson budget and the native line-search comparisons.

## Audit without fitting

Use a clean checkout at the release tag with NumPy installed. The archive contains 696 trials plus scope metadata, including the applied version and wheel digests. Supplementary runs are separate. Run from the repository root.

```sh
python benchmarks/native-015/checks.py
python benchmarks/native-015/audit.py
python benchmarks/native-015/summary.py
python benchmarks/native-015/cache_report.py
python benchmarks/native-015/tensor_report.py
python benchmarks/native-015/patch_report.py
```

The first command checks source and evidence hashes, checkpoint coverage, repeats and 39 workflows on 18 configurations. Use `--records-only` to verify just the archived evidence after a source change. The second verifies all required arms and seeds, objective and gradient agreement, update counts, loss and field gates, validation clocks and the version decision. The remaining commands score the same-wheel ablation, earlier attempts, compiler controls and custom tensor runs. Scoring regenerates Markdown, CSV and JSON files. The final command checks the 0.15.1 repeat including its own checkpoint continuations. Use the recorded NumPy version for close numeric reproduction. Each archive line contains scope metadata or one raw worker result, including the initial gradient, training-block times and validation history. The SHA-256 files distinguish the measured local wheels from separately rebuilt distribution wheels.

### Prior attempts

[Attempt one](prior/attempt-1.jsonl.gz) includes the original Apple CPU pairs and the first control launches. Its fresh CPU ratio was 1.169. Unequal Python bytecode preparation affected the result. After the [shared-interpreter correction](REPLAY.md), [attempt two](prior/attempt-2.jsonl.gz) reached 0.813 on Apple but qualified only 11 of 12 pairs on Linux. The 150-iteration heat trial on seed 80317 missed the relative field margin. A development test isolated different floating-point accumulation and activation choices. The [second build](FOLLOWUP.md) restores ordered column-vector products and uses NumPy's vector tanh during Linux L-BFGS. It also packages the short CUDA residual interpreter as PTX. We repeated the full version comparisons. Completed controls with unchanged code were retained, including seven external first-seed trials from the original launches. The final table uses one observation per arm and seed. These repeats test a fix on known fixtures.

## Reproduce training

Build the wheel for each platform with `python -m build --wheel`. Download 0.14.2 from PyPI. On macOS use the [four isolated environments](../data/cpu-lbfgs-workshop/environments) with the NeXDE pin changed from 0.9.4 to 0.14.2. The main interpreter is CPython 3.13.8. PINA, TorchPhysics and PhysicsNeMo use 3.11.15. For Linux refer to the [observed package versions](linux-versions) and the recorded wheel metadata. These inventories report import precedence on the tested system. Use the corresponding vendor builds of PyTorch and CUDA-enabled MLX on Linux.

For each interpreter used by both NeXDE arms, install the baseline and candidate into two empty targets with `python -m pip install --no-deps --target DIR WHEEL`. Run `python -m compileall -q DIR` on each. In a local JSON configuration, replace the sample paths below with absolute paths. The `nexde` and `candidate` entries must refer to the new installation. Add `pina`, `torchphysics` and `physicsnemo` entries pointing to their matching interpreters with the baseline package. Keep one accelerator visible on Linux.

```json
{
  "base": {"version":"0.14.2", "python":"/env/bin/python", "path":"/old", "wheel":"/wheels/old.whl"},
  "candidate": {"version":"0.15.0", "python":"/env/bin/python", "path":"/new", "wheel":"/wheels/new.whl"},
  "nexde": {"version":"0.15.0", "python":"/env/bin/python", "path":"/new", "wheel":"/wheels/new.whl"}
}
```

The Apple controls require Julia 1.13.4. Instantiate both pinned projects before timing. Set `JULIA` to the executable, `JULIA_PROJECT` to [the Adam environment](../neuralpde-env) and `LBFGS_PROJECT` to [the L-BFGS environment](../data/cpu-lbfgs-workshop/julia-env). Use a new output directory on each machine. Run one timed job at a time.

```sh
study=benchmarks/native-015
mkdir -p runs/apple runs/linux replay
for scope in core diagnostic metal controls metal-controls
do
    python "$study/panel.py" "$scope" apple.json "runs/apple/$scope"
done
python "$study/optim600.py" replay/optim600

for scope in core diagnostic linux-xla cuda cuda-default cuda-lbfgs cuda-controls
do
    python "$study/panel.py" "$scope" linux.json "runs/linux/$scope"
done
# Bring both hosts' run directories together, then audit outside the published records.
python "$study/audit.py" --pack runs --output replay
```

For the same-wheel diagnostic, use the new installation as the active interpreter's first import location and run `python benchmarks/native-015/ablate.py --wheel WHEEL --output fresh.jsonl` on each CPU. For resume verification, run `checkpoints.py write FOLDER DEVICE` under 0.14.2 and `checkpoints.py read FOLDER DEVICE` under 0.15.0. This checks every array before the first new step and compares against a continuation from the old process. It then saves, restores and checks three more updates.

The additional CUDA panels run under the same host and environment as the Linux version comparison. Use `python benchmarks/native-015/isolated_cuda.py cuda-default linux.json isolated` and `python benchmarks/native-015/xla_control.py cuda-lbfgs linux.json xla-fixed`. The latter uses the shared SciPy worker directly. Its initial wrapper stopped before launching a fit because the matched harness supplies a CPU thread flag. The corrected wrapper preserves that flag and adds only the two [GPU settings](XLA.md). The primary CUDA panel explicitly selects CUDA with the worker's normal GPU compilation defaults. The extra panel adopts the two compiler settings from the archived CUDA launcher.

The shipped [CUDA source](residual.cu) can be compiled with [build_ptx.py](build_ptx.py) and a path to CUDA 12.4's NVRTC shared library. This is a maintainer step. Ordinary wheel users do not need NVRTC to execute the packaged short residual kernel.

For a new 0.15.1 CPU run, follow the installation and `core` commands above with `0.15.1` in the candidate and nexde entries. Use the tag v0.15.0 when recreating the original measurements. Run the 0.15.1 checkpoint reader with `--expected-version 0.15.1` in a fresh folder containing only the 0.14.2 writer's files.
