# Matched CPU L-BFGS benchmark

> The [CPU and CUDA rerun](lbfgs-cuda-recheck.md) supersedes these historical tables. With JAX x64 unset, the shared SciPy arms for NeXDE CPU-XLA, JAX JVP, and JAX jet AD loaded later iterates in float32. A diagnostic rerun reproduced 12 affected archived endpoints exactly. The corrected run keeps those iterates in float64. [Precision check](data/lbfgs-cuda-recheck/historical-precision-check.json)

NeXDE 0.9.4 ran two PDEs on an Apple M3 Max with 36 GiB RAM and macOS 26.6.2. The primary plan fixed three seeds and 150 accepted updates. The initial objective and full gradient matched across all Python trials. The largest relative differences were 4.45 × 10⁻¹⁶ for loss and 1.45 × 10⁻¹⁵ for the gradient. [Frozen plan](data/cpu-lbfgs-workshop/plan.json) · [Raw Python trials](data/cpu-lbfgs-workshop/runs.jsonl)

Both workloads use a float64 2–32–32–1 tanh network, identical initial weights, and identical interior and boundary point clouds. The common training loss is mean squared PDE residual plus ten times the mean squared residual of each boundary condition. Held-out error is relative L2 against the analytic solution on a separate 48 × 48 grid. The joint targets are loss ≤ 0.03 and L2 ≤ 5% for Poisson, and loss ≤ 0.006 and L2 ≤ 4% for heat. The fixed-update speed comparison also requires the candidate's final loss within 5% of the control and its held-out error within 10%, with the frozen numerical floors.

The shared SciPy panel passes the same unbounded L-BFGS-B algorithm, history length and line-search limits to each objective engine. It uses the released libraries' derivatives with matching loss, samples and model. PINA and TorchPhysics supply their differentiation APIs around a matched PyTorch network. PhysicsNeMo uses its PhysicsInformer. The cold clock includes the existing adapters' initialization, which constructs an unused Adam optimizer for the PyTorch controls. The JAX JVP control uses nested forward-mode derivatives. The JAX jet control uses JAX differentiation of the specialized jet formulation. The native NeXDE, DeepXDE/PyTorch and NeuralPDE.jl/Optim.jl arms use their respective line searches. The PyTorch arm keeps its optimizer and history across ten-iteration calls and counts the closures at each block start. [Released-library adapters](adapters.py) · [JAX controls](matched_adapters.py) · [NeuralPDE documented Optim workflow](https://docs.sciml.ai/NeuralPDE/dev/tutorials/systems/)

Timing covers fresh processes with installed packages and ordinary OS caches. Cold time includes imports, problem setup, compilation, line searches, validation and process exit. Warm time sums the optimizer blocks after the first block and excludes validation. Target time includes startup and ends at the first scheduled check passing both thresholds. Checks run every 10 scheduled iterations and at the final iterate. Peak RAM is the peak resident set of the measured process, including the imported runtime. The runner configures one numerical compute thread for BLAS, PyTorch and Julia. XLA can use concurrent runtime and compiler threads. The raw Python trials include process CPU seconds and host load. Runs were serial and paired by workload and seed.

Each timing or loss cell below is a median over three seeds. The fixed-budget ratio tables use only pairs that passed the quality rules. The target columns include pairs that reached the same absolute quality target, including trajectories with different endpoint losses. All 78 Python processes completed and reported 150 accepted updates each.

## 2D Poisson with 1,024 interior points

Every Python method missed the loss target at the primary 150-update budget. The clocks here show the work performed at that budget. The fixed-update and time-to-target claims require the quality gate.

| Method | Cold s | Warm s | Peak RAM MiB | Joint optimizer calls | Final loss | Held-out L2 | Target hits | Target s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | 0.846 | 0.134 | 94.4 | 163 | 0.11186 | 3.634% | 0/3 | — |
| NeXDE CPU-XLA | 2.373 | 0.148 | 350.5 | 161 | 0.108635 | 3.895% | 0/3 | — |
| DeepXDE 1.15.1 | 6.243 | 0.315 | 484.6 | 163 | 0.105989 | 3.303% | 0/3 | — |
| NeuroDiffEq 0.7.0 | 5.713 | 0.334 | 459.2 | 165 | 0.107342 | 3.347% | 0/3 | — |
| PINA 0.3.2.post2611 | 5.598 | 0.360 | 469.8 | 165 | 0.107342 | 3.347% | 0/3 | — |
| TorchPhysics 1.1.2 | 5.188 | 0.315 | 448.3 | 161 | 0.103795 | 3.391% | 0/3 | — |
| PhysicsNeMo 2.3.0 | 4.778 | 0.300 | 410.9 | 161 | 0.109551 | 3.607% | 0/3 | — |
| PINNx 0.0.4 | 7.018 | 0.254 | 672.7 | 162 | 0.102554 | 3.062% | 0/3 | — |
| Compiled JAX JVP | 2.508 | 0.170 | 355.3 | 164 | 0.0991845 | 3.124% | 0/3 | — |
| Compiled JAX jet AD | 2.756 | 0.277 | 394.8 | 164 | 0.116275 | 3.789% | 0/3 | — |
| NeXDE CPU, Armijo | 0.405 | 0.132 | 60.1 | 166 | 0.1157 | 3.695% | 0/3 | — |
| NeXDE CPU-XLA, Armijo | 2.140 | 0.301 | 316.9 | 164 | 0.110951 | 3.657% | 0/3 | — |
| DeepXDE / PyTorch, strong Wolfe | 6.259 | 0.351 | 485.5 | 176 | 0.0913456 | 3.219% | 0/3 | — |

## 1D transient heat with 4,096 interior points

| Method | Cold s | Warm s | Peak RAM MiB | Joint optimizer calls | Final loss | Held-out L2 | Target hits | Target s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | 1.101 | 0.348 | 111.1 | 168 | 0.00171947 | 0.511% | 3/3 | 0.879 |
| NeXDE CPU-XLA | 2.482 | 0.257 | 357.2 | 166 | 0.00150296 | 0.472% | 3/3 | 2.252 |
| DeepXDE 1.15.1 | 6.728 | 0.725 | 571.0 | 166 | 0.0016683 | 0.544% | 3/3 | 5.964 |
| NeuroDiffEq 0.7.0 | 6.257 | 0.793 | 551.7 | 167 | 0.00165202 | 0.571% | 3/3 | 5.469 |
| PINA 0.3.2.post2611 | 6.052 | 0.809 | 543.1 | 167 | 0.00165202 | 0.571% | 3/3 | 5.247 |
| TorchPhysics 1.1.2 | 5.583 | 0.725 | 467.4 | 167 | 0.00176725 | 0.562% | 3/3 | 4.900 |
| PhysicsNeMo 2.3.0 | 5.362 | 0.864 | 436.4 | 169 | 0.00169627 | 0.555% | 3/3 | 4.524 |
| PINNx 0.0.4 | 7.156 | 0.416 | 684.9 | 168 | 0.00167899 | 0.560% | 3/3 | 6.560 |
| Compiled JAX JVP | 2.613 | 0.287 | 377.4 | 166 | 0.00177825 | 0.613% | 3/3 | 2.378 |
| Compiled JAX jet AD | 2.905 | 0.476 | 413.0 | 173 | 0.00223184 | 0.741% | 3/3 | 2.585 |
| NeXDE CPU, Armijo | 0.670 | 0.350 | 75.7 | 176 | 0.00245727 | 0.867% | 3/3 | 0.524 |
| NeXDE CPU-XLA, Armijo | 2.274 | 0.416 | 328.0 | 169 | 0.00196836 | 0.633% | 3/3 | 2.052 |
| DeepXDE / PyTorch, strong Wolfe | 6.812 | 0.814 | 583.9 | 181 | 0.0016738 | 0.684% | 3/3 | 6.008 |

### Heat paired timing and quality

Ratios divide NeXDE time or RAM by the control's. The fixed-budget columns use same-seed pairs that passed both endpoint tests. Paired target ratios reflect the first check at the common loss and field threshold.

| NeXDE route | Control | Fixed pairs | Cold ratio | Warm ratio | RAM ratio | Both hit target | Target ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | DeepXDE 1.15.1 | 3/3 | 0.164 | 0.482 | 0.195 | 3/3 | 0.148 |
| NeXDE native CPU | NeuroDiffEq 0.7.0 | 3/3 | 0.176 | 0.442 | 0.201 | 3/3 | 0.161 |
| NeXDE native CPU | PINA 0.3.2.post2611 | 3/3 | 0.182 | 0.432 | 0.205 | 3/3 | 0.168 |
| NeXDE native CPU | TorchPhysics 1.1.2 | 2/3 | 0.195 | 0.480 | 0.238 | 3/3 | 0.179 |
| NeXDE native CPU | PhysicsNeMo 2.3.0 | 3/3 | 0.205 | 0.400 | 0.255 | 3/3 | 0.195 |
| NeXDE native CPU | PINNx 0.0.4 | 3/3 | 0.153 | 0.853 | 0.162 | 3/3 | 0.134 |
| NeXDE native CPU | Compiled JAX JVP | 2/3 | 0.418 | 1.207 | 0.295 | 3/3 | 0.371 |
| NeXDE native CPU | Compiled JAX jet AD | 2/3 | 0.377 | 0.732 | 0.257 | 3/3 | 0.342 |
| NeXDE CPU-XLA | DeepXDE 1.15.1 | 2/3 | 0.369 | 0.355 | 0.618 | 3/3 | 0.377 |
| NeXDE CPU-XLA | NeuroDiffEq 0.7.0 | 2/3 | 0.396 | 0.325 | 0.653 | 3/3 | 0.412 |
| NeXDE CPU-XLA | PINA 0.3.2.post2611 | 2/3 | 0.408 | 0.318 | 0.663 | 3/3 | 0.429 |
| NeXDE CPU-XLA | TorchPhysics 1.1.2 | 2/3 | 0.442 | 0.358 | 0.769 | 3/3 | 0.465 |
| NeXDE CPU-XLA | PhysicsNeMo 2.3.0 | 2/3 | 0.463 | 0.301 | 0.825 | 3/3 | 0.496 |
| NeXDE CPU-XLA | PINNx 0.0.4 | 2/3 | 0.345 | 0.622 | 0.525 | 3/3 | 0.344 |
| NeXDE CPU-XLA | Compiled JAX JVP | 2/3 | 0.946 | 0.901 | 0.954 | 3/3 | 0.947 |
| NeXDE CPU-XLA | Compiled JAX jet AD | 1/3 | 0.854 | 0.544 | 0.865 | 3/3 | 0.871 |
| NeXDE CPU, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | 0.099 | 0.432 | 0.130 | 3/3 | 0.087 |
| NeXDE CPU-XLA, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | 0.334 | 0.514 | 0.562 | 3/3 | 0.343 |

The native CPU route's matched warm fit was 20.7% slower than compiled JAX JVP on the two qualified heat pairs. CPU-XLA saved 9.9% warm time and 5.4% cold time against JAX JVP on its two qualified heat pairs. All three seeds reached the target on each route. NeXDE's native Armijo implementation reached the target earlier than DeepXDE/PyTorch on all three heat seeds. One of those pairs met the stricter endpoint loss and error rules after 150 steps. The archived JSON keeps the missed seed-level gates, all evaluations and all checkpoints.

## Native NeuralPDE.jl comparison

NeuralPDE.jl 7.5.0 used exact coordinate derivatives through Enzyme and Optim.jl 2.3.2 with its default Hager–Zhang line search. NeXDE used Armijo backtracking. Each matched fit observed 150 accepted iterates. The wrapper counted actual value and gradient requests and cross-checked Optim's reported counts. All measured Julia optimizer requests were joint evaluations. Cold includes Julia startup, symbolic lowering and JIT compilation. [Native plan](data/cpu-lbfgs-workshop/neuralpde-plan.json) · [Raw native pairs](data/cpu-lbfgs-workshop/neuralpde-runs.jsonl)

| Workload | Native solver | Cold s | Warm s | Peak RAM MiB | Joint calls | Final loss | Held-out L2 | Target hits | Target s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2D Poisson | NeXDE / Armijo | 0.407 | 0.132 | 59.7 | 166 | 0.1157 | 3.695% | 0/3 | — |
| 2D Poisson | NeuralPDE.jl / Optim.jl | 80.589 | 1.088 | 2507.0 | 164 | 0.106194 | 3.418% | 0/3 | — |
| 1D heat | NeXDE / Armijo | 0.670 | 0.350 | 76.2 | 176 | 0.00245727 | 0.867% | 3/3 | 0.529 |
| 1D heat | NeuralPDE.jl / Optim.jl | 74.669 | 3.401 | 2504.6 | 169 | 0.00178077 | 0.725% | 3/3 | 72.203 |

Both approaches missed the Poisson loss target at 150 updates. On heat, NeXDE reached the common target sooner in 3/3 pairs. Its median paired warm time was 89.8% lower in the 2/3 pairs that passed the equal-update endpoint rules. Heat seed 80329 missed both the paired field and paired loss tolerances, which limits the fixed-budget claim. Julia startup and symbolic compilation are part of the cold and target clocks.

## Separately frozen Poisson follow-up at 600 updates

After the 150-step loss misses, the follow-up gave every Python method a 600-update cap with the original seeds, loss and field targets, and paired endpoint tolerances. The SciPy evaluation cap scaled with the iteration cap. All 39 runs reached the absolute target and reported 600 accepted updates. [Follow-up plan](data/cpu-lbfgs-workshop/poisson-600-plan.json) · [Raw follow-up trials](data/cpu-lbfgs-workshop/poisson-600-runs.jsonl)

| Method | Cold s | Warm s | Peak RAM MiB | Joint optimizer calls | Final loss | Held-out L2 | Target updates | Target s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | 1.337 | 0.566 | 94.6 | 644 | 0.000845157 | 0.192% | 200 | 0.879 |
| NeXDE CPU-XLA | 2.943 | 0.632 | 348.3 | 645 | 0.000953181 | 0.222% | 200 | 2.406 |
| DeepXDE 1.15.1 | 7.411 | 1.322 | 493.9 | 645 | 0.000953645 | 0.230% | 210 | 6.051 |
| NeuroDiffEq 0.7.0 | 6.955 | 1.419 | 475.1 | 651 | 0.00112073 | 0.229% | 210 | 5.557 |
| PINA 0.3.2.post2611 | 6.853 | 1.551 | 486.9 | 651 | 0.00112073 | 0.229% | 210 | 5.374 |
| TorchPhysics 1.1.2 | 6.243 | 1.328 | 458.1 | 647 | 0.000845122 | 0.222% | 210 | 4.933 |
| PhysicsNeMo 2.3.0 | 5.830 | 1.293 | 411.4 | 644 | 0.000809823 | 0.230% | 210 | 4.518 |
| PINNx 0.0.4 | 7.986 | 1.080 | 675.4 | 644 | 0.000890487 | 0.238% | 210 | 6.830 |
| Compiled JAX JVP | 3.119 | 0.719 | 355.7 | 649 | 0.00113322 | 0.212% | 200 | 2.493 |
| Compiled JAX jet AD | 3.721 | 1.171 | 390.6 | 645 | 0.000867778 | 0.224% | 210 | 2.777 |
| NeXDE CPU, Armijo | 0.904 | 0.574 | 59.1 | 661 | 0.00100143 | 0.212% | 220 | 0.477 |
| NeXDE CPU-XLA, Armijo | 3.175 | 1.292 | 315.5 | 656 | 0.00103177 | 0.278% | 220 | 2.233 |
| DeepXDE / PyTorch, strong Wolfe | 7.562 | 1.492 | 500.4 | 705 | 0.00107267 | 0.237% | 200 | 6.104 |

### Poisson follow-up paired timing and quality

| NeXDE route | Control | Fixed pairs | Cold ratio | Warm ratio | RAM ratio | Both hit target | Target ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| NeXDE native CPU | DeepXDE 1.15.1 | 2/3 | 0.180 | 0.431 | 0.186 | 3/3 | 0.145 |
| NeXDE native CPU | NeuroDiffEq 0.7.0 | 3/3 | 0.192 | 0.399 | 0.199 | 3/3 | 0.160 |
| NeXDE native CPU | PINA 0.3.2.post2611 | 3/3 | 0.194 | 0.370 | 0.194 | 3/3 | 0.164 |
| NeXDE native CPU | TorchPhysics 1.1.2 | 1/3 | 0.212 | 0.425 | 0.207 | 3/3 | 0.178 |
| NeXDE native CPU | PhysicsNeMo 2.3.0 | 2/3 | 0.227 | 0.440 | 0.228 | 3/3 | 0.195 |
| NeXDE native CPU | PINNx 0.0.4 | 2/3 | 0.171 | 0.522 | 0.140 | 3/3 | 0.130 |
| NeXDE native CPU | Compiled JAX JVP | 2/3 | 0.427 | 0.790 | 0.266 | 3/3 | 0.353 |
| NeXDE native CPU | Compiled JAX jet AD | 1/3 | 0.355 | 0.481 | 0.243 | 3/3 | 0.317 |
| NeXDE CPU-XLA | DeepXDE 1.15.1 | 2/3 | 0.399 | 0.479 | 0.703 | 3/3 | 0.398 |
| NeXDE CPU-XLA | NeuroDiffEq 0.7.0 | 2/3 | 0.444 | 0.447 | 0.731 | 3/3 | 0.435 |
| NeXDE CPU-XLA | PINA 0.3.2.post2611 | 2/3 | 0.425 | 0.410 | 0.713 | 3/3 | 0.448 |
| NeXDE CPU-XLA | TorchPhysics 1.1.2 | 2/3 | 0.470 | 0.475 | 0.754 | 3/3 | 0.488 |
| NeXDE CPU-XLA | PhysicsNeMo 2.3.0 | 2/3 | 0.504 | 0.487 | 0.844 | 3/3 | 0.531 |
| NeXDE CPU-XLA | PINNx 0.0.4 | 2/3 | 0.383 | 0.582 | 0.514 | 3/3 | 0.353 |
| NeXDE CPU-XLA | Compiled JAX JVP | 1/3 | 0.945 | 0.879 | 0.972 | 3/3 | 0.960 |
| NeXDE CPU-XLA | Compiled JAX jet AD | 2/3 | 0.829 | 0.535 | 0.888 | 3/3 | 0.866 |
| NeXDE CPU, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | 0.119 | 0.381 | 0.119 | 3/3 | 0.079 |
| NeXDE CPU-XLA, Armijo | DeepXDE / PyTorch, strong Wolfe | 1/3 | 0.417 | 0.852 | 0.631 | 3/3 | 0.362 |

NeXDE's native CPU objective engine under shared SciPy passed 13 of 18 fixed-budget pairs against the six released Python libraries and saved cold time, warm time and RAM in all 13. It reached the common target sooner in all 18. The two qualified pairs against compiled JAX JVP used 21.0% less warm time on this workload. NeXDE CPU-XLA had one fixed-budget pair against that control and saved 12.1% warm time in that pair. The follow-up used the Python roster. The native Julia comparison above covers the original 150-update panel.

## Reproduce and audit

The [runtime locks](data/cpu-lbfgs-workshop/environments/) record all resolved Python versions for each clean environment. Use the CPython versions listed in each lock. The [release files](https://pypi.org/project/nexde/0.9.4/#files) provide the macOS arm64 wheels. The runner compares every installed NeXDE package file with the supplied wheel and checks its SHA-256 against the frozen plan. Each JSONL metadata row also records the fixture and adapter hashes.

Create the four environments under one directory, using the lock's filename stem for each environment name. Install the corresponding lock into each environment with `uv pip install --no-deps -r <lock> --python <env>/bin/python`. Set `NEXDE_BENCH_ENVS` to their parent directory, and `NEXDE_WHEEL_CP311` and `NEXDE_WHEEL_CP313` to the appropriate wheel files.

```sh
"$NEXDE_BENCH_ENVS/main-env/bin/python" -B benchmarks/compare_cpu_lbfgs.py \
  --env-root "$NEXDE_BENCH_ENVS" --wheel311 "$NEXDE_WHEEL_CP311" \
  --wheel313 "$NEXDE_WHEEL_CP313" > cpu-lbfgs.jsonl
python -B benchmarks/audit_cpu_lbfgs.py cpu-lbfgs.jsonl
python -B benchmarks/audit_cpu_lbfgs.py
```

Use Julia 1.13.4 for the native comparison. The Optim and NeuralPDE versions and the full dependency manifest are locked. The Julia wrapper checks the same objective and entire gradient at initialization and uses the same monotonic clock as the Python parent for cold and target times.

```sh
julia --project=benchmarks/data/cpu-lbfgs-workshop/julia-env -e 'using Pkg; Pkg.instantiate()'
"$NEXDE_BENCH_ENVS/main-env/bin/python" -B benchmarks/compare_neuralpde_lbfgs.py \
  --julia "$(command -v julia)" --wheel "$NEXDE_WHEEL_CP313" > neuralpde-lbfgs.jsonl
```

The longer Poisson follow-up uses the original benchmark code with the separately committed [600-update plan](data/cpu-lbfgs-workshop/poisson-600-plan.json). The frozen runner accepts the plan at a fixed relative path. Populate that path in a temporary snapshot to replay or audit the longer run.

```sh
NEXDE_BENCH_SNAPSHOT="$(mktemp -d)"
git archive 79c31a7079f9c9e4c550c3f40fcc3b593246bcab benchmarks | tar -x -C "$NEXDE_BENCH_SNAPSHOT"
cp benchmarks/data/cpu-lbfgs-workshop/poisson-600-plan.json \
  "$NEXDE_BENCH_SNAPSHOT/benchmarks/data/cpu-lbfgs-workshop/plan.json"
"$NEXDE_BENCH_ENVS/main-env/bin/python" -B "$NEXDE_BENCH_SNAPSHOT/benchmarks/compare_cpu_lbfgs.py" \
  --env-root "$NEXDE_BENCH_ENVS" --wheel311 "$NEXDE_WHEEL_CP311" \
  --wheel313 "$NEXDE_WHEEL_CP313" > poisson-600.jsonl
python -B "$NEXDE_BENCH_SNAPSHOT/benchmarks/audit_cpu_lbfgs.py" poisson-600.jsonl
```

The [checksum file](data/cpu-lbfgs-workshop/SHA256SUMS) covers the published traces, dependency locks, and plans. These results describe two manufactured PDEs on the measured Apple CPU. The archived Linux comparison uses Adam on different workloads. Process timings here provide descriptive estimates from three seeds, with differences in compiler startup, operating-system caches and host load recorded in the traces.
