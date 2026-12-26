# Changelog

## 0.15.1

- Ship the native training engine with a compatibility fix for long L-BFGS vectors on NumPy before 2.3. The native recursion now follows the active NumPy reduction buffer. Float32 on NumPy 1.x retains its mixed-precision NumPy recursion.
- Repeat the installed CPU comparison against 0.14.2 and restore checkpoints on all nine tested host and device combinations. [Measurements](benchmarks/native-015/patch/RESULTS.md) · [Original build and compatibility findings](benchmarks/native-015/PATCH.md)

## 0.15.0 (tagged, unpublished)

- Report the existing 2% field-error target in the adaptive operator example so its validation status is defined.
- Execute eligible CPU PINN objectives and derivatives in C++, reuse scratch buffers and run Adam in blocks. L-BFGS uses the native objective and a compiled two-loop recursion.
- Run eligible traced tensor programs in C++ with reusable temporary storage. Keep the array and optional PyTorch routes for broader operations.
- Share the pointwise residual graph with Metal and CUDA. Ship a precompiled CUDA kernel for short nonlinear residuals and inverse parameters.
- Inspect `trainer.execution_engine`, `fit.report["execution_engine"]` or a compiled function's `execution_engine`. The JSON problem format and checkpoint format are unchanged. [Runtime guide](docs/python.md#inspect-native-execution) · [Measurements](benchmarks/native-015/RESULTS.md)

## 0.14.2

- Use native derivatives for `Tensor.pow`, `Tensor.matmul` and equal-length vector `Tensor.dot`, including higher derivatives.
- Report the engine used by a dynamic branch on each call. An unsupported tensor method can use PyTorch without changing how the next branch runs. [Backend guide](docs/python.md#use-pytorch-for-an-unsupported-function)

## 0.14.1

- Correct the evaluation-grid description for the 128-point custom PINN benchmark. Preserve the original grid measurements and add a [disjoint CPU replay](benchmarks/tensor-014/README.md#disjoint-evaluation) for all three sizes. Solver and checkpoint code are unchanged.

## 0.14.0

- Add stable probability functions, contractions, reductions, shape operations, four activation layers and Hessian-vector products. [Tensor API](docs/python.md#tensor-operations-and-graph-reuse)
- Reuse subexpressions and temporary slots, cache multiple signatures with a size limit, and evaluate scalar Python branches eagerly when requested.
- Differentiate unsupported functions or one extra loss with optional PyTorch. [Examples](docs/python.md#use-pytorch-for-an-unsupported-function)
- Accelerate CPU softmax and integer powers. Use Apple Accelerate or glibc vector trigonometry on eligible CPUs. [Matched timings](benchmarks/tensor-014/README.md)
- Add opt-in `nexde precompile` and `nx.precompile` for a trusted XLA cache on the target machine.

## 0.13.1

- Seed PyTorch before a factory imports it in a spawned worker. Verify two-process continuation against a single-worker run. The 0.13.0 candidate was withheld from PyPI after this regression was detected.

## 0.13.0

- Select native, automatic or PyTorch differentiation from the [Python API](docs/python.md#choose-the-differentiation-backend). Use external networks with the existing objective, optimizer and resumable checkpoints.
- Reuse derivative evaluations for coincident physics and data terms on custom networks, dispatch eligible dense subgraphs to the native CPU kernels, and accelerate standalone tensor gradients. [Matched measurements](benchmarks/autodiff-013/README.md)

## 0.12.0

- Added native modules, shared parameters, independent field networks, mixed coordinate derivatives, portable graph checkpoints and optimizer continuation. [Python guide](docs/python.md#build-your-own-network)

## 0.11.0

- Added differentiable tensor operations, reusable scalar value-and-gradient programs and automatic [additional losses](docs/python.md#add-an-objective-to-a-solver).
- Added installed-wheel checks on pushes and pull requests. The manually started release workflow builds and tests each distribution once before an optional PyPI upload.

## 0.10.0

- Added exact parameterized initial and endpoint conditions and broadcast bundle prediction. [Example](examples/solution_families.py)
- Added one-shot linear readout transfer and teacher observations across architectures. [Transfer](docs/python.md#transfer-a-solution)
- Added pointwise residual maps and conditional error bounds for first-order systems and Poisson problems. Sample-only estimates carry a separate label. Python, JSON and MCP expose the coordinate diagnostics. [Error maps](docs/python.md#map-residuals-and-bound-errors)
- Added SoftAdapt and ReLoBRaLo loss balancing with checkpointed comparison history.
- Added `checkpoint_info`, `nexde checkpoint-info`, automatic restoration of training overrides and repeat seeds, and the starting iteration in resume reports. Fourier and mesh resumes validate their layouts without initializing a random model. [State verification](tests/test_resume_matrix.py)

## 0.9.7

- Save model weights, resumable training state, and per-seed results on drives without hard links, including exFAT. Existing checkpoints remain protected. [Saving and resuming](docs/python.md#save-and-resume-a-fit)
- Release tests check that weights and optimizer state survive a save and reload exactly. Continued training is compared with a separate float64 run within `1e-12` relative and absolute tolerance.

## 0.9.6 (tag only)

- Publication stopped when the Intel Mac test required bitwise equality after additional L-BFGS updates. The two fitted coefficients differed by less than `1e-15`. [Build log](https://github.com/Lakshay-13/NeXDE/actions/runs/50643053038/job/156267459925)

## 0.9.5

- Add opt-in strong-Wolfe line search for L-BFGS in Python, the CLI, and MCP. Checkpoints save the selected line search, and older L-BFGS checkpoints load with Armijo. [Optimization options](docs/python.md#inverse-fitting-and-optimization)
- Compile the L-BFGS curvature-history recursion on eligible XLA fits and rebuild compiled objectives when training terms change.
- Report same-seed Apple CPU and NVIDIA CUDA L-BFGS timings, peak RAM, final losses, and held-out errors. [Matched benchmark results](benchmarks/lbfgs-cuda-recheck.md)

## 0.9.4

- Fit physics-informed Fourier operators on Cartesian grids and multiscale, rotation-equivariant mesh operators on fixed or prescribed moving meshes. The Fourier and mesh builders use the same Python, JSON CLI, and MCP interfaces. [Fourier example](examples/periodic_fourier.py) · [Moving mesh example](examples/moving_mesh.py) · [Python API](docs/python.md)
- Fit tensor-valued fields with differentiable residual callbacks, solve semi-explicit differential-algebraic systems, and refine quadrature on curved or moving domains. Bayesian inverse fits can infer measurement noise and learn a dense sampling metric. [Verified workflow matrix](docs/feature-matrix.md)
- Share one fit across local XLA devices, resume a stored learning-rate schedule, and run seeded repeats with `repeats` and `workers`. Existing `pinnrun` and `pinnfit` checkpoints remain usable. [Data parallelism](docs/python.md#share-one-fit-across-xla-devices) · [Migration](docs/migration.md)
- Reuse fixed Fourier input derivatives, fuse common native derivatives, and load the public Python API on demand. Benchmarks report loss, held-out error, and fresh and warm time at the same optimizer budget. [Seven-library comparison](benchmarks/published-cpu-dev64-three-seed.md) · [Apple CPU and Metal](benchmarks/representative-dev64-apple.md) · [Linux CPU-XLA](benchmarks/representative-dev64-linux-cpu-xla.md) · [Original Linux CPU profile](benchmarks/representative-dev64-linux-cpu.md) · [NVIDIA CUDA](benchmarks/representative-dev64-cuda-xla.md) · [Fourier and import benchmarks](benchmarks/fourier-decoder/AFFINE_BASIS_RESULTS.md)

## 0.9.4.dev64

- Bind a real input basis for small-mode periodic linear Fourier trunks on Metal. The training route uses a matrix product and its transpose for the trunk and retains the analytic decoder.
- Load the public Python API on demand. The earlier `pinnfit` and `pinnrun` namespaces resolve the same public objects and checkpoint modules. [Verification plan](benchmarks/fourier-decoder/AFFINE_BASIS_PLAN.md)

## 0.9.4.dev63

- Cache fixed Fourier input modes and reuse input derivatives across eligible periodic linear trunks. This reduces the transforms repeated on each update and keeps the native parameter adjoint. CPU XLA can apply small retained-mode banks directly. [Matched timings, final losses, and errors](benchmarks/fourier-decoder/LINEAR_TRUNK_RESULTS.md)

## 0.9.4.dev62

- Share a Fourier fit across local XLA devices. Each device processes complete grids, and the fit reduces the globally normalized objective and its parameter gradients. The Python, JSON CLI, and MCP interfaces accept device lists. [Darcy example](examples/fourier_operator.py) · [Python API](docs/python.md#share-a-fit-over-fourier-grids)

## 0.9.4.dev61

- Share mesh training across local XLA devices. Shards keep graphs and time trajectories intact, reduce the common loss and parameter gradients, and use existing Adam and L-BFGS state formats. [Coupled PDE example](examples/distributed_mesh.py) · [Equal-update timing and loss](benchmarks/graph/temporal/DEVICE_SHARING_RESULTS.md)

## 0.9.4.dev60

- Add trainable temporal Fourier modes to fixed and moving mesh trajectories. Python, CLI, and MCP share the `temporal_modes` setting. Checkpoints store the modal weights and can predict at new sample times. [Oscillatory diffusion example](examples/spectral_mesh.py)

## 0.9.4.dev59

- Fit prescribed moving triangular and tetrahedral mesh trajectories through Python, CLI, and MCP. Time derivatives evaluate at fixed physical locations. Lateral boundaries use each frame's surface normals and weights. [Coupled diffusion example](examples/moving_mesh.py)

## 0.9.4.dev58

- Reuse compiled CUDA Adam execution to evaluate built-in mesh objectives without advancing the optimizer. This removes a separate first-use loss evaluation from static and temporal mesh fits. [Fixed-update replay plan](benchmarks/graph/temporal/LOSS_REPLAY.md)

## 0.9.4.dev57

- Fit time-dependent graph operators on irregular trajectories over triangular and tetrahedral meshes. Use named time derivatives, initial and final conditions, per-frame data, and one saved optimizer across Python, the CLI, and MCP. Spatial rotations and reflections remain equivariant. [Coupled diffusion trajectories](examples/temporal_mesh.py)

## 0.9.4.dev56

- Add rotation-equivariant mesh operators with named scalar and vector fields, multiscale message passing, and portable optimizer checkpoints. Python, JSON, CLI, and MCP accept the same equivariance options. [Rotated 2D and 3D examples](examples/equivariant_mesh.py)

## 0.9.4.dev55

- Prepare fixed mesh geometry and prescribed-input derivatives on the host before XLA training. Bound the number of CPU XLA graph batches, and use padded gathers and a composed edge projection where their CUDA XLA layouts are eligible. [Matched 600-update replay](benchmarks/graph/multiscale/XLA_REPLAY_RESULTS.md)

## 0.9.4.dev54

- Add optional multiscale graph message passing on triangle and tetrahedron meshes. `graph_levels` works with the mesh solver, checkpoints, CLI, and MCP. [Mesh operator API](docs/python.md#fit-a-physics-informed-mesh-operator)

## 0.9.4.dev53

- Use the faster rowwise contraction for thin scalar multi-branch DeepONet fits in float32 on CUDA XLA.

## 0.9.4.dev52

- Retain the established reduction order below 1,024 rows in float32 multi-branch DeepONet fits.

## 0.9.4.dev51

- Share coordinate and sensor derivatives on complete Cartesian collocation products with multiple DeepONet branches. Reduce parameter adjoints over reused branch inputs, including repeated sensor values.

## 0.9.4.dev50

- Learn shared or layer-wise activation scales in DeepONet coordinate trunks and sensor branches. Python, JSON, CLI, and MCP use the same solver and save the scales with the optimizer state. [Poisson example](examples/adaptive_operator.py) · [JSON](src/nexde/data/adaptive-operator.json)

## 0.9.4.dev49

- Configure on-demand CUDA allocation before the first Linux XLA device lookup, including CPU-XLA. Keep explicit JAX allocator settings.
- Report an empty CUDA device mask before loading a GPU runtime.

## 0.9.4.dev48

- Share one XLA fit across local devices with `devices` in Python, JSON, and MCP, or `--devices` on the CLI.
- Reduce gradients across row shards for compiled Adam and L-BFGS. Checkpoints can resume with a different device layout.

## 0.9.4.dev47

- Fuse narrow coordinate and scalar output reductions for large grouped CUDA XLA fits on NVIDIA Blackwell. The grouped derivatives, weighted residuals, and Adam step schedule use the same public solver.

## 0.9.4.dev46

- Apply eligible fixed scalar residuals and local quadrature to the hidden features before the linear readout in compiled Metal Adam fits.
- Include the runnable examples and benchmark test inputs in the source distribution and run release checks from the extracted archive.

## 0.9.4.dev45

- Default to on-demand GPU allocation when NeXDE initializes CUDA XLA, including parallel repeat workers sharing a device.

## 0.9.4.dev44

- Fuse the native coordinate and scalar readout pullbacks at smaller jet batches on Apple silicon. The installed wheel clears the fixed-update fresh and warm CPU timing gates. [Representative timings and losses](benchmarks/representative-dev44-cpu.md)

## 0.9.4.dev43

- Compile value prediction independently for eligible CUDA XLA tanh networks on Blackwell, including coupled fields and inverse models.

## 0.9.4.dev42

- Use system Accelerate for eligible dense jet products on Apple silicon with OpenBLAS-linked NumPy.

## 0.9.4.dev41

- Reuse the captured CUDA XLA optimizer executable for fitting and gradient inspection on eligible float32 scalar models on Blackwell.
- Initialize CUDA XLA Adam moments from a shared immutable zero state.

## 0.9.4.dev40

- Compile JAX value prediction through hard initial and boundary conditions using the same fused network path as unconstrained models.

## 0.9.4.dev39

- Select the fixed-bound CUDA XLA Adam loop for smaller jet batches. Larger batches use the established dynamic loop.

## 0.9.4.dev38

- Compile full CUDA XLA Adam blocks with a fixed loop bound. Partial blocks retain their exact update count and gradient inspection keeps the optimizer state intact.
- Combine the first affine layer's coordinate weight and bias reductions in eligible float32 CUDA XLA fits.

## 0.9.4.dev37

- Derive hidden constraints and consistent initial values for semi-explicit differential-algebraic systems. The DAE builder and JSON schema support forward and inverse fits. [Index-three example](examples/index_reduced_dae.py) · [Python and JSON](docs/python.md#fit-a-differential-algebraic-equation)

## 0.9.4.dev36

- Apply analytic coordinate differentiation through a Fourier operator's decoder. The Python, CLI, and MCP interfaces accept an optional tanh decoder width and a differentiation method. [Darcy example](examples/fourier_operator.py) · [Python and JSON](docs/python.md#fit-a-physics-informed-fourier-operator)

## 0.9.4.dev35

- Use the runtime Adam update count in compiled CUDA XLA fits. The fixed-shape executable also handles diagnostic inspection and partial blocks.

## 0.9.4.dev34

- Infer a Gaussian standard deviation by residual term with an inverse-gamma variance prior in HMC and NUTS. Retrieve the scale draws through Python or posterior summaries through JSON, CLI and MCP. [Inverse ODE example](examples/bayesian_noise.py)

## 0.9.4.dev33

- Learn a dense inverse mass during HMC and NUTS warmup over active model and coefficient parameters. Python exposes the learned matrices and the shared JSON schema accepts `adapt_mass="dense"`. [Analytic inverse example](examples/bayesian_dense.json)

## 0.9.4.dev32

- Specify a Gaussian standard deviation or a covariance matrix by residual term in HMC and NUTS. Correlated likelihoods use the same field and coefficient pullbacks as independent likelihoods. [Analytic inverse example](examples/bayesian_correlated.json)

## 0.9.4.dev31

- Define analytic scalar activations with `expr:` and preactivation `z`. NeXDE computes their coordinate derivatives and parameter gradients and stores the expression in checkpoints. [Python, JSON, CLI, and MCP](docs/python.md#choose-network-activations)

## 0.9.4.dev30

- Use packaged CUDA stencils to evaluate and backpropagate common coordinate derivatives in eager tanh Adam fits. Preserve float32 operation order and use the array implementation for other derivative layouts.

## 0.9.4.dev29

- Integrate pointwise residuals on affine moving domains with fixed or adaptive quadrature. Use physical volume weights through time and sample fixed-time sections for initial or terminal conditions. [Moving heat example](examples/moving_quadrature.py)

## 0.9.4.dev28

- Reuse affine pointwise residuals and their coordinate derivative weights across CPU Adam updates. Fixed hard constraints, sample weights, and coupled fields use the same residual plan. The benchmark records also check the completed update count where the optimizer exposes it.

## 0.9.4.dev27

- Combine dense readout refinement with adaptive resampling, volume quadrature, and loss reweighting. Rebind the least-squares problem after each objective change and preserve cumulative accepted updates across checkpoint resume. [Annulus example](examples/adaptive_readout.py)

## 0.9.4.dev26

- Choose curved adaptive quadrature splits from the directional variation of the equation that needs refinement. Reuse the fine-rule evaluations and keep the same embedded Gauss rules, volume weighting, and error tolerance. [Paired release replay](benchmarks/curved-quadrature/directional/README.md)

## 0.9.4.dev25

- Use fixed and adaptive volume quadrature on ellipsoids, concentric shells, and their space-time extrusions. Check the curved geometry on resume and include it in quadrature reports. [Poisson and annulus examples](examples/curved_quadrature.py)

## 0.9.4.dev24

- Fuse eligible second- through fourth-order tanh derivatives in eager Metal Adam fits. The installed replay used 20.1% less median warm fit time with identical model and optimizer state. [Timings, loss, memory, and accuracy](benchmarks/experimental/eager-derivatives/README.md)

## 0.9.4.dev23

- Adapt a diagonal inverse mass during HMC and NUTS warmup. Return its final values by chain in Python and report the range in JSON and MCP. [Bayesian sampling API](docs/python.md#sample-a-bayesian-posterior)

## 0.9.4.dev22

- Reuse the prebuilt CUDA affine-residual kernel in eager dense Adam fits and queue short update groups. Keep eager network derivatives in MLX array operations and preserve checkpoint and repeat behavior. [Matched eager timings and losses](benchmarks/experimental/cuda-affine-mse/eager-dev22.md)

## 0.9.4.dev21

- Fuse the weighted residual and backward pass in compiled CUDA MLX Adam fits with eligible pointwise affine equations. Bind the fixed coefficients and hard-constraint factors during preparation. [CUDA development results and installed verification](benchmarks/experimental/cuda-affine-mse/README.md)

## 0.9.4.dev20

- Reuse the compiled dense posterior evaluator on XLA across query batches of the same shape. Evaluate hard constraints in the same graph as the network. [Prediction timings and accuracy](benchmarks/posterior-prediction/README.md#reusing-the-xla-prediction-graph)

## 0.9.4.dev19

- Batch dense posterior predictions on XLA and MLX while preserving chain, draw, point, and field order. [Bayesian prediction API](docs/python.md#sample-a-bayesian-posterior)

## 0.9.4.dev17

- Resolve locally imported residual and sampling callbacks in process and Ray repeat workers using the caller's Python paths. [Regression test](tests/test_repeats.py)

## 0.9.4.dev16

- Compose shaped fields and batched Python residuals from native coordinate derivatives. Add explicit pullbacks and optional derivative rules for matrix-valued constraints and fixed maps. [Matrix ODE](examples/structured_matrix_ode.py) · [Python API](docs/python.md#fit-tensor-valued-outputs-and-residuals)

## 0.9.4.dev15

- Configure piecewise optimizer step sizes in Python, the CLI, or MCP. Resume at the saved update count on coordinate, Fourier, and mesh solvers. [Runnable example](examples/learning_rate_schedule.py) · [Schedule API](docs/python.md#schedule-step-sizes)

## 0.9.4.dev14

- Add a coupled wave example with auxiliary derivative fields and a learned forcing. The Python, CLI, and MCP workflows use named outputs and first-order compatibility equations. The Python example verifies the original second-order equations on independent points. [Example](examples/derivative_system.py) · [Packaged problem](src/nexde/data/first-order-wave.json)

## 0.9.4.dev13

- Stop coordinate, Fourier, and mesh fits at a held-out accuracy target through Python, JSON, and MCP. Report the requested and actual update counts for each seed. The low-level trainer also accepts a callback at each recorded loss. [Runnable example](examples/target_stopping.py) · [Python and CLI](docs/python.md#stop-at-a-held-out-target)

## 0.9.4.dev12

- Reuse the scaled readout Jacobian across updates when the residual is affine in the readout weights and coefficients. Rebuild the columns when the hidden weights change. [Readout API](docs/python.md#refine-a-fitted-models-readout)

## 0.9.4.dev11

- Apply joint readout refinement to weak forms, integral and fractional equations, paired conditions, and stochastic moments. The optimizer differentiates the supplied row operators and retains the original weighted MSE. Sum contributions from repeated references to the same field or coefficient. [Readout API](docs/python.md#refine-a-fitted-models-readout)

## 0.9.4.dev10

- Add a readout optimizer that jointly refines the final dense layer and physical coefficients on fixed MSE residuals. It uses NeXDE's coordinate derivatives and retains the hidden layers. [Python and CLI](docs/python.md#refine-a-fitted-models-readout)

## 0.9.4.dev9

- Learn a shared preactivation scale or a scale per hidden layer of a dense PINN. Native coordinate derivatives include the learned scales, and checkpoint resume restores their optimizer state. [Adaptive activation options](docs/python.md#train-activation-scales)

## 0.9.4.dev8

- Apply the native CPU stencil to first and second coordinate derivatives of configurable activations. The periodic two-field PDE used 23.1% less fresh time on Apple CPU and 19.7% less on Linux CPU than dev7, with the same held-out accuracy. [Paired replay](benchmarks/experimental/cpu-activation-stencil/README.md)

## 0.9.4.dev7

- Synchronize the selected MLX device's default stream explicitly. Older supported MLX releases accept a stream argument, and the same call works on current Metal and CUDA MLX. [MLX stream API](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.synchronize.html)

## 0.9.4.dev6

- Select a shared or per-layer activation for dense, DeepONet and multi-fidelity models. Deep Galerkin adds separate gate, candidate and output choices. Fourier blocks and mesh message passing accept the same built-in names. [Activation API](docs/python.md#choose-network-activations)
- Differentiate the selected activations analytically through mixed partials and training. Save activation settings in checkpoints and expose them to Python, JSON, CLI and MCP. [Coupled periodic PDE](examples/activation_system.py)

## 0.9.4.dev5

- Share dense matrix products across collocation groups in eligible forward CUDA XLA Adam fits. Preserve sparse readouts and each group's derivative plan and loss weights. [Paired performance and accuracy records](benchmarks/experimental/grouped-xla/README.md)
- Use separate matrix products for CUDA XLA fits under deterministic or autotuning-disabled compiler settings. [Repeat verification](benchmarks/experimental/grouped-xla/README.md#installed-wheel-verification)

## 0.9.3

- Fuse the scalar output projection with the second-order tanh pullback for eligible large CPU collocation batches. This saves a hidden-width gradient allocation and preserves the existing parameter updates. [Matched CPU timings and accuracy](benchmarks/experimental/scalar-readout/README.md)

## 0.9.3.dev35

- Use full float32 matrix multiplication within the solver on MLX 0.32.5 and later. The scoped setting preserves the caller's MLX configuration. It fixes a CUDA line-search failure in the coupled heat example.

## 0.9.3.dev34

- Support both native representations of signed 32-bit mesh indices on Windows in row reductions, endpoint passes, and Taylor stencils. Test the native mesh kernels in the wheel workflow.

## 0.9.3.dev31

- Add seeded Hammersley and Sobol sampling, plus Chebyshev roots and extrema, through the public Python and JSON generator interfaces. Sobol uses the optional `qmc` extra. [Generator example](examples/collocation_generators.py)

## 0.9.3.dev27

- Add a measured two-field heat exchange tutorial for Python, JSON, and the CLI with independent error checks for each field.
- Show the paired speed differences and final losses for all seven released competitors in the README. Preserve the Metal and CUDA results from the [experimental L-BFGS replay](benchmarks/graph/optimizer-host/RESULTS.md).
- Update the logo and banner using the NextGenAI School palette. Add the native-wheel and source-distribution [release workflow](docs/releasing.md).

## 0.9.3.dev25

- Batch equal-size Taylor systems during mesh preparation. Neighbor selection, rank checks, and derivative weights still use the same stencil rules.
- Fit disconnected meshes in smaller Linux CPU blocks with globally normalized losses and a summed parameter gradient. Preserve complete meshes in each block. [Matched CPU and accelerator replay](benchmarks/graph/message-blocks/RESULTS.md)

## 0.9.3.dev24

- Fuse the sparse derivative and transpose passes for CPU mesh operators. The optional C++ extension walks the existing derivative stencils directly in float32 or float64 and avoids materializing edge-by-derivative arrays.
- Record the fresh and warm crossovers, memory and matched accuracy against compiled JAX, released PINA, and released PhysicsNeMo. [CPU mesh replay](benchmarks/graph/cpu-stencils/RESULTS.md)

## 0.9.3.dev23

- Reuse an exhausted stationary L-BFGS check across unchanged iterations of the same deterministic fit. Keep completed iteration counts, the accepted model and its reported loss, and the evaluations made by individual manual steps. [Beam and inverse replay](benchmarks/graph/STATIONARY_RESULTS.md)
- Publish the project as NeXDE under the MIT License. The installation, Python import, JSON CLI, and local MCP entry points use lowercase `nexde`.

## 0.9.3.dev22

- Reuse accepted loss and gradient evaluations across adjacent L-BFGS iterations and read line search statistics together on accelerators.
- Fuse endpoint gathers and reverse accumulation for mesh operators on CPU. Use segmented native Metal graph kernels for larger meshes.
- Compare the installed mesh solver on Apple CPU and Metal, Linux CPU, and NVIDIA CUDA against released PhysicsNeMo and PINA and compiled JAX and MLX. [Paired scores and losses](benchmarks/graph/SCORES.md)

## 0.9.3.dev19–dev21

- Correct mixed periodic-axis derivatives for Fourier operators and check interpolation and residuals on independent grids.
- Add physics-informed mesh operator models for unstructured triangles and tetrahedra, with JSON CLI and MCP integration.
- Accept unsigned mesh connectivity with the supported NumPy 1.26 minimum.

Earlier functionality and route coverage are recorded in the [feature matrix](docs/feature-matrix.md).
