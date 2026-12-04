# Apple CPU dense-product protocol

Compare the installed dev41 reference and dev42 preview on the same Apple M3 Max, Python 3.11 interpreter, and published NumPy 1.26.4 and 2.4.6 wheels. Use one CPU thread. Record the NumPy BLAS provider and the installed wheel hashes. Keep the same 1,500 observed Adam updates, float64 data, initialization, collocation and holdout points, learning-rate schedule, and optimizer tolerances within a pair. Use the original loss and independent accuracy gates. [Common protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

The screening cases are 1D Poisson, 4,096-point heat, 8,192-point 2D Poisson, inverse diffusion, the clamped beam, the condition bundle, the spherical shell, and index-one DAE. Run each at seed 146099, initially alternating build order and developer-independent workloads. Track fit and validation times separately. The pinned TorchPhysics body-to-body replay uses its original two tasks and seed 80317 with NumPy 1.26.4.

Diagnostic GEMM products are measured separately with identical shape, dtype, and input layout. Include forward, hidden adjoint, parameter-gradient, scalar readout, and coordinate products validated against NumPy. These microbenchmarks identify which operator is responsible for the wheel-level gap. They do not substitute for complete timed fits.
