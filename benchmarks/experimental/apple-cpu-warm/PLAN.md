# Apple CPU warm-path screen

Use the installed dev42 wheel, Accelerate-linked NumPy, and one CPU thread on Apple M3 Max. At development seed 146131, run 1,500 observed float64 Adam updates on 1D Poisson, inverse diffusion, Caputo, the condition bundle, the spherical shell, the inverse field, and the index-one DAE. Hold the data, initialized network, schedule, and independent checks fixed.

Compare the native path with a lower fusion threshold for the existing coordinate and scalar-readout kernels. Compare the installed CPU-XLA path with a fixed full Adam block and a two-way unrolled full block. The external controls are compiled JAX with coordinate JVP or analytic coordinate jets. Retain the same-update final-loss, field and coefficient checks for each pair. A separate full representative run is required for the device gate. [Representative protocol](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)
