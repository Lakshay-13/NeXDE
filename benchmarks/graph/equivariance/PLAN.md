# Rotation-equivariant mesh comparison

Fit the manufactured coupled screened systems in the 2D and 3D examples. Use the same meshes, weights, model width, hierarchy, initial seed, and precision on each pair. Each fit uses 1,500 full-batch Adam updates. Train on the original mesh frames and evaluate pressure and velocity on rotated, translated meshes with unseen field coefficients and mesh sizes. [Analytic systems](../../../examples/equivariant_mesh.py)

Compare NeXDE's explicit parameter adjoint with compiled JAX autodiff on Apple CPU and NVIDIA CUDA, and with compiled MLX autodiff on Apple Metal. Both arms differentiate the same forward model and weighted residual objective and run the same optimizer. The comparison isolates gradient execution inside the rotation-equivariant workflow.

A pair qualifies when both arms complete every update, match the initial loss and parameter gradient, retain the expected frame symmetry, and reach the 10% relative field-error target on the independent meshes. Apply the common paired field and final-loss allowances. Fresh time includes setup, compilation, fitting, and independent checks. Warm time sums synchronized fit blocks after the first. Record both clocks, time to target, loss, field and symmetry errors, and memory on every arm.
