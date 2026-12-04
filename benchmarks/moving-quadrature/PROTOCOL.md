# Moving-domain quadrature replay

Run the installed dev29 wheel and a dev28 control in matching Python and array-runtime environments. Use seeds 111101, 111109, and 111119, a common 40-iteration L-BFGS budget, and fresh processes in rotated order. Measure Apple CPU and CPU-XLA in float64 and Metal in float32. The target clock checks field error every five iterations. Charge process and runtime startup, node generation, all fit and refinement work, synchronization, and the independent final validation. Count each observed optimizer invocation and record the number of accepted line-search steps separately. Sum all synchronized optimizer iteration time for the equal-budget optimizer clock. For the steady clock, exclude the first synchronized iteration after each objective bind and divide by the number of intervals timed. Retain the first replay with cumulative warm timing as a diagnostic.

Use two analytic workloads. The heat equation on an expanding interval has exact moving boundaries and an independent initial section. The volume projection has a localized Gaussian in time and a spatially linear prefactor. Its independent solution comes from the weighted normal equations with the exact volume Jacobian. A separate time/space rule checks both fitted fields and their final common objectives.

The fixed controls use compact and fine tensor rules. The manual-fine control constructs the same fine nodes and Jacobian weights independently and passes them as a point cloud to the old wheel. The adaptive arm starts from the compact rule, refines every ten iterations, and keeps the same model, initial parameters, equations and residual normalization. Time-to-target uses the same optimizers and permits the first eligible early stop. A fixed-work pair must complete all 40 observed iterations, meet the independent field and loss limits, and finish with common loss at most the control loss plus the larger of 5% or an absolute floor of `1e-12` in float64 and `1e-8` in float32. Preserve failed pairs, peak memory, node counts, and time and loss for every control.

| Workload | Compact orders in time and space | Fine orders | Independent relative L2 limit | Independent loss limit |
|---|---|---|---:|---|
| Expanding heat interval | 10 × 9 | 72 × 48 | 0.0002 | `1e-7` |
| Narrow time forcing | 24 × 5 | 97 × 4 | 0.008 | Normal-equation minimum plus `1e-6` |

The moving-domain condition concept appears in TorchPhysics, and NeuralPDE documents quadrature-based training. This replay uses deterministic, weighted fixed rules as controls on the same physical measure. [TorchPhysics tutorials](https://torchphysics.ai/tutorial) · [NeuralPDE training strategies](https://docs.sciml.ai/NeuralPDE/stable/manual/training_strategies/)
