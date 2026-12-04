# CUDA mesh loss evaluation replay

Replay the fixed [temporal mesh plan](PLAN.md) on NVIDIA CUDA XLA using NeXDE 0.9.4.dev57 and 0.9.4.dev58. Compare both installed wheels across the six case and seed pairs. Use the same compiled Adam update budget and the same independent accuracy, frame, gradient, and final-loss gates. Include two compiled JAX autodiff controls that use either the existing Adam executable or a separate compiled value function to evaluate the final objective.

Run each arm in a fresh process on one assigned GPU. Charge startup, compilation, fitting, and independent validation. Measure warm updates after the first 50 and record peak memory for every arm. Record both controls and select the faster qualified control separately for each clock.

Measure the same problem through `mesh_operator_solver(...).fit(...)` for both installed wheels. Record startup through validation and peak memory. Confirm optimizer state and compilation reuse in a separate untimed test. The public fit checks the observed 1,500 updates, initial and final common loss, and independent field accuracies. Throughput inside the public fit is reported as fit time because this clock can include work from the first block.
