# Installed thin CUDA-XLA dispatch

The installed dev52 screen qualified every pair on the 6,144-row workload. Its rowwise arm cut warm time by 15.5% and fresh time by 8.6% relative to the Cartesian arm. It also used less device memory. Both explicit reductions retained the held-out accuracy, and the rowwise arm finished sooner.

On CUDA XLA, select the rowwise contraction for float32 scalar multi-branch networks of rank at most four. Confirm the change through the installed dev53 wheel in repeated fresh processes. Pair its default training path with the installed dev52 default and the compiled JAX control on the same three seeds. Reuse the original fixed-budget loss and held-out gates, optimizer settings, and clock definitions. Require all three pairs against each reference to qualify and at least 10% lower warm time against dev52. Keep the new speed and loss measurements from both comparisons.
