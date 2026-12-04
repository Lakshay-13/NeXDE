# Narrow matrix products and guarded CUDA scheduling

The CUDA heat trace recorded two specialized small-output cuBLAS calls with six thread blocks per launch. Test combining the coordinate-weight, bias and derivative reductions. Replace narrow coordinate and scalar-readout products with exact broadcast reductions in the existing grouped jet path. Both changes keep the same derivative planes and Adam update.

Confirm the two previously observed benefits with stricter structural guards. The operator contraction applies only to a fixed second-order scalar equation without drift, with the same existing size and sparsity checks. A fixed masked scan applies only to a small scalar value-only group that uses pointwise quadrature. Each keeps the existing route for heat, beam, bundle and inverse fits when its own guard fails.

Use seeds 155009 and 155017 on the four large Poisson and heat cases, Caputo, clamped beam and the condition bundle, plus inverse diffusion at seed 80329. Each process keeps the same frozen data, model, float32 precision, and 1,500 observed updates. Compiled JAX default and the two shared vendor routes remain in the control pool. Score fresh, warm and target clocks independently.

An active route must qualify on every same-seed loss and accuracy check, use at least 8% less warm time versus dev46 across its active pairs at the median, and add no more than 3% fresh time. Check guards and report all misses. A full device claim still requires the 39-pair installed replay. [Equal-update rules](../../equal-updates.md)
