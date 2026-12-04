# Exact CUDA blocks and univariate activations

Measure direct first- and fourth-order tanh chain rules, a shared compile with a fixed full-block loop and an exact partial loop, a packed Adam state, and the direct-activation and exact-block combination. No arm evaluates extra optimizer steps for a partial block. Use the dev49 wheel and its default CUDA compiler options. Every arm runs in a fresh process for each case and seed. Use the standard runner's independent field and common-loss checks at the full budget.

Freeze clamped beam and condition bundle at seeds 156139 and 156151 and the strict inverse diffusion guard at seed 80329. Compare dev49 and the default fused, shared fused vendor, and untuned shared fused vendor compiled JAX controls. Keep float32 and 1,500 observed full-batch Adam updates. Retain data, losses, timing, memory, and failures. Use the same advancement criteria as the scalar reductions screen. [Scoring rules](PLAN.md)
