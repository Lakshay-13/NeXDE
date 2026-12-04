# CUDA XLA fresh-run protocol

Use the installed 0.9.4.dev39 Linux wheel on the selected NVIDIA RTX PRO 5000 Blackwell. Run one process at a time with independent process starts, the driver compilation cache disabled, and JAX's persistent cache disabled. Record full process wall time, time through final validation, synchronized warm fitting, time to the independent target, peak host and device memory, optimizer counts, common loss, and independent held-out field and coefficient errors. Every timed pair uses the same model, initial parameters, points, schedule, and full float32 arithmetic for exactly 1,500 observed Adam updates. [Frozen workload definitions](../../target_suite.json) · [Pair scoring rules](../../equal-updates.md)

## Diagnose fresh-run phases

At seed 113089, trace the first setup, objective inspection, fit block, and prediction on 1D Poisson, 4,096-point heat, the clamped beam, and the Caputo ODE. Record XLA compile logs and isolate timings by phase. Use the normal dev39 configuration and the diagnostic no-Triton GEMM configuration with the same installed package. Keep phase traces separate from performance scores.

## Development and confirmation

Use the four traced workloads at a new seed, 113093, for the pilot. Compare the unmodified dev39 and dev40 wheels, then test dev40 with autotuning disabled, with vendor GEMMs, with vendor GEMMs and no autotuning, and with vendor GEMMs and autotuning limited to training. Independent controls include the original default and shared untuned JAX, and compiled value prediction with default, untuned shared, or vendor shared JAX. Use only the CUDA device.

A subsequent development screen uses both seeds 113099 and 113111 for the eight cases in the dev39 comparison, with seed 80329 in place of 113099 for inverse diffusion. Retain both installed wheels and independent controls. Carry up to two additional compiler policies based on the pilot, choosing the fastest fresh and warm by paired median among policies that match all four final loss and accuracy checks. The vendor GEMM policy placed first for both clocks among the additional policies and advances as the only extra candidate. Include two more independent JAX controls with fused prediction for vendor GEMMs, one using the static Adam loop and one using shared inspection without autotuning. Record losses and all failed qualification checks. [Prior dev39 size-guard comparison](../cuda-xla-affine/README.md#installed-dev39-with-the-size-cutoff)

An installed candidate that advances the fresh and warm tradeoff can proceed to the full 13-case, three-seed replay. Use the prior independent JAX, PINNx, and compiled MLX controls and carry forward the faster eligible compiler configurations from development. Apply the existing one-sided 95% confidence gate separately on each counted clock. Every paired loss and independent accuracy check must qualify for a full-suite pass. [Full suite plan](../../nexde-protocol.md#representative-fixed-budget-and-time-to-target-suite)

## Shared optimizer compilation

At seed 113137, use the four original profiling workloads to compare the tuned vendor GEMM policy with two changes that can cut work before the timed updates. Reuse a captured exact-count executable for gradient inspection and training, initialize immutable Adam moments on the host, and test the two changes together. Include the standard and vendor JAX warm controls and the shared JAX vendor fresh controls. Capture exact update counts and retain all final loss and accuracy misses. Run after the development replay on the same GPU.

## Scoped installed preview

Verify the packaged policy on the eight development workloads at a held-out seed from the representative plan, 80317. Retain the inverse-diffusion challenge seed 80329. Compare the new wheel's normal CUDA XLA route with installed dev39, independent default or vendor JAX compilation, shared JAX inspection, PINNx and compiled MLX jet AD. Report which workloads use the captured optimizer, and keep the per-case loss, error, and warm and fresh measurements. The eight-workload verification is separate from the 13-case, three-seed performance gate.
