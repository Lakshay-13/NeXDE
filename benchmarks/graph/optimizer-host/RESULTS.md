# Host-side L-BFGS accelerator experiment

The experimental 0.9.3.dev26 wheels moved small L-BFGS vector updates to the host after the line search had read the device loss and gradient. The mesh forward and reverse passes ran on the requested devices. All 72 trial processes finished. [Frozen protocol](PROTOCOL.md) · [Per-seed scores and raw runs](SCORES.md)

| Device | Qualified pairs | Paired median fresh ratio | Paired median warm fit ratio | Paired median time to target ratio |
|---|---:|---:|---:|---:|
| Apple Metal | 6/6 | 2.196 | 1.144 | 2.768 |
| NVIDIA CUDA | 5/6 | 1.061 | 1.155 | 1.037 |

On Metal, several processes spent an extra second or more in setup and first validation across both the native and MLX controls. The variation remains in the full fresh and target clocks. On CUDA, the 1,670-vertex run at seed 61739 missed the paired accuracy gate. Both devices missed the 15% fresh-time gate and the experiment did not advance to the release.

Apply the [experimental patch](optimizer.patch) to `v0.9.3.dev25` to reconstruct the candidate solver and run the original graph driver with the [same cases and seeds](suite.json). The full verification archive, experimental wheels, and unredacted logs are retained in the local `benchmarks/results/nexde-093dev26-development` directory. The public data remove host strings and process diagnostics.

| Artifact | SHA-256 |
|---|---|
| Experimental source archive | `ebb6ad3104ea8d9e8645b724ce31c1a98beb0149df69b8845c7cf8323ddca090` |
| macOS arm64 CPython 3.13 wheel | `8ecf770bd774c0e65565e4f23a807c0f35882664fb37b75542bb88d0e96d82fc` |
| Linux x86-64 CPython 3.12 wheel | `a88914739bd2d081c23220f547d85d26b7e5a98e77571d109c7e1eb34e45baee` |
