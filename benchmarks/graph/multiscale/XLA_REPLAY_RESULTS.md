# Multiscale mesh XLA replay at 600 updates

On the frozen 4,981-vertex mesh example, NeXDE 0.9.4.dev55 used 20.2% to 26.7% less fresh time than compiled JAX across Apple CPU, Linux CPU, and NVIDIA CUDA. Warm fitting improved by 26.5% on Apple CPU and 24.4% on Linux CPU. CUDA warm fitting improved by 6.5%, below the 15% target. [Frozen plan](XLA_REPLAY_PLAN.md)

All 27 runs completed 600 observed full-batch Adam updates. All 18 same-seed comparisons passed the initial-gradient, final-loss, and independent held-out accuracy gates. The largest relative final-loss difference was 0.000035%. Every arm first reached the common field-error target at update 120 and continued to 600. [Apple CPU raw runs](xla-apple-cpu.jsonl) · [Linux CPU raw runs](xla-linux-cpu.jsonl) · [NVIDIA CUDA raw runs](xla-nvidia-cuda.jsonl)

XLA now loads prepared geometry and prescribed-field derivatives from the host. The CPU path keeps complete meshes together and caps the number of graph batches inside each compiled program. CUDA can sum rows from bounded padded gathers and compose the first edge projections before applying them to the whole graph. Both still train the same model and objective. CUDA’s peak device allocation was 154.2 MiB, versus 148.8 MiB for compiled JAX.

## Time, final loss, and memory

Each cell is a median across the three seeds. Fresh time includes startup, setup, compilation, fit, and validation. Warm time counts the synchronized fit blocks after the first. Target time includes every phase through the first qualifying validation checkpoint. A dash indicates that the runtime did not report a device allocation counter.

| Device | Arm | Fresh s | Warm s | Target s | Final loss | Held-out L2 | Host / device MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Apple CPU XLA | dev55 | 4.308 | 2.725 | 1.975 | 0.0018681836 | 9.959% | 444.3 / — |
| Apple CPU XLA | dev54 | 6.017 | 3.929 | 2.693 | 0.0018681836 | 9.959% | 475.1 / — |
| Apple CPU XLA | Compiled JAX | 5.866 | 3.686 | 2.722 | 0.0018681836 | 9.959% | 534.4 / — |
| Linux CPU XLA | dev55 | 6.627 | 3.708 | 3.487 | 0.0018681836 | 9.959% | 1029.1 / — |
| Linux CPU XLA | dev54 | 8.778 | 4.995 | 4.530 | 0.0018681836 | 9.959% | 1056.0 / — |
| Linux CPU XLA | Compiled JAX | 8.896 | 4.914 | 4.755 | 0.0018681836 | 9.959% | 1062.0 / — |
| NVIDIA CUDA XLA | dev55 | 5.790 | 0.161 | 5.650 | 0.0018681842 | 9.959% | 1607.1 / 154.2 |
| NVIDIA CUDA XLA | dev54 | 6.707 | 0.183 | 6.549 | 0.0018681841 | 9.959% | 1646.1 / 150.2 |
| NVIDIA CUDA XLA | Compiled JAX | 7.290 | 0.172 | 7.140 | 0.0018681840 | 9.959% | 1595.5 / 148.8 |

## Same-seed comparisons

Savings are one minus the median paired time ratio. The final column gives the largest absolute relative final-loss difference across the seeds.

| Device | Reference | Qualified pairs | Fresh time saved | Warm time saved | Target time saved | Max loss difference |
|---|---|---:|---:|---:|---:|---:|
| Apple CPU XLA | dev54 | 3/3 | 28.6% | 30.7% | 26.5% | 2.11e-13% |
| Apple CPU XLA | Compiled JAX | 3/3 | 26.7% | 26.5% | 27.3% | 1.33e-13% |
| Linux CPU XLA | dev54 | 3/3 | 23.9% | 25.8% | 23.2% | 1.33e-13% |
| Linux CPU XLA | Compiled JAX | 3/3 | 25.2% | 24.4% | 26.6% | 4.44e-14% |
| NVIDIA CUDA XLA | dev54 | 3/3 | 13.7% | 12.7% | 13.7% | 0.000012% |
| NVIDIA CUDA XLA | Compiled JAX | 3/3 | 20.2% | 6.5% | 20.5% | 0.000035% |

## Reproduce and verify

Install the candidate and reference wheels in separate Python environments with the same JAX and NumPy versions. The replay checks the installed wheel files before starting. The systems used an Apple M3 Max, an Intel Xeon w7-2475X, and one NVIDIA RTX PRO 5000 Blackwell. The raw records include build hashes, runtime versions, and the hardware available to the process.

```sh
python benchmarks/graph/multiscale/replay_xla.py --device cpu \
  --wheel "$WHEEL" --reference-python "$REFERENCE_PYTHON" --reference-wheel "$REFERENCE_WHEEL"
CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" python benchmarks/graph/multiscale/replay_xla.py --device cuda \
  --wheel "$WHEEL" --reference-python "$REFERENCE_PYTHON" --reference-wheel "$REFERENCE_WHEEL"
```

Installed checks passed in 18 multiscale configurations and four single-scale XLA configurations. They cover triangle and tetrahedron derivatives, a separate analytic solution, checkpoint migration, and the shared Python, CLI, and MCP contract. Two process workers returned the exact serial predictions for both checked seeds on Linux CPU XLA and CUDA XLA. [Installed verification](xla-installed.json) · [Original multiscale results](RESULTS.md)
