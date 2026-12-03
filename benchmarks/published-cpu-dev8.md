# Seven-library benchmarks with NeXDE 0.9.4.dev8

Both PDEs ran on an Apple M3 Max CPU in float64 with one BLAS and OpenMP thread. Within a pair, the methods used the same collocation and condition points, tanh network and initial weights, 1,500 Adam updates, learning-rate schedule, and weighted residual objective. Each published library ran in a fresh process with its released dependencies. The NeuralPDE.jl adapter uses the library's symbolic solver and exact Enzyme derivatives. [Frozen protocol](nexde-protocol.md#frozen-direct-comparison) · [Locked Julia environment](neuralpde-env/Manifest.toml)

Fresh time includes process startup, preparation, compilation, training, and validation. Warm time sums fitting blocks after the first block. The target clock stops at the first independent validation checkpoint that passes the common error limit. The left value in each cell describes NeXDE. The right value describes the named comparator. Each time change is the median of the three same-seed changes. A positive percentage means NeXDE took longer.

All 42 fixed-budget and target-time pairs qualified. Median fresh time was lower for NeXDE in all 14 comparisons. Warm time was lower in 13 comparisons. TorchPhysics led warm fitting on the 4,096-point heat equation by 0.2%.

### 2D Poisson with 1,024 interior points

| Published library | Fresh s | Warm s | Target s | Fresh / warm change | Final common loss | Held-out L2 | Peak RSS MiB | Qualified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 1.715 / 9.147 | 1.556 / 3.141 | 0.628 / 7.004 | −81.2% / −50.5% | 0.0217546 / 0.0217605 | 1.540% / 1.541% | 67.6 / 526.2 | 3/3 |
| NeuroDiffEq 0.7.0 | 1.715 / 8.902 | 1.563 / 3.349 | 0.622 / 6.637 | −80.2% / −53.3% | 0.0217546 / 0.0217495 | 1.540% / 1.540% | 67.4 / 506.8 | 3/3 |
| PINA 0.3.2.post2611 | 1.755 / 5.339 | 1.576 / 3.652 | 0.668 / 2.784 | −67.1% / −57.2% | 0.0217546 / 0.0217495 | 1.540% / 1.540% | 67.5 / 436.2 | 3/3 |
| TorchPhysics 1.1.2 | 3.100 / 8.193 | 2.871 / 3.181 | 1.117 / 5.953 | −62.6% / −11.3% | 0.0217549 / 0.0217478 | 1.540% / 1.540% | 69.5 / 475.5 | 3/3 |
| PhysicsNeMo 2.3.0 | 1.758 / 4.632 | 1.580 / 3.059 | 0.661 / 2.454 | −62.0% / −48.4% | 0.0217546 / 0.0217536 | 1.540% / 1.540% | 67.2 / 364.8 | 3/3 |
| PINNx 0.0.4 | 1.723 / 9.439 | 1.568 / 1.968 | 0.649 / 8.052 | −81.8% / −20.4% | 0.0217546 / 0.0217547 | 1.540% / 1.540% | 67.5 / 693.7 | 3/3 |
| NeuralPDE.jl 7.5.0 | 1.727 / 100.432 | 1.562 / 11.709 | 0.653 / 92.221 | −98.3% / −86.7% | 0.0217546 / 0.0217579 | 1.540% / 1.541% | 67.1 / 2740.1 | 3/3 |

### 1D heat with 4,096 interior points

| Published library | Fresh s | Warm s | Target s | Fresh / warm change | Final common loss | Held-out L2 | Peak RSS MiB | Qualified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3.554 / 13.591 | 3.329 / 7.368 | 0.790 / 7.482 | −73.8% / −54.9% | 0.00423312 / 0.00423312 | 1.011% / 1.011% | 69.3 / 737.0 | 3/3 |
| NeuroDiffEq 0.7.0 | 3.560 / 13.731 | 3.340 / 8.007 | 0.747 / 7.120 | −74.2% / −58.3% | 0.00423312 / 0.00423311 | 1.011% / 1.011% | 69.1 / 666.9 | 3/3 |
| PINA 0.3.2.post2611 | 3.604 / 10.094 | 3.362 / 8.266 | 0.794 / 3.250 | −64.3% / −59.4% | 0.00423312 / 0.00423311 | 1.011% / 1.011% | 69.4 / 606.2 | 3/3 |
| TorchPhysics 1.1.2 | 7.836 / 12.545 | 7.447 / 7.435 | 1.673 / 6.336 | −37.6% / **+0.2%** | 0.00423311 / 0.00423312 | 1.011% / 1.011% | 71.3 / 519.0 | 3/3 |
| PhysicsNeMo 2.3.0 | 3.603 / 10.682 | 3.360 / 8.914 | 0.816 / 3.252 | −66.3% / −62.3% | 0.00423312 / 0.00423312 | 1.011% / 1.011% | 69.0 / 417.1 | 3/3 |
| PINNx 0.0.4 | 3.618 / 11.123 | 3.394 / 3.716 | 0.791 / 7.993 | −67.5% / −8.6% | 0.00423312 / 0.00423312 | 1.011% / 1.011% | 69.2 / 709.7 | 3/3 |
| NeuralPDE.jl 7.5.0 | 3.549 / 113.855 | 3.323 / 32.896 | 0.796 / 87.491 | −96.9% / −90.1% | 0.00423312 / 0.00423312 | 1.011% / 1.011% | 69.0 / 2685.4 | 3/3 |

## Reproduce

Install the corresponding NeXDE wheel and the comparator version shown in the table. The raw metadata records both Python versions, package versions, frozen source hashes, and the verified wheel hash. The TorchPhysics environment uses NumPy 1.26.4 in both arms. The other Python pairs use NumPy 2.4.6.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false

python benchmarks/compare_nexde.py --device cpu --library deepxde --wheel "$WHEEL" > deepxde.jsonl
python benchmarks/compare_neuralpde.py --julia julia --project benchmarks/neuralpde-env \
  --wheel "$WHEEL" > neuralpde.jsonl
```

Use the matching library key for each Python comparator. [DeepXDE](data/published-dev8/deepxde.jsonl) · [NeuroDiffEq](data/published-dev8/neurodiffeq.jsonl) · [PINA](data/published-dev8/pina.jsonl) · [TorchPhysics](data/published-dev8/torchphysics.jsonl) · [PhysicsNeMo](data/published-dev8/physicsnemo.jsonl) · [PINNx](data/published-dev8/pinnx.jsonl) · [NeuralPDE.jl](data/published-dev8/neuralpde.jsonl) · [Record checksums](data/published-dev8/SHA256SUMS)
