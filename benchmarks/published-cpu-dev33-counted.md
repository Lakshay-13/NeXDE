# NeXDE dev33 against seven released PINN libraries

The Apple M3 Max replay used seed 80317 on each PDE. Both solvers completed exactly 1,500 recorded Adam updates within each of the 14 pairs. They shared float64 precision, initial weights, model architecture, points, residual weighting, and learning-rate schedule. The common loss is measured after update 1,500, and a separate grid checks the field against the reference. Fresh time includes whole-process startup and validation. Warm time sums synchronized fit blocks after the first block. [Protocol](nexde-protocol.md#frozen-direct-comparison) · [Raw trials, precision, runtime versions, and wheel SHA-256](data/published-dev33-counted/)

All 14 pairs passed the loss and accuracy gates. NeXDE used less fresh time in all 14 pairs and less warm time in 13 of them. On the larger heat problem, NeXDE took 6.995 s warm and TorchPhysics took 6.803 s. The largest absolute same-seed final loss difference was 0.198%. Each time, loss, and error column lists NeXDE first. The earlier comparison over all three seeds is available alongside this replay. [Three-seed comparison](published-cpu-dev8.md) · [Earlier counted replay](published-cpu-dev28.md)

## 2D Poisson with 1,024 interior points

| Published library | Fresh s | Warm s | Fresh / warm change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 1.555 / 8.066 | 1.414 / 2.945 | −80.7% / −52.0% | 0.0230307236 / 0.0230426459 | 1.552% / 1.553% |
| NeuroDiffEq 0.7.0 | 1.547 / 7.366 | 1.407 / 3.143 | −79.0% / −55.2% | 0.0230307236 / 0.0230763458 | 1.552% / 1.555% |
| PINA 0.3.2.post2611 | 1.595 / 5.798 | 1.432 / 3.389 | −72.5% / −57.7% | 0.0230307236 / 0.0230763458 | 1.552% / 1.555% |
| TorchPhysics 1.1.2 | 2.852 / 9.012 | 2.642 / 2.949 | −68.4% / −10.4% | 0.0230148763 / 0.0230195358 | 1.551% / 1.551% |
| PhysicsNeMo 2.3.0 | 1.638 / 4.993 | 1.474 / 2.874 | −67.2% / −48.7% | 0.0230307236 / 0.0230188438 | 1.552% / 1.551% |
| PINNx 0.0.4 | 1.541 / 6.602 | 1.401 / 1.906 | −76.7% / −26.5% | 0.0230307236 / 0.0230625102 | 1.552% / 1.554% |
| NeuralPDE.jl 7.5.0 | 1.545 / 97.121 | 1.403 / 11.107 | −98.4% / −87.4% | 0.0230307236 / 0.0230345677 | 1.552% / 1.552% |

## 1D heat with 4,096 interior points

| Published library | Fresh s | Warm s | Fresh / warm change | Final common loss | Held-out L2 |
|---|---:|---:|---:|---:|---:|
| DeepXDE 1.15.1 | 3.139 / 11.587 | 2.935 / 6.801 | −72.9% / −56.8% | 0.00451860935 / 0.00451860918 | 1.200% / 1.200% |
| NeuroDiffEq 0.7.0 | 3.146 / 11.879 | 2.948 / 7.565 | −73.5% / −61.0% | 0.00451860935 / 0.00451861052 | 1.200% / 1.200% |
| PINA 0.3.2.post2611 | 3.164 / 9.157 | 2.946 / 7.563 | −65.4% / −61.0% | 0.00451860935 / 0.00451861052 | 1.200% / 1.200% |
| TorchPhysics 1.1.2 | 7.364 / 11.373 | 6.995 / 6.803 | −35.2% / **+2.8%** | 0.00451860734 / 0.00451861032 | 1.200% / 1.200% |
| PhysicsNeMo 2.3.0 | 3.166 / 9.596 | 2.949 / 8.062 | −67.0% / −63.4% | 0.00451860935 / 0.00451860803 | 1.200% / 1.200% |
| PINNx 0.0.4 | 3.148 / 8.127 | 2.950 / 3.468 | −61.3% / −14.9% | 0.00451860935 / 0.00451860897 | 1.200% / 1.200% |
| NeuralPDE.jl 7.5.0 | 3.146 / 105.016 | 2.932 / 31.962 | −97.0% / −90.8% | 0.00451860935 / 0.00451860877 | 1.200% / 1.200% |

## Reproduce

Install the listed comparator and the pinned wheel and runtime versions from each raw record. Use the Python 3.13 NeXDE wheel for DeepXDE, NeuroDiffEq, PINNx, and NeuralPDE. The PINA, TorchPhysics, and PhysicsNeMo environments use a Python 3.11 wheel built from the same source distribution. Both arms in the TorchPhysics comparison use NumPy 1.26.4. NeuralPDE uses the locked Julia environment and charges Julia startup, symbolic lowering, and Enzyme compilation. Use the same seed and select each Python comparator in turn. [Input and software versions](data/published-dev33-counted/) · [Julia lockfile](neuralpde-env/Manifest.toml)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false
python benchmarks/compare_nexde.py --device cpu --seed 80317 --library deepxde --wheel "$WHEEL"
python benchmarks/compare_neuralpde.py --julia julia --project benchmarks/neuralpde-env \
  --seed 80317 --wheel "$WHEEL"
python benchmarks/summarize_nexde.py --markdown benchmarks/data/published-dev33-counted/*.jsonl
```
