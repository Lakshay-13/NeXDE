# CUDA readout QR with cuSOLVER

This development experiment replaces the portable Householder loop inside NeXDE's readout optimizer with cuSOLVER QR and reflector application followed by a cuBLAS triangular solve. Both paths solve the same augmented damped least-squares problem in float32. The prototype uses the fitting stream and its CUDA buffers. The NeXDE wheel, residuals, sampling, and acceptance rule are the same in both arms. [CUDA linear algebra API](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-geqrf) · [MLX extension API](https://ml-explore.github.io/mlx/build/html/dev/extensions.html)

The independent float64 least-squares check passed for all six matrix shapes, including an underdetermined Jacobian, nearly dependent columns, and damping as small as `1e-12`. The candidate's augmented residual norm was within 0.0004% of the reference in every case. Median synchronized warm solve times were 5.0× to 10.1× faster than the installed QR path. The CUDA array inputs were already prepared for the isolated solve timings. [Numerical driver](cuda_qr_probe.py) · [Raw numerical records](../../data/cuda-cusolver-dev17/probe.jsonl)

## Paired fits

The NVIDIA RTX PRO 5000 Blackwell ran 60 fresh processes with the installed NeXDE 0.9.4.dev17 Linux wheel, MLX 0.32.5, and three development seeds. Every fit used 20 readout updates. The Adam prefix is shown below. All 30 pairs passed the initial and final numerical checks and reached the absolute held-out target in both arms. Each row gives the median of three candidate-to-portable time ratios and the median final common training loss for each arm.

| Workload | Adam prefix | Fresh ratio | Warm ratio | Target ratio | Final loss cuSOLVER / portable |
|---|---:|---:|---:|---:|---:|
| Inverse diffusion | 200 | 1.013 | 0.568 | 1.012 | 1.15e−8 / 1.20e−8 |
| Inverse field | 0 | 0.923 | 0.196 | 0.923 | 3.13e−13 / 2.86e−13 |
| Inverse field | 200 | 0.996 | 0.466 | 0.996 | 6.39e−13 / 7.51e−13 |
| Condition bundle | 0 | 0.994 | 0.234 | 0.993 | 5.44e−7 / 5.44e−7 |
| Condition bundle | 200 | 0.996 | 0.509 | 0.996 | 5.14e−7 / 5.14e−7 |
| Index-1 DAE | 0 | 0.859 | 0.161 | 0.859 | 4.74e−7 / 4.74e−7 |
| Index-1 DAE | 200 | 0.929 | 0.388 | 0.928 | 4.46e−13 / 4.47e−13 |
| Damped oscillator | 200 | 0.905 | 0.392 | 0.918 | 3.22e−11 / 3.01e−11 |
| Clamped beam | 200 | 0.976 | 0.514 | 0.975 | 7.94e−15 / 7.86e−15 |
| Caputo | 200 | 1.076 | 0.524 | 1.021 | 2.82e−15 / 3.07e−15 |

Median paired ratios were 0.981 fresh, 0.415 warm, and 0.989 to the held-out target. The target ratio missed the predeclared development limit of 0.95. Median first-readout time, including optimizer and vendor setup, rose from 161 ms to 226 ms. The subsequent 19 readout updates took 146 ms with the installed solver and 25 ms with cuSOLVER. Fresh timing includes process startup, preparation, compilation, fitting, synchronization, and final validation. Warm timing excludes the first Adam block if present and the first readout update.

Median host RSS was 1,470 MiB with the prototype and 1,203 MiB with the installed solver. The MLX allocator peaks were 11.3 and 18.7 MiB, respectively. That device statistic excludes vendor allocations made outside MLX. Other processes were present on the selected GPU. The run alternated arm order across cases, seeds, and prefixes. These timings compare two implementations of the same NeXDE schedule. The frozen competitor score remains the dev12 replay. [Trial driver](cuda_qr_screen.py) · [Raw fits and memory](../../data/cuda-cusolver-dev17/screen.jsonl) · [Frozen competitor replay](../../representative-dev12.md#suite-results)

The original prototype attempted to add the captured vendor calls to MLX's CUDA graph. The driver rejected the child graph with `cudaGraphAddChildGraphNode: operation not supported`. The timed version flushes the producer graph, enqueues the vendor calls on the same CUDA stream, and synchronizes before releasing its temporary buffers.

## Reproduce

Use the installed dev17 Linux wheel, MLX CUDA 13 version 0.32.5, a compatible NVIDIA driver, the CUDA 13 toolkit, and the matching Python C headers. The measured Linux wheel SHA-256 is `65bf6923de4ebd806e804760867382fb7fbbe9ae494e96c5db598731ae6dc036`. The independent check uses NumPy 2.4.6. The raw probe omits the GPU UUID and PCI bus ID. The remaining metadata identifies the model, compute capability, and runtime. [Raw data hashes](../../data/cuda-cusolver-dev17/SHA256SUMS) · [Experiment source hashes](SHA256SUMS)

```sh
bench_dir="$PWD/benchmarks"
trial_dir=$(mktemp -d)
cp "$bench_dir"/experimental/cuda-readout-qr/{build_qr.sh,cuda_qr.cpp,cuda_qr_probe.py,cuda_qr_screen.py} "$trial_dir/"
cd "$trial_dir"
python -m pip install --no-deps --target builddeps nanobind==3.1.0
curl -fsSL https://codeload.github.com/fmtlib/fmt/tar.gz/refs/tags/12.1.0 | tar -xz
export CUDA_HOME=/usr/local/cuda-13.0
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0 CUDA_CACHE_DISABLE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash build_qr.sh "$(command -v python)"
python cuda_qr_probe.py > probe.jsonl
PYTHONPATH="$bench_dir" python cuda_qr_screen.py --wheel "$WHEEL" > screen.jsonl
```
