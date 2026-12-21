# NeXDE 0.14 tensor graphs and startup

We compare the value and all input gradients of the same function on the same float64 arrays. The [tensor protocol](../tensor-protocol.md) and [existing controls](../autodiff-protocol.md) specify the objectives, seeds, timing and tolerances. Both hosts were shared. These are measurements on specific machines, with one CPU thread per workload. They are unsuitable for predicting a fixed speedup on other systems.

**Reading the tables.** NeXDE uses `compile_value_and_grad` for the reusable CPU graph. Each comparison is the median of three paired time ratios, baseline divided by NeXDE. Values below one favor the baseline. Timings include the first evaluation for seed 7, with tracing or compilation, and the median warm evaluation across seeds 7, 19 and 41. Imports and common input generation are outside these timings. Inductor starts with an empty cache per script and can reuse compilation across seeds. Every tensor trial measures nine blocks of 50 calls following three warmups. Max Δ is the largest absolute discrepancy across every implementation and seed against direct eager PyTorch.

The existing PINN control uses 80 Adam steps with the same initial weights and extra data penalty on both sides. Its warm time is a second 80-step block. The original 257-point evaluation grid includes all training sites at 128 rows and none at 1,024 or 4,096 rows. We report its grid RMSE and a [disjoint replay](#disjoint-evaluation) separately. CPU-XLA startup measures another workload, Poisson, end to end. It includes startup, imports, 80 Adam steps, validation and interpreter exit in a fresh process with the same seed. The prepared run uses the cache from a separate one-step fit. This moves work earlier. It adds cost if the environment is prepared for a single fit and then discarded. The 80-step run tests startup and numerical agreement and does not reach the example's 0.02 accuracy target.

**Why the results differ.** The graph evaluator shares identical operations, releases temporary slots after their final read and reuses a fixed program on later calls. It still dispatches array operations separately. CPU softmax uses a native row reduction and a fused terminal gradient. Small fixed powers avoid general exponentiation. Contiguous arrays can use Accelerate on Apple silicon or the system vector sine and cosine functions on compatible glibc x86-64 hosts. Inductor can fuse more operations into one generated kernel. On the Xeon it wins the two nonlinear and two repeated-expression comparisons. For one call, creating a graph can cost more than direct eager execution.

In a separate diagnostic run we enabled `JAX_LOG_COMPILES=1 JAX_EXPLAIN_CACHE_MISSES=1` on a fresh 80-step call after priming. The Apple CPU reused 72 entries and the NVIDIA RTX PRO 5000 reused 74. Both logs showed a hit for the training block and zero persistent cache misses. This checks reuse on CUDA without estimating a speed ratio. [Cache hits and validation](cache-check.json)

### Reproduce

Install the tagged package with `torch` and `xla` extras. Use a recent CPU PyTorch build with an available Inductor compiler. For device checks add the matching device extras and `pytest`. From the checkout root on a POSIX host run the following commands with the installed interpreter.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" python benchmarks/tensor_ops.py tensors.json
TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" python benchmarks/autodiff.py control.json
python benchmarks/startup.py startup.json
python benchmarks/tensor_devices.py cpu-xla metal mps
# On the NVIDIA host, use cpu-xla cuda cuda-xla cuda-mlx instead.
python benchmarks/tensor-014/report.py
```

[Apple tensors](mac-tensors.json) · [Linux tensors](linux-tensors.json) · [Apple CPU controls](control.json) · [Apple startup](mac-startup.json) · [Linux startup](linux-startup.json) · [Apple devices](mac-devices.json) · [NVIDIA devices](linux-devices.json) · [Candidate wheel and source hashes](builds.json) · [Development runs](development/README.md)
