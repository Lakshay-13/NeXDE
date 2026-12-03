# CUDA inverse coefficient gradient experiment

The experimental 0.9.3.dev33 wheel carried pairwise rounding corrections when reducing scalar coefficient gradients on CUDA MLX. It recovered the exact float32 result of 518 on a cancellation probe where the ordinary reduction returned 130. The experiment applies TwoSum corrections in a reduction tree. [TwoSum source](https://epubs.siam.org/doi/10.1137/030601818) · [Candidate patch](compensation.patch)

The installed CUDA runs used the frozen inverse-diffusion and inverse-field workloads, the full 1,500-update Adam schedule, and float32. Trials used development seeds 90517, 90539, and 90551. The paired time ratios give the candidate divided by the listed reference. [Raw trials and accuracy checks](cuda.jsonl)

| Workload | Qualified against MLX AD | Fresh / release | Warm fit / release | Fresh / MLX AD | Warm fit / MLX AD | Largest coefficient-error change |
|---|---:|---:|---:|---:|---:|---:|
| Inverse diffusion | 3/3 | 1.1837 | 1.2725 | 0.9145 | 0.8775 | 0.060 ppm |
| Inverse field | 3/3 | 1.1606 | 1.1707 | 0.7613 | 0.6799 | 0 ppm |

The release and candidate qualified against MLX AD on all six development pairs. Coefficient recovery was effectively unchanged, while candidate fresh time rose by 16–18% compared with the released native route. The released reduction remains in use. The fixed-budget coefficient miss on the strict scored CUDA inverse seed remains open. [Strict scored replay](../published-cpu-dev27.md#strict-cuda-inverse-case)

Apply the patch to `v0.9.3.dev31` and build and install the candidate wheel. Then run the development comparison using both installed environments. The source archive, exact CUDA wheel, and direct sum check are retained locally under `benchmarks/results/nexde-093dev33-development`.

```sh
python benchmarks/inverse-compensation/probe_inverse_wheels.py \
  benchmarks/compare_nexde.py \
  "$RELEASE_PYTHON" "$RELEASE_WHEEL" "$CANDIDATE_PYTHON" "$CANDIDATE_WHEEL"
```
