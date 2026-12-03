# Bayesian inverse ODE against NeuralPDE

NeXDE 0.9.4.dev17 and NeuralPDE 7.5.0 inferred the coefficient in `u'=k` from the same five noisy observations on an Apple M3 Max CPU. Both fit `u(t)=0.8+t(at+b)` with an exact initial value, equal normal priors, and the same ten physics rows. The Gaussian posterior for `a`, `b`, and `k` can be computed exactly. [Case and priors](matched.json) · [NeuralPDE 7.5.0 solver API](https://github.com/SciML/NeuralPDE.jl/blob/v7.5.0/docs/src/manual/ode.md)

Both engines used float64, one Hamiltonian Monte Carlo chain, 1,600 transitions including 160 warmup transitions, ten leapfrog steps per transition and a unit mass matrix. The three paired seeds each ran a fresh process and a separate process that ran a second solve with a fresh sampler seed after warming the runtime. Fresh time includes process launch, imports, preparation, first compilation, sampling, and returning the coefficient and two latent-field distributions. Warm time starts at construction of the second fit and includes its sampling and predictions. The operating system and Julia's installed package cache may be warm. JAX persistent compilation was disabled. [Paired driver](compare_bnn.py) · [Clock and memory records](../data/bayesian-bnnode/paired.jsonl)

Each run qualified when the posterior mean of `k` and both independent field queries was within 0.15 reference standard deviations, each standard deviation was within 15% of its analytic value, and each batch-means effective sample size reached 100. The exact coefficient posterior mean is 1.8521 and its standard deviation is 0.2108. Each row reports medians across the three runs. Loss is the mean across retained draws of the sum of squared physics and observation residuals, divided by the respective noise variances.

| Solver | Clock | Qualified | Seconds | Coefficient mean | Coefficient SD | Common loss | Peak host MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| NeuralPDE BNNODE | Fresh | 3/3 | 16.463 | 1.8555 | 0.2153 | 7.989 | 1,675.9 |
| NeXDE CPU | Fresh | 3/3 | 1.678 | 1.8523 | 0.2165 | 7.856 | 40.6 |
| NeXDE CPU-XLA | Fresh | 3/3 | 1.215 | 1.8523 | 0.2124 | 7.820 | 241.6 |
| NeuralPDE BNNODE | Warm | 3/3 | 0.205 | 1.8471 | 0.2077 | 7.642 | 1,679.6 |
| NeXDE CPU | Warm | 3/3 | 1.562 | 1.8555 | 0.2024 | 7.442 | 40.7 |
| NeXDE CPU-XLA | Warm | 3/3 | 0.393 | 1.8538 | 0.2127 | 7.804 | 243.5 |

NeXDE CPU-XLA used 92.7% less fresh time as a median of paired changes. NeuralPDE was 1.88× as fast on the warm clock. NeuralPDE used its default finite-difference ODE derivative in the scored replay. The optional forward-autodiff derivative missed the coefficient mean by 8.6 analytic standard deviations in development. The default derivative and both NeXDE routes qualified in development and the frozen replay. The records include both calibration checks and the sample arrays for the scored seeds. [Development checks](../data/bayesian-bnnode/development.jsonl) · [Scored posterior samples](../data/bayesian-bnnode/samples.tar.gz)

## Reproduce

Use the dev17 macOS wheel with the CPU-XLA runtime and Julia 1.13.4. The comparator environment adds the released Bayesian extension dependencies to the project's locked NeuralPDE environment.

```sh
bench_dir="$PWD/benchmarks"
trial_dir=$(mktemp -d)
cp "$bench_dir/neuralpde-env/"{Project,Manifest}.toml "$trial_dir/"
(cd "$trial_dir" && patch -p1 < "$bench_dir/bayesian-bnnode/julia-environment.patch")
julia --startup-file=no --project="$trial_dir" -e 'using Pkg; Pkg.instantiate()'
PYTHONPATH="$bench_dir" python "$bench_dir/bayesian-bnnode/compare_bnn.py" \
  --wheel "$WHEEL" --julia "$(command -v julia)" --project "$trial_dir" \
  --raw "$trial_dir/samples" > "$trial_dir/paired.jsonl"
```

[Code and environment hashes](SHA256SUMS) · [Data and sample hashes](../data/bayesian-bnnode/SHA256SUMS)
