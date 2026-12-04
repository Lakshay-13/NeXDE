# Same-update CPU comparison on dev48

The installed NeXDE 0.9.4.dev48 wheel ran 2D Poisson with 1,024 interior points and transient heat with 4,096 points against the released DeepXDE, NeuroDiffEq, and PINNx libraries on Apple M3 Max CPU. The arms used the same three seeds, starting weights, full batches, float64 precision, and 1,500 observed Adam updates. All 18 pairs qualified on final loss and independent held-out accuracy. NeXDE used less fresh and warm time in every pair. The largest absolute difference in same-seed final common loss was 0.198%. [Frozen plan](data/collocation-dev48/DIRECT_PLAN.md) · [All seven released libraries on dev47](published-cpu-dev47-three-seed.md)

Time, loss, and error cells show the NeXDE median followed by the comparator median. Time changes use the median of the same-seed ratios. Fresh time covers startup, preparation, compilation, fitting, and final validation. Warm time covers synchronized fitting after the first block.

| Workload | Library | Fresh s | Warm s | Fresh / warm time change | Final common loss | Held-out L2 |
|---|---|---:|---:|---:|---:|---:|
| 2D Poisson | DeepXDE 1.15.1 | 1.167 / 6.263 | 1.040 / 2.948 | −81.3% / −64.4% | 0.0217545941 / 0.0217604933 | 1.540% / 1.541% |
| 2D Poisson | NeuroDiffEq 0.7.0 | 1.184 / 6.095 | 1.056 / 3.109 | −80.6% / −66.1% | 0.0217545941 / 0.0217495161 | 1.540% / 1.540% |
| 2D Poisson | PINNx 0.0.4 | 1.185 / 5.218 | 1.058 / 1.928 | −77.3% / −45.2% | 0.0217545941 / 0.0217546611 | 1.540% / 1.540% |
| Transient heat | DeepXDE 1.15.1 | 3.100 / 10.131 | 2.905 / 6.716 | −69.4% / −56.8% | 0.00423311619 / 0.00423311973 | 1.011% / 1.011% |
| Transient heat | NeuroDiffEq 0.7.0 | 3.101 / 10.465 | 2.906 / 7.293 | −70.4% / −60.2% | 0.00423311619 / 0.00423311175 | 1.011% / 1.011% |
| Transient heat | PINNx 0.0.4 | 3.105 / 6.787 | 2.908 / 3.529 | −54.2% / −17.7% | 0.00423311619 / 0.00423311513 | 1.011% / 1.011% |

Per-seed records include observed update counts, loss, accuracy, and memory. [DeepXDE](data/collocation-dev48/deepxde.jsonl) · [NeuroDiffEq](data/collocation-dev48/neurodiffeq.jsonl) · [PINNx](data/collocation-dev48/pinnx.jsonl)
