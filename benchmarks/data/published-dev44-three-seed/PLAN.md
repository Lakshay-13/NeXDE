# Three-seed replay against the seven released libraries

Repeat the existing direct comparison on the Apple M3 Max CPU using the same installed dev44 wheels and pinned competitor environments. Run the frozen three seeds 80311, 80317, and 80329 on both 2D Poisson with 1,024 interior points and transient 1D heat with 4,096 interior points. Use the standard runners with their default seed roster and alternating trial order. Run one paired trial at a time and keep the original single-seed report as a separate observation.

Each pair requires 1,500 observed full-batch Adam updates, the same float64 objective and initialization, and independent field accuracy. Use the existing per-seed final common-loss tolerance of 5% with its absolute floor. Compare fresh time and warm fit time separately. For each library and equation report all three seed results and the median paired ratios. Keep time to the independent field target and memory in the raw records. Record errors and timeouts and include their denominator in any win count. The CPU process budgets remain 240 seconds per Python trial and 420 seconds per Julia trial.

[Frozen direct comparison](../../nexde-protocol.md#frozen-direct-comparison) · [Original one-seed replay](../../published-cpu-dev44-counted.md)
