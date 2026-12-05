# Fixed affine basis on Apple Metal

Replay the periodic screened Poisson Fourier fit with the installed dev64 and dev63 wheels and the compiled MLX control. Use full grids on one Apple Metal device and identical float32 data, starting parameters, objective, validation arrays, and learning-rate schedule. The grid sides are 16, 32, 48, and 64, with four input functions per fit. Use seeds 108427, 108433, and 108439 and run every arm for 1,500 observed full-batch updates. Keep the development seed separate from these results.

Use the repository's initial loss, full gradient, final loss, and independent held-out field checks. Time fresh synchronized processes and include fixed-basis construction in setup. Record warm time after the first block, total time, time to the common 4% field target, host RSS, and device allocator peaks. Resolve the 4,096- and 9,216-row warm comparisons per seed and retain every smaller or larger crossover.

## Public import startup

Compare the same installed wheels in separate Python processes. Alternate the order within 24 pairs for a bare import, importing Trainer and the expression builders, importing the high-level Solver, using the earlier pinnfit namespace, and querying the agent capabilities. Report both time inside the Python command and total process time. Load the same optional array dependency versions in both installations.
