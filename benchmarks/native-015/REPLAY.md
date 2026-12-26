# CPU timing correction

The first Apple study used separately installed environments from the same lock.
The first L-BFGS block for the candidate took 10.845 s on Poisson seed 80311.
Later first blocks took about 0.48 s versus 0.20 s on 0.14.2. Inspection found
that the environment used by the baseline for the comparator smoke tests had
SciPy bytecode caches. The candidate environment lacked even the
scipy/optimize/__pycache__ directory. The frozen matched.py worker environment
sets PYTHONDONTWRITEBYTECODE=1, which permits reading pre-existing caches but
prevents filling missing ones. The first attempt remains part of the record.

Before repeating the release decision, use one interpreter and the very same
installed dependencies for both wheels. Install each NeXDE wheel without
dependencies into an empty target, compile ordinary Python bytecode in both
targets, and point PYTHONPATH to just that target. Verify the imported modules
and package files against each wheel. Use the same machine, arm order, worker
code, seeds, full workloads, scoring and 15% threshold. Repeat all primary
trials, including the secondary native and short-budget L-BFGS trials. Keep
the entire replay together. No best-of selection. Charge fresh imports,
model setup and all runtime compilation normally. No other timed jobs from
this study on the same machine during the replay.

The primary fresh clock is launch through the last validation, i.e. total_s
for Adam and elapsed_to_final_s for L-BFGS. Also report the outer process-exit
wall clock, the original L-BFGS table convention. Both clocks must pass the
overall improvement threshold for a release. The shared CPU controls retain
their original separate locks, dependencies, native optimizers and failures.
CUDA and Metal remain independent diagnostic panels. The Linux pair already
uses a common interpreter with separate wheel-only imports.

The initial launcher differed only in the two MLX reference labels in the
optional CUDA Adam control list. Those were corrected before that panel
started. This change cannot affect any CPU trial.
