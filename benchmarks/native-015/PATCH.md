# 0.15.1 release verification

The v0.15.0 distribution job stopped before publishing. NumPy 2.2.6 on CPython 3.10
reduced long contiguous vectors in blocks of 8,192 elements by default. The C++
L-BFGS recursion instead used a single pairwise reduction. The difference appeared
in the exact direction test at lengths 8,199 and 25,837. Version 0.15.1 honors
the active NumPy reduction buffer on releases before 2.3. On NumPy 1.x, float32
directions keep the existing NumPy path for mixed scalar promotion.

Repeat the installed CPU core panel once per host against 0.14.2 with the same
workers, interpreter, dependencies, cache preparation, order and seeds as the
[primary study](PROTOCOL.md). Retain all 42 runs per CPU. Apply the exact same
12-pair decision and show the native line-search and short-budget runs separately.
Recheck the installed GPU and checkpoint paths. The external comparisons and GPU
timings remain measurements of the 0.15.0 build. Only the CPU direction for native
L-BFGS changed. The shared SciPy comparisons exercise the C++ objective without
the NeXDE two-loop recursion. No external timings are relabeled as patch results.
