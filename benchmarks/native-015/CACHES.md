# Independent compiler-cache check

In the fresh-process CUDA torch panel, seed 80311 on Poisson charged the first baseline block 6.645 seconds and the first candidate block 1.545 seconds. The same code path runs in both versions. Retain those timings. In a separate diagnostic, repeat all twelve CUDA torch runs with a separate empty TorchInductor, Triton and CUDA driver cache directory for each worker and one Inductor compilation thread. Keep all other options and scores unchanged. Report both fresh and warm times and all misses. This experiment cannot affect the CPU release decision.
