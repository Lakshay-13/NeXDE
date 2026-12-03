# CPU mesh stencil follow-up

The paired score reuses the two cases, three seeds, same float64 network and losses, 180 optimizer updates, independent meshes and target, and eligible methods in the previous frozen graph suite. The Native CPU, CPU-XLA, compiled JAX, released PINA, and released PhysicsNeMo arms are interleaved using the recorded seed order. Warm fit, fresh full work, time to target, and host RSS are measured as before. The same all-seed accuracy and both-size speed criteria apply.

The development-only preview used seeds 4343 and 56099 against the preceding NeXDE wheel. It has a separate driver and records and remains outside the paired score. The measured development wheels and source are retained alongside the paired records.
