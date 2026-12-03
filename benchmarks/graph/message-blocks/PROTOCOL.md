# Batched stencil preparation and CPU message blocks

The comparison reuses the two existing screened-diffusion meshes, three scored seeds, common normalized objective, 180 optimizer updates, and independent held-out fields in the frozen graph protocol. Apple and Linux CPU rerun all eligible frozen controls. Apple Metal and NVIDIA CUDA rerun the exact compiled MLX control, which had the lowest fresh time on every accelerator seed in the previous full comparison. The accelerator replays are scoped to that control.

Fresh and warm intervals, target checks, and paired accuracy margins are unchanged. Host-side preparation is charged to every arm. The controls use the same stencil builder and data as the candidate. Preliminary profiling, capacity selection, and optimizer experiments used separate development seeds and are outside the scored runs.
