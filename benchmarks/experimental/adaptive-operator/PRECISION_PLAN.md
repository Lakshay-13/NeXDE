# Preserve the small-grid float32 reduction

The dev51 Apple Metal trial for seed 191 at 384 rows lowered training loss relative to each comparator. The most sensitive held-out profile exceeded the paired error allowance while staying under the absolute target. The other seed outcomes matched dev50. The 6,144-row case passed all final-loss and held-out checks and used less time.

Use the established rowwise reduction for float32 multi-branch fits below 1,024 rows. This guard targets the tested small grid and leaves the large case on the shared contraction. Replay the original three seeds, fixed iteration count and loss and accuracy rules for both sizes. Require the smaller case to recover the dev50 qualification count without increasing final loss past the original floor or relative tolerance. Continue reporting the absolute 2.5% held-out target as frozen. Keep raw dev51 results for the unguarded variant.
