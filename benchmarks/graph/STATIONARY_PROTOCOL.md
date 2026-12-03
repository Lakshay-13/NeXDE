# Stationary L-BFGS release replay

Use the frozen beam and inverse-field problems and seeds from the [installed workflows protocol](WORKFLOWS_PROTOCOL.md). Compare the 0.9.3.dev22 and 0.9.3.dev23 wheels in separate clean installations. Alternating runs start fresh on the same route, with deployment dtype, fixed thread counts, synchronized prediction and the independent analytic grid. Each case normally runs three seeds per release. The 5-parameter diagnostic at seed 5927 motivated the optimization and is outside this replay.

Compare the final objective and the independently measured field error, plus coefficient error where applicable. Both versions must reach the same absolute targets. The stationary optimization is accepted only if the final objective, field error, coefficient error and reported step count agree for every completed pair on the same route. Report fresh and fit times and peak RSS separately. This comparison is against the preceding NeXDE release.
