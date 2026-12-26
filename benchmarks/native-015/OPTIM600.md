# Additional Poisson control

The locked Julia Optim configuration gives 600 function and gradient calls
even in the 600-iteration Poisson extension. The first seed stopped at 554
accepted updates. Keep those rows in the primary controls with the actual
iteration counts. Separately run all three Poisson seeds with 600 requested
updates and 2,400 function and gradient calls, matching the limit in the
shared 600-step plan. Change nothing else. Compare against the original
NeXDE Armijo runs using the unchanged initial, loss and held-out criteria.
Preserve all outcomes, including early stops. This supplement cannot enter
the version-to-version decision.
