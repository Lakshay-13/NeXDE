# CUDA development screen for shorter readout schedules

The installed 0.9.4.dev10 wheel ran 90 trials on an NVIDIA RTX PRO 5000 Blackwell using development seeds 97511, 97519, and 97541. The control took 1,500 Adam updates. Each alternative took 20 readout updates after the listed number of Adam updates. Each run started in a fresh process, and Adam ran in blocks of 50 updates. The clocks include setup, including readout initialization where applicable. The runner checks the independent target every 100 updates and at the last update. [Runner](screen.py) · [Raw timings, final losses, accuracy, and memory](prefix-screen.jsonl)

Pure readout qualified on all three bundle, DAE, and inverse-field seeds. On the inverse-field case it used 18.0% less time to the target than the same-wheel Adam control. On the DAE it was 1.5% slower to target. On the other five cases every screened schedule had a slower median time to target or missed it on a seed. [Separate 13-case representative scores](../../representative-dev10.md)

Each ratio pairs the candidate with the same-wheel Adam run on that seed. The target ratio uses the pairs that reached the absolute target and passed the initialization check. Final qualification also applies the tighter paired field and coefficient checks.

| Case | Adam prefix | Qualified final | Fresh ratio | Target ratio | Target pairs |
|---|---:|---:|---:|---:|---:|
| poisson1d | 0 | 0/3 | 0.640 | 1.186 | 3/3 |
| poisson1d | 50 | 3/3 | 0.685 | 1.209 | 3/3 |
| poisson1d | 100 | 3/3 | 0.734 | 1.325 | 3/3 |
| poisson1d | 200 | 3/3 | 0.765 | 1.040 | 3/3 |
| damped-oscillator | 0 | 0/3 | 0.649 | 1.129 | 3/3 |
| damped-oscillator | 50 | 3/3 | 0.742 | 1.262 | 3/3 |
| damped-oscillator | 100 | 3/3 | 0.738 | 1.255 | 3/3 |
| damped-oscillator | 200 | 3/3 | 0.802 | 1.137 | 3/3 |
| condition-bundle | 0 | 3/3 | 0.773 | 1.127 | 3/3 |
| condition-bundle | 50 | 3/3 | 0.805 | 1.173 | 3/3 |
| condition-bundle | 100 | 3/3 | 0.819 | 1.194 | 3/3 |
| condition-bundle | 200 | 3/3 | 0.833 | 1.215 | 3/3 |
| index1-dae | 0 | 3/3 | 0.650 | 1.015 | 3/3 |
| index1-dae | 50 | 3/3 | 0.705 | 1.106 | 3/3 |
| index1-dae | 100 | 3/3 | 0.732 | 1.158 | 3/3 |
| index1-dae | 200 | 3/3 | 0.767 | 1.213 | 3/3 |
| inverse-diffusion | 0 | 0/3 | 0.604 | — | 0/3 |
| inverse-diffusion | 50 | 1/3 | 0.667 | 1.090 | 1/3 |
| inverse-diffusion | 100 | 3/3 | 0.676 | 1.141 | 3/3 |
| inverse-diffusion | 200 | 3/3 | 0.770 | 1.244 | 3/3 |
| inverse-field | 0 | 3/3 | 0.513 | 0.820 | 3/3 |
| inverse-field | 50 | 3/3 | 0.585 | 0.903 | 3/3 |
| inverse-field | 100 | 3/3 | 0.605 | 0.917 | 3/3 |
| inverse-field | 200 | 3/3 | 0.630 | 1.008 | 3/3 |
