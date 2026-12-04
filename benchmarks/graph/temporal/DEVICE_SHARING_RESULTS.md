# Mesh fits across local XLA devices

NeXDE 0.9.4.dev61 completed 72 of 72 fits across Apple and Linux hosts. 54 of 54 same-seed pairs qualified at exactly 1,500 Adam updates per fit. The largest relative final-loss difference among qualified pairs was 0.3210%. The largest final held-out single-field relative L2 was 1.734%. [Frozen plan](DEVICE_SHARING_PLAN.md) · [Analytic example](../../../examples/distributed_mesh.py)

## Paired time saved

Each change is the median over seeds with qualifying pairs. The compiled comparison uses the faster eligible JAX arm for each seed and clock. Negative changes indicate longer time for the shared native fit.

| Host | Case | vs. one device total / warm / target | vs. fastest compiled JAX total / warm / target |
|---|---|---:|---:|
| Apple CPU | fixed-2d | +4.5% / +10.3% / −11.9% | +12.3% / +13.0% / −5.4% |
| Apple CPU | moving-3d | +23.5% / +27.9% / +6.3% | +71.4% / +74.9% / +50.9% |
| Apple CPU | large-fixed-2d | +6.0% / +12.3% / −15.9% | +9.1% / +8.8% / −13.7% |
| Linux CPU | fixed-2d | +0.4% / +5.6% / −12.1% | +12.5% / +14.9% / −2.4% |
| Linux CPU | moving-3d | +23.0% / +27.6% / +5.5% | +46.1% / +50.0% / +27.1% |
| Linux CPU | large-fixed-2d | +6.9% / +12.4% / −15.7% | +18.3% / +19.9% / −2.1% |

## Time, final loss, and independent validation

Times and errors are medians over completed seeds. Total time includes startup, setup, compilation, fitting, and final independent validation. The warm clock skips the first 50 updates. The target clock ends at the first common 10% held-out relative L2 check. RSS is peak host memory. Shared CPU rows were split across two logical devices on one physical host.

| Host | Case | Arm | Completed seeds | Rows per device | Total s | Warm s | Target s | Common loss | Held-out L2 | RSS MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple CPU | fixed-2d | native-single | 3/3 | 2430 | 7.815 | 6.174 | 2.044 | 0.000296172735 | 0.828% | 448.0 |
| Apple CPU | fixed-2d | native-shared | 3/3 | 1320 / 1110 | 7.467 | 5.539 | 2.287 | 0.000296172735 | 0.828% | 500.5 |
| Apple CPU | fixed-2d | jax-single | 3/3 | 2430 | 8.517 | 6.795 | 2.171 | 0.000296172735 | 0.828% | 484.9 |
| Apple CPU | fixed-2d | jax-shared | 3/3 | 1320 / 1110 | 8.540 | 6.373 | 2.581 | 0.000296172735 | 0.828% | 549.7 |
| Apple CPU | moving-3d | native-single | 3/3 | 3195 | 20.134 | 17.350 | 3.920 | 0.00149393658 | 1.351% | 707.4 |
| Apple CPU | moving-3d | native-shared | 3/3 | 1536 / 1659 | 15.408 | 12.503 | 3.673 | 0.00149577962 | 1.351% | 695.8 |
| Apple CPU | moving-3d | jax-single | 3/3 | 3195 | 53.215 | 49.341 | 7.196 | 0.0014954578 | 1.350% | 720.2 |
| Apple CPU | moving-3d | jax-shared | 3/3 | 1536 / 1659 | 317.639 | 304.558 | 34.350 | 0.00149555881 | 1.351% | 754.7 |
| Apple CPU | large-fixed-2d | native-single | 3/3 | 7290 | 19.865 | 16.976 | 4.041 | 0.000348539338 | 0.958% | 644.8 |
| Apple CPU | large-fixed-2d | native-shared | 3/3 | 3750 / 3540 | 18.675 | 14.896 | 4.806 | 0.000348539338 | 0.958% | 756.7 |
| Apple CPU | large-fixed-2d | jax-single | 3/3 | 7290 | 21.613 | 18.886 | 3.940 | 0.000348539338 | 0.958% | 667.7 |
| Apple CPU | large-fixed-2d | jax-shared | 3/3 | 3750 / 3540 | 20.729 | 16.545 | 5.272 | 0.000348539338 | 0.958% | 840.6 |
| Linux CPU | fixed-2d | native-single | 3/3 | 2430 | 13.688 | 10.319 | 4.039 | 0.000296172735 | 0.828% | 872.3 |
| Linux CPU | fixed-2d | native-shared | 3/3 | 1320 / 1110 | 13.668 | 9.730 | 4.591 | 0.000296172735 | 0.828% | 995.5 |
| Linux CPU | fixed-2d | jax-single | 3/3 | 2430 | 15.887 | 12.269 | 4.440 | 0.000296172735 | 0.828% | 889.3 |
| Linux CPU | fixed-2d | jax-shared | 3/3 | 1320 / 1110 | 15.664 | 11.417 | 5.037 | 0.000296172735 | 0.828% | 1061.3 |
| Linux CPU | moving-3d | native-single | 3/3 | 3195 | 34.834 | 29.701 | 6.990 | 0.00149722408 | 1.351% | 1064.9 |
| Linux CPU | moving-3d | native-shared | 3/3 | 1536 / 1659 | 26.778 | 21.528 | 6.594 | 0.00149567032 | 1.351% | 1137.3 |
| Linux CPU | moving-3d | jax-single | 3/3 | 3195 | 54.794 | 48.896 | 9.147 | 0.00149400896 | 1.351% | 1079.4 |
| Linux CPU | moving-3d | jax-shared | 3/3 | 1536 / 1659 | 49.677 | 43.040 | 9.390 | 0.0014954893 | 1.351% | 1157.8 |
| Linux CPU | large-fixed-2d | native-single | 3/3 | 7290 | 27.437 | 22.882 | 6.037 | 0.000348539338 | 0.958% | 1040.2 |
| Linux CPU | large-fixed-2d | native-shared | 3/3 | 3750 / 3540 | 25.720 | 20.056 | 6.944 | 0.000348539338 | 0.958% | 1207.4 |
| Linux CPU | large-fixed-2d | jax-single | 3/3 | 7290 | 33.445 | 28.610 | 6.743 | 0.000348539338 | 0.958% | 1086.7 |
| Linux CPU | large-fixed-2d | jax-shared | 3/3 | 3750 / 3540 | 31.342 | 25.021 | 8.013 | 0.000348539338 | 0.958% | 1256.9 |

The raw records retain every run, pair, and miss. [Apple CPU](apple-cpu-mesh-shared.jsonl) · [Linux CPU](linux-cpu-mesh-shared.jsonl)

- Apple CPU installed calls passed the 2D Python and moving 3D CLI cases with two logical devices. The largest per-field errors were 2.930% and 2.007%.
- Linux CPU installed calls passed the 2D Python and moving 3D CLI cases with two logical devices. The largest per-field errors were 2.952% and 1.983%.

The full installed test suites passed 654 tests on macOS and 693 on Linux.

Single-device Metal and CUDA smoke tests passed. The assigned NVIDIA host exposed one authorized GPU. Physical two-GPU accuracy and scaling remain unverified. [Installed checks](device-sharing-installed.json)

## Reproduce

```sh
python benchmarks/graph/temporal/compare_device_sharing.py --device cpu --wheel "$WHEEL"
CUDA_VISIBLE_DEVICES="$GPU0,$GPU1" python benchmarks/graph/temporal/compare_device_sharing.py --device cuda --wheel "$WHEEL"
```
