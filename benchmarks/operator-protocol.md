# Forced-rod operator comparison

The comparison uses DeepONet to recover a response field for polynomial loads on a rod. The branches receive the load at `0`, `.5`, and `1`. The trunk receives a query coordinate. The residual is `u'' − f`, with the same exact zero endpoint constraint in each arm. The independent reference reconstructs each load from the samples and integrates it twice with the two endpoint values. It checks 19 separate load profiles at 161 positions, including the exact endpoints.

The frozen design uses two collocation sizes, three paired seeds, the same rank and hidden widths, identical initial weights, and 1,500 Adam updates with the same step-size schedule. The target is a relative L2 error of 4%. A fixed-budget pair qualifies when both arms reach the target, their final errors agree within the paired tolerance, and their initial loss and full parameter gradient agree. The tolerance and seeds were fixed before scoring. The final loss is the mean squared physical residual over the training collocation product.

The published DeepXDE arm uses `DeepONetCartesianProd` and PyTorch's coordinate derivatives. Its trunk readout is linear to match the installed `nexde` model. JAX and MLX controls compile forward-mode coordinate derivatives and differentiate the common objective with respect to the trainable weights. All controls exploit the shared Cartesian trunk and sensor data. Each trial starts a fresh process, charges imports, compilation, initialization, fitting and validation, and synchronizes its device at every timing boundary. The warm clock excludes the first 50-update block. A qualifying time to target includes all measured work through the first passing validation. [DeepXDE network API](https://deepxde.readthedocs.io/en/v1.15.1/modules/deepxde.nn.pytorch.html#deepxde.nn.pytorch.deeponet.DeepONetCartesianProd) · [DeepXDE Cartesian data API](https://deepxde.readthedocs.io/en/v1.15.1/modules/deepxde.data.html#deepxde.data.pde_operator.PDEOperatorCartesianProd)

Run in a clean environment containing the candidate wheel, DeepXDE `1.15.1` with PyTorch on the chosen device, and the listed JAX or MLX versions. For CUDA, select one physical GPU and use the same precision and startup settings as the representative suite. The JSONL metadata records the runtime versions, device selection, installed wheel hash, and runner hashes. [Device environment](nexde-protocol.md#live-device-and-process-verification)

```sh
shasum -a 256 -c benchmarks/operator_suite.sha256
python benchmarks/compare_operator.py --device cpu --wheel "$WHEEL" > operator-cpu.jsonl
python benchmarks/compare_operator.py --device metal --wheel "$WHEEL" > operator-metal.jsonl
python benchmarks/summarize_operator.py operator-cpu.jsonl operator-metal.jsonl
```

Use `--device cuda` on the NVIDIA workstation. CPU uses float64 and both GPU groups use float32 with TF32 disabled. A missing peak reflects an unavailable counter. Raw Metal measurements retain PyTorch MPS driver allocation at the end. GPU memory telemetry also records the workstation background allocation. [Release results](operator.md)
