# Thin CUDA-XLA Cartesian contractions

On the 6,144-row adaptive DeepONet case, the first dev52 NVIDIA panel qualified all three pairs with compiled JAX. Dev52 spent 18.0% more warm time than JAX and 11.3% more than dev50. Screen the contraction without changing the network, precision, equations, independent reference, Adam schedule, or observed count of 1,500.

Use installed dev52 with its default Cartesian calculation, with the rowwise calculation, with elementwise summation replacing only the forward matrix products, and with elementwise summation in the forward and transpose products. Retain the independent compiled JAX control. Use the same three seeds and the frozen final-loss and held-out gates in the adaptive operator plan. Rotate launch order and use the same fresh-process and warm-fit clocks.

Advance a contraction that qualifies all three pairs with JAX, cuts median warm time by at least 10% against the dev52 default, and adds no more than 5% median fresh time. A lower warm ratio than compiled JAX also shows that the measured gap closed. Preserve misses and any numerical differences. Record the full comparison against released DeepXDE and compiled MLX separately in the baseline CUDA panel.
