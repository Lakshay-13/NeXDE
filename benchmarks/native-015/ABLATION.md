# Within-wheel CPU experiment

Use the second candidate wheel on Apple and Linux. Repeat the two primary Adam and two primary shared SciPy workloads on three additional seeds (92911, 92917, 92923). Change only the Trainer compile setting. Verify that the default uses C++ and the explicit false setting uses NumPy. Primitive kernels remain available in both. Alternate order by seed and workload. Each trial runs in a separate process with the same installed dependencies and one numerical thread. Include the same harness imports for both arms.

Use the primary paired accuracy gates and report the geometric means of all three time ratios and RSS for each workload, including those that miss a threshold. Mark a speed comparison as eligible only for a full three-seed match. This checks how much the default executor contributes on additional initializations. It cannot change the release decision or isolate the cost of any particular kernel.
