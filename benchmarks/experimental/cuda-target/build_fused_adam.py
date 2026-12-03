"""Assemble a full-float32 Adam state update over adjacent parameter spans."""

import argparse
from pathlib import Path
import subprocess


def source(count):
    parameters = [f"const float* {kind}{i}" for kind in ("p", "m", "v", "g") for i in range(count)]
    parameters.extend(("const float* corrections", "const int* ends", "const float* hyperparameters"))
    parameters.extend(f"float* {kind}{i}" for kind in ("next_p", "next_m", "next_v") for i in range(count))
    lines = ["#include <math.h>", f'extern "C" __global__ void nexde_fused_adam_{count}(',
             "    " + ",\n    ".join(parameters) + ") {",
             "    int lane = blockIdx.x * blockDim.x + threadIdx.x;"]
    for i in range(count):
        branch = "if" if i == 0 else "else if"
        offset = "0" if i == 0 else f"ends[{i-1}]"
        lines.extend((
            f"    {branch} (lane < ends[{i}]) {{",
            f"        int j = lane - {offset};",
            f"        float grad = g{i}[j];",
            f"        float mean = hyperparameters[0] * m{i}[j] + hyperparameters[2] * grad;",
            f"        float variance = hyperparameters[1] * v{i}[j] + hyperparameters[3] * (grad * grad);",
            "        float denom = sqrtf(variance) / corrections[1] + hyperparameters[4];",
            f"        next_p{i}[j] = p{i}[j] - corrections[0] * mean / denom;",
            f"        next_m{i}[j] = mean;",
            f"        next_v{i}[j] = variance;",
            "    }",
        ))
    return "\n".join([*lines, "}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for count in (6, 7):
        path = args.output / f"adam_{count}.cu"
        path.write_text(source(count))
        for option in ("true", "false"):
            binary = args.output / f"adam_{count}_fmad_{option}.cubin"
            subprocess.run([str(args.nvcc), "-arch=sm_120", "--cubin", "-O3", f"--fmad={option}",
                            "-o", str(binary), str(path)], check=True, timeout=60)


if __name__ == "__main__":
    main()
