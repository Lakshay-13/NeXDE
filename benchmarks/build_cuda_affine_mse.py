"""Compile the portable NeXDE CUDA affine MSE kernel with NVRTC 12.4."""

import argparse
from pathlib import Path

from build_cuda_activations import NVRTC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    program = NVRTC(args.library).compile(args.source.read_text(), "nexde_affine_mse")
    if b".version 8.4" not in program or b".target sm_75" not in program:
        raise RuntimeError("build this portable asset with CUDA NVRTC 12.4")
    args.output.write_bytes(program)


if __name__ == "__main__":
    main()
