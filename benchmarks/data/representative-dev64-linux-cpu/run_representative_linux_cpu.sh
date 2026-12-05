#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
wheel=(dist/*.whl)
test "${#wheel[@]}" -eq 1
runtime/bin/python source/benchmarks/compare_nexde.py --device cpu --wheel "${wheel[0]}" \
    > representative-linux-cpu.jsonl 2> representative-linux-cpu.log
runtime/bin/python source/benchmarks/summarize_nexde.py --markdown representative-linux-cpu.jsonl > representative-linux-cpu.md

