#!/usr/bin/env bash
set -euo pipefail
prior=$1
case ${CUDA_VISIBLE_DEVICES:-} in
    GPU-*,* | "") printf '%s\n' 'Select one authorized NVIDIA GPU UUID' >&2; exit 2 ;;
    GPU-*) ;;
    *) printf '%s\n' 'Select one authorized NVIDIA GPU UUID' >&2; exit 2 ;;
esac
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
test -x "$CUDA_HOME/bin/nvcc"
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH="$PWD/source/benchmarks:$PWD/source/benchmarks/experimental/cuda-xla-state"
current=(dist/*.whl)
reference=("$prior"/dist/*.whl)
runtime/bin/python replay_representative_cuda.py --wheel "${current[0]}" \
  --reference-python "$prior/runtime/bin/python" --reference-wheel "${reference[0]}" --timeout 420 \
  > representative-cuda.jsonl 2> representative-cuda.log
runtime/bin/python replay_representative_cuda.py --score representative-cuda.jsonl \
  > representative-cuda-scores.json
