#!/usr/bin/env bash
set -euo pipefail
previous=$1
case ${CUDA_VISIBLE_DEVICES:-} in
    GPU-*,* | "") echo 'Select the assigned NVIDIA GPU by UUID.' >&2; exit 2 ;;
    GPU-*) ;;
    *) echo 'Select the assigned NVIDIA GPU by UUID.' >&2; exit 2 ;;
esac
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
test -x "$CUDA_HOME/bin/nvcc"
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export PYTHONPATH="$PWD/source/benchmarks:$PWD/source/benchmarks/experimental/cuda-xla-state"
now_wheel=(dist/*.whl)
prior_wheel=("$previous"/dist/*.whl)
test "${#now_wheel[@]}" -eq 1 && test "${#prior_wheel[@]}" -eq 1
sha256sum replay_representative_cuda_latest.py representative-cuda-plan.json "$0" > representative-cuda-launch.sha256
runtime/bin/python replay_representative_cuda_latest.py --wheel "${now_wheel[0]}" \
    --reference-python "$previous/runtime/bin/python" --reference-wheel "${prior_wheel[0]}" --timeout 420 \
    > representative-cuda.jsonl 2> representative-cuda.log
runtime/bin/python replay_representative_cuda_latest.py --score representative-cuda.jsonl > representative-cuda-scores.json

