#!/usr/bin/env bash
set -u

python="$1"
platform="$2"
root="$3"
records="$4"
scripts="$5"
graph_levels=${6:-1}
mkdir -p "$records"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 MLX_ENABLE_TF32=0 NVIDIA_TF32_OVERRIDE=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_CACHE_DISABLE=1
unset PYTHONPATH
configs=("cpu float64 eager" "cpu float32 eager" "cpu-xla float64 compiled" "cpu-xla float32 compiled")
if [[ "$platform" == mac ]]; then
    configs+=("metal float32 eager" "metal float32 compiled" "mps float32 eager")
else
    configs+=("cuda float64 eager" "cuda float32 eager" "cuda float32 compiled" "cuda-mlx float32 eager"
              "cuda-mlx float32 compiled" "cuda-xla float64 compiled" "cuda-xla float32 compiled")
fi
status=0
for entry in "${configs[@]}"; do
    read -r route dtype mode <<< "$entry"
    name="$route-$dtype-$mode"
    flag=--no-compile
    if [[ "$mode" == compiled ]]; then flag=--compile; fi
    code=0
    "$python" "$scripts/verify_mesh.py" "$root" --device "$route" --dtype "$dtype" "$flag" --graph-levels "$graph_levels" \
        > "$records/$name.json" 2> "$records/$name.log" || code=$?
    printf '%s\t%s\n' "$name" "$code" >> "$records/routes.tsv"
    (( code == 0 )) || status=1
done
exit "$status"
