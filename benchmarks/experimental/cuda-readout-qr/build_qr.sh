#!/usr/bin/env bash
set -eu
python=$1
: "${CUDA_HOME:=/usr/local/cuda-13.0}"
: "${NANOBIND_DIR:=$PWD/builddeps/nanobind}"
: "${FMT_INCLUDE:=$PWD/fmt-12.1.0/include}"
mlx=$("$python" -c 'import mlx.core; from pathlib import Path; print(Path(mlx.core.__file__).parent)')
py_include=$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
suffix=$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
"${CXX:-g++}" -std=c++20 -O3 -DNDEBUG -DNB_DOMAIN=mlx -fPIC -shared -fvisibility=hidden \
  -I "$py_include" -I "$mlx/include" -I "$CUDA_HOME/include" -I "$FMT_INCLUDE" \
  -I "$NANOBIND_DIR/include" -I "$NANOBIND_DIR/ext/robin_map/include" \
  cuda_qr.cpp "$NANOBIND_DIR/src/nb_combined.cpp" \
  -L "$mlx/lib" -Wl,-rpath,"$mlx/lib" -lmlx \
  -L "$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -lcusolver -lcublas -lcudart \
  -o "nexde_cuda_qr_trial$suffix"
