#!/usr/bin/env bash
# Rebuild the original precise-math common_ops library for a CUDA 12.9 SM 10.3 node.
set -euo pipefail
umask 077
: "${AERO_ROOT:?source the legacy env.sh first}"
: "${PYTHONPATH:?source the legacy env.sh first}"
source_repo="${SGLANG_SOURCE:-/sgl-workspace/sglang}"
source_revision=5c8bd8b51b53b9b39eb1edec582ee43b21002106
build_root="$AERO_ROOT/runtime/sgl-kernel-0.3.19-sm103"
source_dir="$build_root/source/sgl-kernel"
private="$AERO_ROOT/private"
mkdir -p "$build_root/source" "$private"

if [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
    git -C "$source_repo" archive "$source_revision" sgl-kernel | tar -x -C "$build_root/source"
fi
python3 - "$source_dir/CMakeLists.txt" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
anchor = "# All source files\n"
patch = '''# Dedicated SM 10.3 build of the original precise-math common_ops target.
list(FILTER SGL_KERNEL_CUDA_FLAGS EXCLUDE REGEX "^-gencode=")
list(APPEND SGL_KERNEL_CUDA_FLAGS "-gencode=arch=compute_103a,code=sm_103a")

'''
if patch not in text:
    assert text.count(anchor) == 1
    path.write_text(text.replace(anchor, patch + anchor))
PY

export TORCH_CUDA_ARCH_LIST=10.3
export CMAKE_BUILD_PARALLEL_LEVEL="${SGL_KERNEL_BUILD_JOBS:-48}"
torch_prefix=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake -S "$source_dir" -B "$build_root/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$torch_prefix" \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=103 \
    -DSKBUILD_SABI_VERSION=3.10 -DSKBUILD_SABI_COMPONENT=Development.SABIModule \
    -DENABLE_BELOW_SM90=OFF -DSGL_KERNEL_COMPILE_THREADS=2 -DENABLE_CCACHE=OFF \
    > "$private/sgl-kernel-sm103-configure.log" 2>&1
cmake --build "$build_root/build" --target common_ops_sm100_build \
    --parallel "$CMAKE_BUILD_PARALLEL_LEVEL" > "$private/sgl-kernel-sm103-build.log" 2>&1

library="$build_root/build/sm100/common_ops.abi3.so"
/usr/local/cuda/bin/cuobjdump -lelf "$library" > "$private/sgl-kernel-sm103-cubins.txt"
grep -q 'sm_103a' "$private/sgl-kernel-sm103-cubins.txt"
python3 - "$library" <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import os
import shutil
import sys

source = distribution("sgl-kernel")
assert source.version == "0.3.19"
original = Path(source.locate_file("sgl_kernel"))
target = Path(os.environ["PYTHONPATH"]) / "sgl_kernel"
assert target.parent.resolve() == (Path(os.environ["AERO_ROOT"]) / "runtime/python").resolve()
if not target.exists():
    shutil.copytree(original, target)
shutil.copy2(sys.argv[1], target / "sm100/common_ops.abi3.so")
PY
sha256sum "$library" > "$private/sgl-kernel-sm103.sha256"
printf 'SM 10.3 common_ops installed in legacy overlay; run strict preflight before serving.\n'
