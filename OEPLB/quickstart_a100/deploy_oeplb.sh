#!/bin/sh
# Deploy OEPLB into the freshly-installed SGLang 0.5.6.post2 (A100 box).
# Copies the manager. patch_sglang.py applies the version-specific engine hooks.
set -e
SGLANG_PATH=$(python3 -c "import os; from importlib.util import find_spec; print(os.path.dirname(find_spec('sglang').origin))")
OEPLB=$(CDPATH= cd "$(dirname "$0")/.." && pwd)
REF="$OEPLB/../benchmark/sglang_src/python/sglang"
echo "SGLANG_PATH=$SGLANG_PATH"

# 1. OEPLB core code
mkdir -p "$SGLANG_PATH/srt/managers/pb_oeplb"
cp "$OEPLB"/src/*.py "$SGLANG_PATH/srt/managers/pb_oeplb/"
echo "copied OEPLB src -> pb_oeplb/"

# 2. The reference checkout can be absent on a standalone deployment.
[ -d "$REF" ] || exit 0
for f in srt/server_args.py srt/model_executor/model_runner.py srt/layers/moe/topk.py; do
  echo "===== DIFF $f ====="
  diff "$SGLANG_PATH/$f" "$REF/$f" | head -80 || true
done
