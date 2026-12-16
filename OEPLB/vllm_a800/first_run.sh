#!/usr/bin/env bash
# Run from the repository root with an activated vLLM 0.33.0 environment.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash OEPLB/vllm_a800/first_run.sh MODEL_DIR NEW_RESULT_DIR [smoke|pilot|full]" >&2
    exit 2
fi
model=$1
out=$2
mode=${3:-smoke}
base=OEPLB/vllm_a800
case "$mode" in
    smoke|pilot) blocks=1 ;;
    full) blocks=3 ;;
    *) echo "Expected smoke, pilot or full" >&2; exit 2 ;;
esac
[[ -f "$base/run.py" ]] || { echo "Start in the repository root" >&2; exit 2; }
[[ -f "$model/config.json" ]] || { echo "Missing local model config.json" >&2; exit 2; }
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "Results: $out"
python3 -B -m unittest discover -s "$base" -p 'test_*.py' 2>&1 | tee "$out/tests.log"
python3 -B "$base/run.py" plan --model "$model" --blocks "$blocks" > "$out/prefill-plan.json"
run_stage() {
    local stage=$1
    local n=$2
    python3 -B "$base/run.py" "$stage" --model "$model" --blocks "$n" --out "$out/$stage" \
        2>&1 | tee "$out/$stage.log"
    python3 -B "$base/report.py" "$out/$stage" | tee "$out/$stage.md"
}
run_stage smoke 1
if [[ "$mode" != smoke ]]; then
    run_stage prefill "$blocks"
    run_stage mixed "$blocks"
fi
