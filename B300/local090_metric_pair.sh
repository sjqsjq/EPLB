#!/usr/bin/env bash
# One BookCorpus raw/padded pair on the original approved eight-GPU allocation.
# Supply a pinned, preflighted metric runtime; do not install or patch anything.
set -euo pipefail
umask 077
ulimit -c 0
if [[ $# != 4 ]]; then
    echo "Usage: $0 OLD_PRIVATE NEW_PRIVATE METRIC_STRICT_JSON EFFECTIVE_END_UTC" >&2
    exit 2
fi
P=$(realpath "$1")
W=$(realpath "$2")
strict=$(realpath "$3")
until="$4"
cd "$(dirname "$0")/.."
[[ "$P" != "$W" && -d "$W" && -r "$strict" && -r "$P/env.sh" ]]
[[ -f "$P/route-baselines-next.lock" && -f "$P/.campaign.lock" ]]
# Use the original lock files without writing a new inode on the old volume.
exec 8<"$P/route-baselines-next.lock"
flock -n 8 || { echo 'Route queue active; defer to the owner.'; exit 75; }
exec 9<"$P/.campaign.lock"
flock -n 9 || { echo 'Campaign active; defer to the owner.'; exit 75; }
source "$P/env.sh"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$W/metric-tmp"
mkdir -p "$TMPDIR" "$W/reports" "$W/steps"
driver=B300/qwen_local090_controls.py
for mode in padded raw; do
    label="q235-local090-book-$mode-32"
    trial="$W/$label"
    report="$W/reports/$label"
    opt=(--private "$P" --work "$W" --mode "$mode" --domain book
         --until "$until" --metric-preflight "$strict")
    if [[ -s "$report/summary.csv" && -s "$trial/runs/main-book-01-aero/done.json" ]]; then
        echo "Already complete: $label"
        continue
    fi
    if [[ ! -s "$trial/runs/main-book-01-aero/done.json" ]]; then
        [[ ! -e "$trial" && ! -e "$W/steps/$label.started" ]] || {
            echo "Existing partial attempt: retain $label, no automatic replay"; exit 75; }
        [[ ! -e "$W/steps/STOP" && ! -e "$W/STOP" ]] || exit 75
        pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        [[ -z "${pids//[[:space:]]/}" ]] || { echo 'GPU busy'; exit 75; }
        date -u > "$W/steps/$label.started"
        echo "Launching $label under the original route and campaign locks."
        ret=0
        timeout --kill-after=45s 540s python3 -B -u "$driver" run "${opt[@]}" \
            > "$W/steps/$label.log" 2>&1 || ret=$?
        echo "$ret" > "$W/steps/$label.exit"
        ((ret == 0)) || { echo "Run incomplete: $label code $ret"; exit "$ret"; }
    fi
    timeout 75s python3 -B "$driver" report "${opt[@]}" --out "$report"
    test -s "$report/summary.csv"
    echo "Verified $label. Only the sanitized report is eligible for publication."
done
