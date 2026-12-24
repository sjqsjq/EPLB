#!/usr/bin/env bash
# One block of the renewed queue. Keep the outer driver / 15-minute sync independent.
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
P=/sgl-workspace/dct/aero-b300-private
N=/sgl-workspace/aero-b300/local090-private
W=/sgl-workspace/aero-b300/local095-private
until=${END_UTC:?set END_UTC to the actual renewed allocation end, ISO 8601}
[[ "$(git branch --show-current)" = B300 ]] || exit 64
# Never silently lock a newly created or alternate inode.
exec 8<"$P/route-baselines-next.lock"
flock -n 8 || exit 75
exec 9<"$P/.campaign.lock"
flock -n 9 || exit 75
set +u
source "$P/env.sh"
set -u
export PYTHONDONTWRITEBYTECODE=1
[[ -f "$N/q235.route-production.strict.json" ]] || exit 66
[[ -d "$(dirname "$W")" ]] || exit 66
mkdir -p "$W"/{steps,reports}
RT="$W/local095-runtime"
D=B300/local095_diagnostics.py
status(){ printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$W/steps/progress.log"; }
end=$(date -d "$until" +%s)
now=$(date +%s)
(( end <= $(date -d '2026-12-26 03:08:21 UTC' +%s) && end > now && end-now <= 172800 )) || exit 64
guard(){
    local limit=$1 apps count
    [[ ! -e "$W/STOP" ]] || return 1
    (( end-$(date +%s) >= 900+limit+90 )) || return 1
    (( $(df --output=avail -B1 "$W" |tail -1) >= 2147483648 )) || return 1
    count=$(nvidia-smi --query-gpu=index --format=csv,noheader |wc -l) || return 1
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ "$count" -eq 8 && -z "${apps//[[:space:]]/}" ]]
}
status "095 block pid=$$ locks acquired, end=$until"
case ${1:-native} in
    native) arms=(identity repeat) ;;
    diagnostics) arms=(quiet_full recover_regular) ;;
    all) arms=(identity repeat quiet_full recover_regular) ;;
    *) exit 64 ;;
esac
for arm in "${arms[@]}"; do
    label=q235-local095-$arm-01
    dest="$W/$label"
    report="$W/reports/$label"
    if [[ ! -e "$dest" && ! -e "$W/steps/$arm.started" ]]; then
        guard 1200 || { status "handoff required before $arm: check allocation, GPU activity, disk or STOP"; exit 75; }
        if [[ "$arm" = quiet_full || "$arm" = recover_regular ]]; then
            if [[ ! -d "$RT" ]]; then
                timeout 180s python3 -B "$D" prepare --private "$N" --out "$RT" > "$W/steps/prepare.log" 2>&1 ||
                    { status "diagnostic preparation failed; next independent item"; continue; }
            fi
            if [[ ! -s "$RT/$arm/strict.json" ]]; then
                guard 1860 || { status "check remaining admission before strict"; exit 75; }
                timeout -k 60s 600s python3 -B "$D" strict --root "$RT" --arm "$arm" > "$W/steps/$arm.strict.log" 2>&1 ||
                    { status "$arm strict failed; next independent item"; continue; }
            fi
        fi
        guard 1200 || { status "handoff needed before $arm measurement"; exit 75; }
        date -u +%FT%TZ > "$W/steps/$arm.started"
        status "starting $arm, see $dest/status.json for actual server pid"
        rc=0
        timeout -k 65s 1200s python3 -B -u B300/local095_arm.py run --private "$N" --work "$W" \
            --until "$until" --arm "$arm" > "$W/steps/$arm.log" 2>&1 || rc=$?
        echo "$rc" > "$W/steps/$arm.exit"
        status "$arm exit=$rc"
    fi
    if [[ ! -e "$report" ]] && compgen -G "$dest/runs/*/done.json" >/dev/null; then
        timeout 120s python3 -B B300/local095_arm.py report --private "$N" --work "$W" \
            --arm "$arm" --out "$report" > "$W/steps/$arm.report.log" 2>&1 &&
            status "inspect aggregate $report" || status "$arm report failed; retain raw evidence"
    else
        status "$arm retained; inspect existing report or incomplete attempt"
    fi
done
if [[ ${1:-native} != diagnostics && ! -e "$W/reports/q235-local095-pairs-01" ]]; then
    timeout 180s python3 -B B300/local095_pairs.py --private "$P" --private "$N" --work "$W" \
        --out "$W/reports/q235-local095-pairs-01" > "$W/steps/pairs.log" 2>&1 ||
        status "pairs report pending; inspect private log"
fi
status 'Hand off to next independent queued item immediately. Keep periodic sync running.'
