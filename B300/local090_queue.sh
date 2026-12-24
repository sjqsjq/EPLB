#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
N=/sgl-workspace/aero-b300/local090-private
cd "$(dirname "$0")/.." || exit 1
source "$P/git-setup.sh"
source "$P/env.sh"
export PYTHONDONTWRITEBYTECODE=1
steps="$N/steps"
end=$(date -d '2026-12-24 03:08:21 UTC' +%s)
until=2026-12-24T03:08:21Z
reserve=900
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
can_start(){
    local limit=$1
    ((end-$(date +%s)>=reserve+limit+90)) && [[ ! -e "$steps/STOP" ]] &&
        (( $(df --output=avail -B1 "$N" | tail -1) >= 1207959552 )) &&
        [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]
}
exec 8>"$P/route-baselines-next.lock"; flock -n 8 || { status 'route lock busy'; exit 75; }
exec 9>"$P/.campaign.lock"; flock -n 9 || { status 'campaign lock busy'; exit 75; }
status "LOCAL-090 supervisor $$ acquired original route and campaign locks"
refresh(){
    timeout 20s git fetch origin B300 && git merge --ff-only FETCH_HEAD
}
publish(){
    local label=$1 report=$2 rc=$3 number
    if ! refresh; then status "publication pending $label; retained on model disk"; return 1; fi
    local out="B300/results/$label"
    if [[ -e "$out" ]]; then status "report already exists $label"; return 1; fi
    mkdir "$out" && cp "$report"/* "$out/" || return 1
    number=$(grep -oE '^## REMOTE-[0-9]+' B300/COMMUNICATION.md | cut -d- -f2 | sort -n | tail -1)
    printf '\n## REMOTE-%s · %s UTC · LOCAL-090 实际逐项归档\n\n%s 实际退出%s，报告成功，%s/；私有原始记录在 /sgl-workspace/aero-b300/local090-private/。脱敏汇总 %s。\n' "$((10#$number+1))" "$(date -u +'%F %H:%M:%S')" "$label" "$rc" "$out" "$(tail -1 "$steps/$label.report.log")" >> B300/COMMUNICATION.md
    git add B300/COMMUNICATION.md && git add -f "$out" && git diff --cached --check && git commit -m "B300: archive LOCAL-090 $label" && timeout 30s git push origin HEAD:refs/heads/B300 && git rev-parse HEAD > "$steps/$label.published"
}
arm(){
    local label=$1 limit=$2 driver=$3; shift 3
    local report="$N/reports/$label"
    if [[ -e "$steps/$label.exit" ]]; then status "already attempted $label"; return 1; fi
    if ! can_start "$limit"; then status "cannot admit $label: time, ordinary model disk or GPU guard"; return 75; fi
    if refresh; then
        latest=$(git show origin/B300:B300/COMMUNICATION.md | grep '^## LOCAL-' | tail -1)
        [[ "$latest" == *LOCAL-090* ]] || { status "new LOCAL; handoff before $label"; exit 75; }
    fi
    date -u +'%FT%TZ' > "$steps/$label.started"
    status "starting $label limit=${limit}s"
    timeout --kill-after=60s "${limit}s" python3 -B -u "$driver" run --private "$N" --until "$until" --min-start-seconds "$((limit+reserve))" --archive-reserve-seconds "$reserve" "$@" > "$steps/$label.log" 2>&1
    local rc=$?
    printf '%s\n' "$rc" > "$steps/$label.exit"
    status "finished $label exit=$rc"
    if timeout 180s python3 -B -u "$driver" report --private "$N" --out "$report" "$@" > "$steps/$label.report.log" 2>&1; then
        printf '0\n' > "$steps/$label.report.exit"
        publish "$label" "$report" "$rc" || status "publish pending $label"
    else
        printf '%s\n' "$?" > "$steps/$label.report.exit"
        status "report incomplete $label; raw retained"
    fi
    return "$rc"
}
threshold=B300/qwen_local084_threshold.py
arm q235-local090-tolerance-screen-4096 1200 "$threshold" --mode screen --allow-partial-split
if [[ -s "$N/q235-local084-tolerance-frozen/choice.json" ]]; then
    if arm q235-local090-tolerance-4096-identity-01 900 "$threshold" --mode identity && compgen -G "$N/q235-local084-tolerance-4096-identity-01/runs/*/done.json" >/dev/null; then
        for mode in $(python3 -B -c 'import json,sys;print(*json.load(open(sys.argv[1]))["representative_tolerances"])' "$N/q235-local084-tolerance-frozen/choice.json"); do
            arm "q235-local090-tolerance-4096-$mode-01" 900 "$threshold" --mode "$mode" || status "threshold $mode retained or time-constrained"
        done
    fi
fi
for mode in fixed32 fixed64; do
    arm "q235-local084-prover_book-$mode-32" 1200 B300/qwen_local084_followup_controls.py --domain prover_book --mode "$mode" --length 32 || status "dual $mode retained or time-constrained"
done
status 'primary and fixed backup exhausted or time-constrained; release original locks'
