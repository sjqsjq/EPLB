#!/usr/bin/env bash
# Continue the authorized LOCAL-084 work after the live prefix/control supervisor.
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
cd "$(dirname "$0")/.." || exit 1
source "$P/git-setup.sh"
source "$P/env.sh"
export PYTHONDONTWRITEBYTECODE=1
steps="$P/route-local084-followup-steps"
old="$P/route-local084-steps"
resume_pd=false
if [[ "${1:-}" == --local087-pd ]]; then
    resume_pd=true
    steps="$P/route-local087-pd-steps"
fi
mkdir -p "$steps"
end=$(date -d '2026-12-24 03:08:21 UTC' +%s)
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
can_start(){
    ((end-$(date +%s)>=8100)) && [[ ! -e "$steps/STOP" && ! -e "$old/STOP" ]] &&
        (( $(df --output=avail -B1 "$P" | tail -1) >= 1207959552 ))
}
status "registered LOCAL-084 followup PID $$; awaiting original supervisor"
while can_start; do
    if tmux has-session -t '=aero-route-local084-qwen' 2>/dev/null; then sleep 5; continue; fi
    exec 8>"$P/route-baselines-next.lock"
    if ! flock -n 8; then exec 8>&-; sleep 5; continue; fi
    exec 9>"$P/.campaign.lock"
    if ! flock -n 9; then exec 9>&-; exec 8>&-; sleep 5; continue; fi
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then
        exec 9>&-; exec 8>&-; sleep 5; continue
    fi
    break
done
can_start || exit 0
status 'acquired original route and campaign locks'
if $resume_pd; then
    original="$P/route-local084-followup-steps"
    if [[ ! -e "$original/STOP" || ! -e "$original/prover_book-aero-32.exit" ||
          -e "$original/tolerance-screen-4096.started" ]]; then
        status 'LOCAL-087 handoff evidence incomplete; preserve private state'
        exit 1
    fi
fi
refresh(){
    if timeout 20s git fetch origin B300 > "$steps/fetch.log" 2>&1; then
        git show FETCH_HEAD:B300/COMMUNICATION.md | grep '^## LOCAL-' | tail -1 > "$steps/latest-local"
        git merge --ff-only FETCH_HEAD >> "$steps/fetch.log" 2>&1 || status 'Git merge pending; authorized GPU work continues'
    fi
}
publish(){
    local name=$1 out=$2 rc=$3 result number
    if ! timeout 20s git fetch origin B300 || ! git merge --ff-only FETCH_HEAD; then
        status "publication pending $name; private evidence preserved"
        return
    fi
    number=$(grep -oE '^## REMOTE-[0-9]+' B300/COMMUNICATION.md | cut -d- -f2 | sort -n | tail -1)
    result=$(tail -1 "$steps/$name.report.log")
    printf '\n## REMOTE-%s · %s UTC · LOCAL-084 后继实际逐项归档\n\nLOCAL084_FOLLOWUP=%s\n\n实际退出%s，报告退出0，%s/。脱敏汇总 %s。原双锁单例自动接续。\n' "$((10#$number+1))" "$(date -u +'%F %H:%M:%S')" "$name" "$rc" "$out" "$result" >> B300/COMMUNICATION.md
    git add B300/COMMUNICATION.md
    git add -f "$out"
    if git diff --cached --check && git commit -m "B300: archive LOCAL-084 followup $name" && timeout 30s git push origin HEAD:refs/heads/B300; then
        git rev-parse HEAD > "$steps/$name.published"
    else
        status "publication pending $name; local commit retained"
    fi
}
report_arm(){
    local name=$1 driver=$2 out=$3 rc=$4; shift 4
    [[ -e "$steps/$name.published" ]] && return
    python3 -B "$driver" report --private "$P" "$@" --out "$out" > "$steps/$name.report.log" 2>&1
    local report_rc=$?
    printf '%s\n' "$report_rc" > "$steps/$name.report.exit"
    status "report $name exit=$report_rc"
    ((report_rc==0)) && publish "$name" "$out" "$rc"
    return 0
}
run_arm(){
    local name=$1 driver=$2 out=$3 limit=$4; shift 4
    if [[ ! -e "$steps/$name.exit" ]]; then
        can_start || return 75
        refresh
        [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] || return 75
        local remaining=$((end-2700-$(date +%s)))
        ((limit>remaining)) && limit=$remaining
        date -u +'%FT%TZ' > "$steps/$name.started"
        status "starting $name"
        timeout --kill-after=60s "${limit}s" python3 -B -u "$driver" run --private "$P" "$@" > "$steps/$name.log" 2>&1
        local rc=$?
        printf '%s\n' "$rc" > "$steps/$name.exit"
        date -u +'%FT%TZ' > "$steps/$name.finished"
        status "finished $name exit=$rc"
    fi
    report_arm "$name" "$driver" "$out" "$(cat "$steps/$name.exit")" "$@"
}
# LOCAL-087 disallows fresh 4096 GPU screen without independent full-layer evidence.
# The prior supervisor finishes its already-started dual arm and releases both locks.
if $resume_pd; then
    status 'LOCAL-087 CPU evidence insufficient; skip 4096 group and continue existing P/D'
    run_arm pd-01 B300/qwen_local084_pd.py B300/results/q235-local084-pd-01 3600 || exit 0
    status 'LOCAL-087 P/D successor exhausted; releasing locks'
    exit 0
fi
# Recover missing CPU reports or genuinely unstarted controls without repeating
# any actual old arm. The current live supervisor retains its four followups.
while read -r name domain mode length; do
    out="B300/results/q235-local084-$name"
    driver=B300/qwen_local084_followup_controls.py
    if [[ -e "$old/$name.published" ]]; then continue; fi
    if [[ -e "$old/$name.exit" ]]; then
        report_arm "$name" "$driver" "$out" "$(cat "$old/$name.exit")" --domain "$domain" --mode "$mode" --length "$length"
    else
        run_arm "$name" "$driver" "$out" 2400 --domain "$domain" --mode "$mode" --length "$length" || exit 0
    fi
done < "$old/followup-queue"
driver=B300/qwen_local084_threshold.py
run_arm tolerance-screen-4096 "$driver" B300/results/q235-local084-tolerance-screen-4096 1200 --mode screen || exit 0
if [[ -s "$P/q235-local084-tolerance-frozen/choice.json" ]]; then
    for arm in identity 0 1 2; do
        run_arm "tolerance-4096-$arm" "$driver" "B300/results/q235-local084-tolerance-4096-$arm-01" 1800 --mode "$arm" || exit 0
        if [[ "$arm" == identity ]] && ! compgen -G "$P/q235-local084-tolerance-4096-identity-01/runs/*/done.json" > /dev/null; then
            status 'Identity incomplete; preserve gate and proceed to P/D'
            break
        fi
    done
else
    status 'actual 4096 screen did not establish three-way divergence; proceed to P/D'
fi
run_arm pd-01 B300/qwen_local084_pd.py B300/results/q235-local084-pd-01 3600 || exit 0
status 'LOCAL-084 followup exhausted or allocation cutoff; releasing locks'
