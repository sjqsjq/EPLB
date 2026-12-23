#!/usr/bin/env bash
# Additive handoff after both existing LOCAL-083 supervisors finish.
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
cd "$(dirname "$0")/.." || exit 1
source "$P/git-setup.sh"
source "$P/env.sh"
export PYTHONDONTWRITEBYTECODE=1
export LOCAL083_CODE_SHA=$(git rev-parse HEAD)
steps="$P/route-local084-steps"
mkdir -p "$steps"
end=$(date -d '2026-12-24 03:08:21 UTC' +%s)
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
can_start(){
    ((end-$(date +%s)>=8100)) && [[ ! -e "$steps/STOP" ]] &&
        (( $(df --output=avail -B1 "$P" | tail -1) >= 1207959552 ))
}
status "registered LOCAL-084 successor PID $$; original six and tolerance arms retain ownership"
while can_start; do
    if tmux has-session -t '=aero-route-local083-qwen' 2>/dev/null || tmux has-session -t '=aero-route-local083-tolerance' 2>/dev/null; then sleep 5; continue; fi
    exec 8>"$P/route-baselines-next.lock"
    if ! flock -n 8;then exec 8>&-;sleep 5;continue;fi
    exec 9>"$P/.campaign.lock"
    if ! flock -n 9;then exec 9>&-;exec 8>&-;sleep 5;continue;fi
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then exec 9>&-;exec 8>&-;sleep 5;continue;fi
    break
done
can_start || { status 'startup or space cutoff before handoff';exit 0; }
status 'acquired original route and campaign locks in order'
refresh(){
    if timeout 20s git fetch origin B300 > "$steps/fetch.log" 2>&1;then
        latest=$(git show FETCH_HEAD:B300/COMMUNICATION.md | grep '^## LOCAL-' | tail -1)
        printf '%s\n' "$latest" > "$steps/latest-local"
        # Additions do not cancel already authorized work. An explicit stop is
        # applied at the next arm boundary by the half-hour supervising worker.
        if [[ "$latest" != *LOCAL-084* ]];then status "latest LOCAL changed: $latest; supervisory review at arm boundary";fi
    else
        status 'fetch pending; continuing authorized work'
    fi
}
publish(){
    local name=$1 out=$2 rc=$3 report_dir=$4 report_rc=$5 number result
    if ((report_rc!=0));then status "report pending $name";return;fi
    if timeout 20s git fetch origin B300 && git merge --ff-only FETCH_HEAD;then
        number=$(grep -oE '^## REMOTE-[0-9]+' B300/COMMUNICATION.md | cut -d- -f2 | sort -n | tail -1)
        result=$(tail -1 "$report_dir/$name.report.log")
        printf '\n## REMOTE-%s · %s UTC · LOCAL-084 实际逐项归档\n\nLOCAL084_RESULT=%s\n\n实际运行退出%s，报告退出%s，%s/。脱敏实际汇总 %s。原单例继续接续。\n' "$((10#$number+1))" "$(date -u +'%F %H:%M:%S')" "$name" "$rc" "$report_rc" "$out" "$result" >> B300/COMMUNICATION.md
        git add B300/COMMUNICATION.md
        git add -f "$out"
        if git diff --cached --check && git commit -m "B300: archive LOCAL-084 $name" && timeout 30s git push origin HEAD:refs/heads/B300;then
            git rev-parse HEAD > "$report_dir/$name.published"
        else
            status "publication pending $name; private and local evidence retained"
        fi
    fi
}
run_arm(){
    local name=$1 report_dir=$2 out=$3 driver=$4 limit=$5; shift 5
    [[ -e "$report_dir/$name.exit" ]] && return 0
    can_start || return 75
    refresh
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] || { status 'unexpected GPU apps; no new service';return 75; }
    local remaining=$((end-2700-$(date +%s))) rc report_rc
    ((limit>remaining)) && limit=$remaining
    status "starting $name"
    date -u +'%FT%TZ' > "$report_dir/$name.started"
    timeout --kill-after=60s "${limit}s" python3 -B -u "$driver" run --private "$P" "$@" > "$report_dir/$name.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$report_dir/$name.exit"
    date -u +'%FT%TZ' > "$report_dir/$name.finished"
    status "finished $name exit=$rc"
    python3 -B "$driver" report --private "$P" "$@" --out "$out" > "$report_dir/$name.report.log" 2>&1
    report_rc=$?
    printf '%s\n' "$report_rc" > "$report_dir/$name.report.exit"
    status "report $name exit=$report_rc"
    publish "$name" "$out" "$rc" "$report_dir" "$report_rc"
}
# Old supervisors may have reached their original LOCAL gate. Resume only
# missing items, never restart the active or completed arms.
while read -r domain mode;do
    name="$domain-$mode"
    run_arm "$name" "$P/route-local083-steps" "B300/results/q235-local083-$name-01" B300/qwen_local083_modes.py 1800 --domain "$domain" --mode "$mode" || exit 0
done < B300/local083_qwen_queue.txt
for arm in identity 0 1 2;do
    run_arm "$arm" "$P/route-local083-tolerance-steps" "B300/results/q235-local083-tolerance-$arm-01" B300/qwen_local083_tolerance.py 900 --arm "$arm" || exit 0
done
while read -r shard;do
    run_arm "$shard" "$steps" "B300/results/q235-local084-$shard" B300/qwen_local084.py 1800 --shard "$shard" || exit 0
done < B300/local084_qwen_queue.txt
status 'prefix queue completed; waiting for prepared authorized controls'
# Keep the handoff available without holding the GPU when the prepared list ends.
while can_start;do
    [[ -s "$steps/followup-queue" ]] || break
    pending=$(awk 'NF==4&&!seen[$0]++' "$steps/followup-queue" | while read -r name domain mode length;do [[ -e "$steps/$name.exit" ]] || { echo "$name $domain $mode $length";break; };done)
    [[ -n "$pending" ]] || break
    read -r name domain mode length <<< "$pending"
    run_arm "$name" "$steps" "B300/results/q235-local084-$name" B300/qwen_local084_controls.py 2400 --domain "$domain" --mode "$mode" --length "$length" || exit 0
done
status 'LOCAL-084 queue reached end or allocation/disk cutoff; release both locks'
