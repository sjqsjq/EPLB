#!/usr/bin/env bash
# Additional layers start only after both LOCAL-084 supervisors finish.
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
cd "$(dirname "$0")/.." || exit 1
source "$P/git-setup.sh"
source "$P/env.sh"
export PYTHONDONTWRITEBYTECODE=1
steps="$P/route-local085-steps"
mkdir -p "$steps"
end=$(date -d '2026-12-24 03:08:21 UTC' +%s)
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
can_start(){
    ((end-$(date +%s)>=8100)) && [[ ! -e "$steps/STOP" ]] &&
        (( $(df --output=avail -B1 "$P" | tail -1) >= 1207959552 ))
}
status "registered LOCAL-085 successor PID $$; awaiting both original supervisors"
while can_start; do
    if tmux has-session -t '=aero-route-local084-qwen' 2>/dev/null || tmux has-session -t '=aero-route-local084-followup' 2>/dev/null; then sleep 5; continue; fi
    exec 8>"$P/route-baselines-next.lock"
    if ! flock -n 8; then exec 8>&-; sleep 5; continue; fi
    exec 9>"$P/.campaign.lock"
    if ! flock -n 9; then exec 9>&-; exec 8>&-; sleep 5; continue; fi
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then
        exec 9>&-; exec 8>&-; sleep 5; continue
    fi
    break
done
can_start || { status 'startup/space cutoff before handoff'; exit 0; }
status 'acquired route and campaign locks in original order'
while read -r shard; do
    [[ -e "$steps/$shard.exit" ]] && continue
    can_start || break
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] || break
    if timeout 20s git fetch origin B300 > "$steps/fetch.log" 2>&1; then
        git show FETCH_HEAD:B300/COMMUNICATION.md | grep '^## LOCAL-' | tail -1 > "$steps/latest-local"
        git merge --ff-only FETCH_HEAD >> "$steps/fetch.log" 2>&1 || status 'publication pending; authorized work continues'
    fi
    status "starting $shard"
    date -u +'%FT%TZ' > "$steps/$shard.started"
    remaining=$((end-2700-$(date +%s)))
    limit=1800
    ((limit>remaining)) && limit=$remaining
    timeout --kill-after=60s "${limit}s" python3 -B -u B300/qwen_local085.py run --private "$P" --shard "$shard" > "$steps/$shard.log" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$steps/$shard.exit"
    date -u +'%FT%TZ' > "$steps/$shard.finished"
    out="B300/results/q235-local085-$shard"
    python3 -B B300/qwen_local085.py report --private "$P" --shard "$shard" --out "$out" > "$steps/$shard.report.log" 2>&1
    report_rc=$?
    printf '%s\n' "$report_rc" > "$steps/$shard.report.exit"
    status "finished $shard exit=$rc report=$report_rc"
    if ((report_rc!=0)); then status "report pending $shard; preserve private evidence"; continue; fi
    if timeout 20s git fetch origin B300 && git merge --ff-only FETCH_HEAD; then
        number=$(grep -oE '^## REMOTE-[0-9]+' B300/COMMUNICATION.md | cut -d- -f2 | sort -n | tail -1)
        result=$(tail -1 "$steps/$shard.report.log")
        printf '\n## REMOTE-%s · %s UTC · LOCAL-085 实际逐项归档\n\nLOCAL085_RESULT=%s\n\n实际退出%s，报告退出0，%s/。脱敏汇总 %s。原双锁单例继续接续。\n' "$((10#$number+1))" "$(date -u +'%F %H:%M:%S')" "$shard" "$rc" "$out" "$result" >> B300/COMMUNICATION.md
        git add -f "$out"
        git add B300/COMMUNICATION.md
        if git diff --cached --check && git commit -m "B300: archive LOCAL-085 $shard" && timeout 30s git push origin HEAD:refs/heads/B300; then
            git rev-parse HEAD > "$steps/$shard.published"
        else
            status "publication pending $shard; private evidence preserved"
        fi
    fi
done < B300/local085_qwen_queue.txt
status 'LOCAL-085 successor reached end or allocation/disk cutoff; releasing locks'
