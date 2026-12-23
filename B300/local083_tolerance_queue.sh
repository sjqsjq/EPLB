#!/usr/bin/env bash
# Dormant successor of the six collection controls, with the same two locks.
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo" || exit 1
source "$P/git-setup.sh"
source "$P/env.sh"
steps="$P/route-local083-tolerance-steps"
mkdir -p "$steps"
end=$(date -d '2026-12-24 03:08:21 UTC' +%s)
export LOCAL083_CODE_SHA=$(git rev-parse HEAD)
export PYTHONDONTWRITEBYTECODE=1
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status "registered dormant tolerance successor PID $$"
while ((end-$(date +%s)>=8100)); do
    if tmux has-session -t '=aero-route-local083-qwen' 2>/dev/null; then sleep 5; continue; fi
    pending=$(while read -r domain mode; do [[ -e "$P/route-local083-steps/$domain-$mode.exit" ]] || echo "$domain-$mode"; done < B300/local083_qwen_queue.txt)
    if [[ -n "$pending" ]];then status 'mode queue left unfinished; requires latest LOCAL handoff';exit 1;fi
    break
done
((end-$(date +%s)>=8100)) || exit 0
exec 8>"$P/route-baselines-next.lock"
flock -n 8 || { status 'route lock already owned'; exit 1; }
exec 9>"$P/.campaign.lock"
flock -n 9 || { status 'campaign lock already owned'; exit 1; }
status 'acquired original locks after collection controls'
for arm in identity 0 1 2; do
    [[ -e "$steps/$arm.exit" ]] && continue
    ((end-$(date +%s)>=8100)) || { status 'startup cutoff'; break; }
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';break;fi
    if (( $(df --output=avail -B1 "$P" | tail -1) < 1073741824 ));then status 'disk capacity below 1GiB';break;fi
    if timeout 20s git fetch origin B300 > "$steps/fetch.log" 2>&1;then
        latest=$(git show origin/B300:B300/COMMUNICATION.md | grep '^## LOCAL-' | tail -1)
        [[ "$latest" == *LOCAL-083* ]] || { status "new LOCAL requires handoff: $latest";break; }
    else
        status 'fetch pending; continuing authorized arm'
    fi
    status "starting $arm"
    limit=$((end-2700-$(date +%s)));((limit>900)) && limit=900
    timeout --kill-after=60s "${limit}s" python3 -B -u B300/qwen_local083_tolerance.py run --private "$P" --arm "$arm" --port 31080 >"$steps/$arm.log" 2>&1
    rc=$?
    echo "$rc" > "$steps/$arm.exit"
    status "finished $arm exit=$rc"
    out="B300/results/q235-local083-tolerance-$arm-01"
    python3 -B B300/qwen_local083_tolerance.py report --private "$P" --arm "$arm" --out "$out" > "$steps/$arm.report.log" 2>&1
    report_rc=$?
    echo "$report_rc" > "$steps/$arm.report.exit"
    status "report $arm exit=$report_rc"
    if ((report_rc==0)); then
        if timeout 20s git fetch origin B300 && git merge --ff-only FETCH_HEAD;then
            number=$(grep -oE '^## REMOTE-[0-9]+' B300/COMMUNICATION.md | cut -d- -f2 | sort -n | tail -1)
            result=$(tail -1 "$steps/$arm.report.log")
            printf '\n## REMOTE-%s · %s UTC · LOCAL-083 tolerance实际逐臂归档\n\nLOCAL083_TOLERANCE=%s\n\n实际退出%s，报告退出%s，%s/。脱敏实际汇总 %s。\n' "$((10#$number+1))" "$(date -u +'%F %H:%M:%S')" "$arm" "$rc" "$report_rc" "$out" "$result" >> B300/COMMUNICATION.md
            git add B300/COMMUNICATION.md
            git add -f "$out"
            if git diff --cached --check && git commit -m "B300: archive LOCAL-083 tolerance $arm" && timeout 30s git push origin HEAD:refs/heads/B300;then
                git rev-parse HEAD > "$steps/$arm.published"
            else
                status "publication pending $arm"
            fi
        fi
    fi
done
status 'tolerance queue reached end or handoff'
