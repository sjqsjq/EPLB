#!/usr/bin/env bash
# One owner for LOCAL-083, using the existing allocation and lock order.
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$repo" || exit 1
source "$P/git-setup.sh"
source "$P/env.sh"
steps="$P/route-local083-steps"
mkdir -p "$steps"
end=$(date -d '2026-12-24 03:08:21 UTC' +%s)
export LOCAL083_CODE_SHA=$(git rev-parse HEAD)
export PYTHONDONTWRITEBYTECODE=1
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
exec 8>"$P/route-baselines-next.lock"
flock -n 8 || { status 'route lock already owned'; exit 1; }
exec 9>"$P/.campaign.lock"
flock -n 9 || { status 'campaign lock already owned'; exit 1; }
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]] || { status 'GPU occupied'; exit 1; }
status "acquired both original locks, queue supervisor PID $$"
while read -r domain mode; do
    name="$domain-$mode"
    [[ -e "$steps/$name.exit" ]] && continue
    ((end-$(date +%s)>=8100)) || { status 'startup cutoff'; break; }
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then
        status 'GPU still occupied, stop without interference'; break
    fi
    if ! timeout 20s git fetch origin B300 >"$steps/fetch.log" 2>&1;then
        status 'fetch pending; continuing previously authorized work'
    else
        latest=$(git show origin/B300:B300/COMMUNICATION.md | grep '^## LOCAL-' | tail -1)
        [[ "$latest" == *LOCAL-083* ]] || { status "new LOCAL requires handoff: $latest"; break; }
    fi
    status "starting $name"
    limit=$((end-2700-$(date +%s))); ((limit>1800)) && limit=1800
    timeout --kill-after=60s "${limit}s" python3 -B -u B300/qwen_local083_modes.py run --private "$P" --domain "$domain" --mode "$mode" --port 31080 >"$steps/$name.log" 2>&1
    rc=$?
    echo "$rc" >"$steps/$name.exit"
    status "finished $name exit=$rc"
    out="B300/results/q235-local083-$name-01"
    python3 -B B300/qwen_local083_modes.py report --private "$P" --domain "$domain" --mode "$mode" --out "$out" >"$steps/$name.report.log" 2>&1
    report_rc=$?
    echo "$report_rc" >"$steps/$name.report.exit"
    status "report $name exit=$report_rc"
    if ((report_rc==0)); then
        # Publication is retried by subsequent half-hour workers if Git is unavailable.
        if timeout 20s git fetch origin B300 && git merge --ff-only FETCH_HEAD; then
            number=$(grep -oE '^## REMOTE-[0-9]+' B300/COMMUNICATION.md | cut -d- -f2 | sort -n | tail -1)
            result=$(tail -1 "$steps/$name.report.log")
            printf '\n## REMOTE-%s · %s UTC · LOCAL-083 Qwen 实际逐臂归档\n\nLOCAL083_RESULT=%s\n\n实际退出%s，报告退出%s，%s/。脱敏实际汇总 %s。后续按唯一队列接续。\n' "$((10#$number+1))" "$(date -u +'%F %H:%M:%S')" "$name" "$rc" "$report_rc" "$out" "$result" >> B300/COMMUNICATION.md
            git add B300/COMMUNICATION.md
            git add -f "$out"
            if git diff --cached --check && git commit -m "B300: archive LOCAL-083 $name" && timeout 30s git push origin HEAD:refs/heads/B300; then
                git rev-parse HEAD > "$steps/$name.published"
            else
                status "publication pending $name"
            fi
        fi
    fi
done < B300/local083_qwen_queue.txt
status 'mode queue reached end or handoff; release locks for next authorized task'
