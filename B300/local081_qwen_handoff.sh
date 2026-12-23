#!/usr/bin/env bash
# Wait on the existing V3 owner, then transfer the same locks at an idle boundary.
set -uo pipefail
umask 077
ulimit -c 0
export P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
steps="$P/route-local081-qwen-steps"; v3="$P/route-local079-v3-steps"
mkdir -p "$steps"
source "$P/git-setup.sh"; source "$P/env.sh"
cd "$repo" || exit 1
end=$(date -d '2026-12-24 03:08:21 UTC' +%s)
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'registered dormant LOCAL-081 successor; V3 retains both locks'
while ((end-$(date +%s)>=8100));do
    pending=$(while read -r flow arm;do [[ -e "$v3/$flow-$arm.exit" ]] || { echo "$flow $arm"; break; };done < "$v3/queue")
    if [[ -n "$pending" ]] || ! tail -1 "$v3/progress.log" | rg -q 'waiting for appended queue tasks';then sleep 5;continue;fi
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then sleep 5;continue;fi
    # No active service is present, and every V3 item has an actual exit.
    if tmux has-session -t '=aero-route-local079-v3' 2>/dev/null;then
        tmux kill-session -t '=aero-route-local079-v3' || { sleep 5; continue; }
    fi
    break
 done
if ((end-$(date +%s)<8100));then status 'startup cutoff before handoff';exit 0;fi
exec 8>"$P/route-baselines-next.lock";flock -w 30 8 || { status 'route lock busy at handoff';exit 1; }
exec 9>"$P/.campaign.lock";flock -w 30 9 || { status 'campaign lock busy at handoff';exit 1; }
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'unexpected active GPU apps after handoff';exit 1;fi
date -u +'%FT%TZ' > "$steps/handoff.done"; status 'V3 complete, acquired original route and campaign locks in order'
while ((end-$(date +%s)>=8100));do
    mode=$(awk 'NF==1&&!seen[$0]++' "$steps/queue" | while read -r task;do [[ -e "$steps/$task.exit" ]] || { echo "$task";break; };done)
    if [[ -z "$mode" ]];then status 'waiting for appended Qwen stages';sleep 10;continue;fi
    timeout 20s git fetch origin B300 > "$steps/fetch.log" 2>&1 || status 'fetch pending retry; continuing authorized stage'
    if git show origin/B300:B300/COMMUNICATION.md > "$P/remote-COMMUNICATION.md.tmp" 2>/dev/null;then mv "$P/remote-COMMUNICATION.md.tmp" "$P/remote-COMMUNICATION.md";fi
    if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied, waiting without interference';sleep 10;continue;fi
    status "starting $mode"
    limit=7200;remaining=$((end-2700-$(date +%s)));if ((limit>remaining));then limit=$remaining;fi
    timeout --kill-after=60s "${limit}s" python3 -B -u B300/qwen_local081_replay.py run --root "$AERO_ROOT" --mode "$mode" --until '2026-12-24T03:08:21Z' > "$steps/$mode.log" 2>&1
    rc=$?;printf '%s\n' "$rc" > "$steps/$mode.exit";status "finished $mode rc=$rc"
    python3 -B B300/qwen_local081_replay.py report --root "$AERO_ROOT" --mode "$mode" --out "B300/results/q235-local081-$mode-01" > "$steps/$mode.report.log" 2>&1
    report_rc=$?;printf '%s\n' "$report_rc" > "$steps/$mode.report.exit"
    if ((report_rc!=0));then status "report failed $mode rc=$report_rc";fi
 done
status 'startup cutoff reached'
