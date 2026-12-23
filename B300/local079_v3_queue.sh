#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d '2026-12-24 03:08:21 UTC' +%s)
steps="$P/route-local079-v3-steps";mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh";source "$P/env.sh"
while ((end-$(date +%s)>=8100));do
 task=$(awk 'NF==2 && !seen[$0]++ {print}' "$steps/queue" | while read -r flow arm;do [[ -e "$steps/$flow-$arm.exit" ]] || { echo "$flow $arm";break; };done)
 if [[ -z "$task" ]];then status 'waiting for appended queue tasks';sleep 10;continue;fi
 read -r flow arm <<< "$task"
 timeout 20s git fetch origin B300 > "$steps/fetch.log" 2>&1 || status 'fetch pending retry; continuing authorized arm'
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied; waiting without interference';sleep 15;continue;fi
 if git show origin/B300:B300/COMMUNICATION.md > "$P/remote-COMMUNICATION.md.tmp" 2>/dev/null;then mv "$P/remote-COMMUNICATION.md.tmp" "$P/remote-COMMUNICATION.md";fi
 status "starting $flow $arm"
 limit=590
 if [[ "$flow" == decode ]];then limit=2400;fi
 remaining=$((end-2700-$(date +%s)))
 if ((limit>remaining));then limit=$remaining;fi
 timeout --kill-after=45s "${limit}s" python3 -B -u B300/model_v3_local079.py run --root "$AERO_ROOT" --flow "$flow" --arm "$arm" --until '2026-12-24T03:08:21Z' > "$steps/$flow-$arm.log" 2>&1
 rc=$?;printf '%s\n' "$rc" > "$steps/$flow-$arm.exit";status "finished $flow $arm rc=$rc"
 python3 -B B300/model_v3_local079.py report --root "$AERO_ROOT" --flow "$flow" --arm "$arm" --out "B300/results/v3-local079-$flow-$arm-01" > "$steps/$flow-$arm.report.log" 2>&1 || status "report pending $flow $arm"
done
status 'startup cutoff reached'
