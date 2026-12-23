#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end_utc=${1:?authorized cutoff required}
shift
sessions=("$@")
if ((${#sessions[@]}==0));then sessions=(10 11);fi
end=$(date -d "$end_utc" +%s)
steps="$P/route-local067-sampling-steps"
if [[ "${sessions[0]}" == 12 ]];then steps="$P/route-local067-sampling-corrected-steps";fi
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'Flash lower sampling and independent longer-window controls queued after native V3 and GLM'
while tmux has-session -t =aero-route-local067-native-other 2>/dev/null || tmux has-session -t =aero-route-local067-native-budget 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
if [[ "${sessions[0]}" == 12 ]];then
 while tmux has-session -t =aero-route-local067-v3-domain 2>/dev/null;do
  if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
  sleep 5
 done
fi
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
for session in "${sessions[@]}";do
 for arm in fixed formal;do
  if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
  git fetch origin B300 || exit 1
  if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-067 '* ]];then status 'new LOCAL handoff';exit 0;fi
  if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
  if [[ -e "$steps/$session-$arm.ok" || -e "$steps/$session-$arm.failed" ]];then status "preserve $session-$arm";continue;fi
  if [[ "$arm" == formal && ! -e "$steps/$session-fixed.ok" ]];then status "$session fixed gate failed";break;fi
  status "starting $session-$arm"
  (source "$P/modern-env.sh";export END_UTC="$end_utc";timeout --kill-after=60s 600s python3 -u -B B300/model_native_sampling_flash.py "$arm" --session "$session" --root "$AERO_ROOT" --until "$end_utc") > "$steps/$session-$arm.log" 2>&1
  rc=$?
  if ((rc==0));then touch "$steps/$session-$arm.ok";status "$session-$arm completed"
  else printf '%s\n' "$rc" > "$steps/$session-$arm.failed";status "$session-$arm failed rc=$rc; preserve records";break;fi
 done
done
