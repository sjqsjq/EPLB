#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end_utc=${1:?authorized cutoff required}
end=$(date -d "$end_utc" +%s)
steps="$P/route-local067-native-other-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'V3 and GLM native bounded controls queued after Flash'
while tmux has-session -t =aero-route-local067-blocked 2>/dev/null || tmux has-session -t =aero-route-local067-native-budget 2>/dev/null; do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
for mid in v3 glm53; do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 git fetch origin B300 || exit 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-067 '* ]];then status 'new LOCAL handoff';exit 0;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
 if [[ -e "$steps/$mid.ok" || -e "$steps/$mid.failed" ]];then status "preserve $mid";continue;fi
 status "starting $mid bounded native fixed policy budget32 layer cap8"
 (if [[ "$mid" == v3 ]];then source "$P/env.sh";else source "$P/modern-env.sh";fi
 export END_UTC="$end_utc"
 timeout --kill-after=60s 600s python3 -u -B B300/model_native_budget_other.py fixed --model "$mid" --root "$AERO_ROOT" --until "$end_utc") > "$steps/$mid.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/$mid.ok";status "$mid fixed gate passed"
 else printf '%s\n' "$rc" > "$steps/$mid.failed";status "$mid failed rc=$rc; preserve records";fi
done
