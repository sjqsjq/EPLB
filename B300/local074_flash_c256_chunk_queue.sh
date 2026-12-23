#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local074-flash-c256-chunk32768-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
while tmux has-session -t =aero-route-local074-static-fit 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"; source "$P/modern-env.sh"
export END_UTC="$end_utc"
for arm in identity aero;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 git fetch origin B300 || exit 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-074 '* ]];then status 'new LOCAL handoff';exit 0;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
 if [[ -e "$steps/$arm.ok" || -e "$steps/$arm.failed" ]];then continue;fi
 if [[ "$arm" == aero && ! -e "$steps/identity.ok" ]];then status 'actual C256 native gate failed; preserve';exit 0;fi
 status "starting actual Flash20 paired C256 chunk32768 $arm"
 timeout --kill-after=60s 600s python3 -u -B B300/model_flash_native_concurrency.py "$arm" --chunked-prefill 32768 --root "$AERO_ROOT" --until "$end_utc" > "$steps/$arm.log" 2>&1
 rc=$?;if ((rc==0));then touch "$steps/$arm.ok";status "$arm completed";else printf '%s\n' "$rc" > "$steps/$arm.failed";status "$arm failed rc=$rc; preserve";fi
done
