#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local076-flash-deepep64-native-repeat-steps"
compile_steps="$P/route-local075-flash-topk-precompile-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
while tmux has-session -t =aero-route-local076-v3-rank-local 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
if [[ ! -e "$compile_steps/build.ok" ]];then status 'actual topk precompile did not pass; preserve';exit 0;fi
while tmux has-session -t =aero-route-local076-flash-deepep64-retry 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 2
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh";source "$P/env.sh"
cache=/root/.cache/sglang/.cache/flashinfer/0.7.7/103a/cached_ops/topk
if ! ninja -C "$cache" -n > "$steps/cache-check.log" 2>&1 || ! rg -q 'no work to do' "$steps/cache-check.log";then status 'actual cache still requires build; preserve';exit 0;fi
if [[ ! -f "$P/v41flash-native-deepep64-c128-03/manifest.json" ]];then
 python3 -B B300/model_flash_deepep64_pair.py prepare --root "$AERO_ROOT" --screen B300/results/deepep-sms-01 --session 03 || exit 1
fi
for arm in identity;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 git fetch origin B300 || exit 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-076 '* ]];then status 'new LOCAL handoff';exit 0;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
 if [[ -e "$steps/$arm.ok" || -e "$steps/$arm.failed" ]];then continue;fi
 if [[ "$arm" == aero && ! -e "$steps/identity.ok" ]];then status 'actual native gate failed; preserve';exit 0;fi
 status "starting actual independent tuned Flash native repeat $arm"
 timeout --kill-after=60s 590s python3 -B -u B300/model_flash_deepep64_pair.py "$arm" --root "$AERO_ROOT" --until "$end_utc" --session 03 > "$steps/$arm.log" 2>&1
 rc=$?;if ((rc==0));then touch "$steps/$arm.ok";status "$arm completed";else printf '%s\n' "$rc" > "$steps/$arm.failed";status "$arm failed rc=$rc; preserve";fi
done
