#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local069-bounded-dual-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'Flash16 unique bounded drained dual AERO queued after V3 gates'
while tmux has-session -t =aero-route-local069-bounded-sparse-flash 2>/dev/null || tmux has-session -t =aero-route-local069-v3-dummy 2>/dev/null || tmux has-session -t =aero-route-local069-v3-dummy-cycles 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || { status 'git fetch failed';exit 1; }
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-069 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
if [[ -e "$steps/aero.ok" || -e "$steps/aero.failed" ]];then status 'preserve prior result';exit 0;fi
status 'starting actual bounded drained dual Flash16 AERO'
(source "$P/modern-env.sh";export END_UTC="$end_utc";timeout --kill-after=60s 1200s python3 -u -B B300/model_bounded_sparse_dual.py run --root "$AERO_ROOT" --until "$end_utc") > "$steps/aero.log" 2>&1
rc=$?
if ((rc==0));then touch "$steps/aero.ok";status 'aero completed'
else printf '%s\n' "$rc" > "$steps/aero.failed";status "aero failed rc=$rc; preserve";fi
