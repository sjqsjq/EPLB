#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local070-route-count-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
while tmux has-session -t =aero-route-local070-route-count-capture 2>/dev/null;do sleep 3;done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || { status 'git fetch failed';exit 1; }
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-070 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
if [[ ! -e "$steps/capture.ok" ]];then status 'capture failed';exit 0;fi
status 'starting actual captured-ID raw/padded exactness and slowest-rank timing'
(source "$P/modern-env.sh";export END_UTC="$end_utc";export PYTHONPATH="$P/v41flash-fixed-cohort-13/formal-runtime";timeout --kill-after=30s 180s torchrun --standalone --nproc-per-node=8 B300/model_route_count_cuda.py --raw "$P/v41flash-route-count-capture-01/ids" --out "$P/v41flash-route-count-cuda-01") > "$steps/micro.log" 2>&1
rc=$?
if ((rc==0));then touch "$steps/micro.ok";status 'micro completed'
else printf '%s\n' "$rc" > "$steps/micro.failed";status "micro failed rc=$rc; preserve";fi
