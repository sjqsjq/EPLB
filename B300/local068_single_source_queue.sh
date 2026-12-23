#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end_utc=${1:?authorized cutoff required}
end=$(date -d "$end_utc" +%s)
steps="$P/route-local068-single-source-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'single-source, zero-destination synthetic test queued'
while tmux has-session -t =aero-route-local068-sparse-service 2>/dev/null || tmux has-session -t =aero-route-local068-sparse-probe 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || exit 1
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-068 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
if [[ -e "$steps/handle.ok" || -e "$steps/handle.failed" ]];then status 'preserve previous result';exit 0;fi
status 'starting single-source extreme route exactness'
(source "$P/env.sh";export PYTHONPATH="$P/v3-native-rank-exact-runtime-03";timeout --kill-after=30s 360s torchrun --standalone --nproc-per-node=8 B300/model_sparse_native_handle_cuda.py --optimized --single-source --out "$P/v3-sparse-native-handle-single-source-03") > "$steps/handle.log" 2>&1
rc=$?
if ((rc==0));then touch "$steps/handle.ok";status 'optimized handle exactness and timing complete'
else printf '%s\n' "$rc" > "$steps/handle.failed";status "optimized handle failed rc=$rc; preserve observed output";fi
